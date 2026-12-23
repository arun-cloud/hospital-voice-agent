"""
agent.py
--------
LiveKit Agents entrypoint for the hospital appointment voice agent.

Pipeline: Silero VAD + BVC noise cancellation -> Deepgram Nova-3 STT
(ar-SA / en medical) -> OpenAI gpt-4o-mini (function tools) -> Cartesia or
Fish Audio TTS (Arabic / English voices, TTS_PROVIDER).

Who decides what:
  - state_machine.HospitalFSM owns every transition. Each LLM tool below is a
    thin extractor: it passes what the caller said to `fsm.handle_turn`, and
    the FSM validates it, calls the gateway and picks the next state.
  - After every turn the agent swaps its instructions to the new CURRENT
    STEP and exposes only the tools that step allows, so the model cannot
    jump ahead (e.g. book before identity is verified).
  - `HospitalAgent.llm_node` skips the LLM where it is not needed: a plain
    answer (yes/no, ID, mobile, code) is read in code, and a reply with a fixed
    line (phrases.py) is spoken as it is. Everything else goes to the LLM.
  - Guards that must not depend on the model run here in code: the
    emergency keyword check on every final transcript, DTMF keypad input,
    and releasing slot holds when the room shuts down.

Each LiveKit job (one call) runs in its own worker process; CallContext
lives only in that process's memory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, AsyncIterable, AsyncIterator, Literal, Mapping, Optional

from dotenv import load_dotenv

load_dotenv()

import truststore

truststore.inject_into_ssl()

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    RoomInputOptions,
    RunContext,
    cli,
    function_tool,
    llm,
    utils,
)
from livekit.plugins import cartesia, deepgram, fishaudio, noise_cancellation, openai as lk_openai, sarvam, silero

from config import (
    BILINGUAL_GREETING,
    GREETING_INSTRUCTIONS,
    GREETING_STT_LANGUAGE,
    HOSPITAL_NAME,
    HOSPITAL_NAME_AR,
    LIMITS,
    LLM_SETTINGS,
    SLOT_SEARCH_FILLER,
    STT_KEYTERMS_EN,
    STT_KEYTERMS_GREETING,
    STT_LANGUAGES,
    SYSTEM_PROMPTS,
    TTS_VOICES,
    VAD_SETTINGS,
    CallState,
    Language,
    STTLanguageConfig,
    TTSVoiceConfig,
)
import demo_feed
from escalation import EscalationEngine
from his_client import HISClient
from phrases import split_arabic_english
from state_machine import (
    CallContext,
    HospitalFSM,
    SpokenAnswer,
    TurnResult,
    allowed_actions,
    new_call_context,
)

logger = logging.getLogger("agent")

# Actions that read the caller's own words (digits, yes/no) in code.
_TRANSCRIPT_ACTIONS = frozenset({
    "report_unclear_input", "submit_new_patient_details", "submit_whatsapp_consent",
})
_MAX_PENDING_TURNS = 3  # a number said over a few short turns ("zero five" ... "seven six eight ...")

# The demo starter registers the agent under its own name, so a demo call can never
# reach a normal worker that is connected to the real gateway.
AGENT_NAME = os.getenv("AGENT_NAME", "hospital-voice-agent")

server = AgentServer()


# --------------------------------------------------------------------------- #
# Per-call session state
# --------------------------------------------------------------------------- #

class HospitalCallSession:
    """Holds the immutable CallContext, the FSM and the DTMF buffer for one
    call. All turns go through `lock` so a tool call, a DTMF entry and the
    emergency guard can never interleave."""

    def __init__(self, his_client: Any, caller_number: Optional[str] = None):
        self.his_client = his_client
        self.escalation_engine = EscalationEngine()
        self.fsm = HospitalFSM(his_client, self.escalation_engine)
        self.ctx: CallContext = new_call_context(caller_number=caller_number)
        self.lock = asyncio.Lock()
        self.dtmf_buffer = ""
        self.last_result: Optional[TurnResult] = None  # what the agent was last told to say
        # Caller turns since the last FSM turn or the last full agent reply. Digits
        # (ID, mobile) are taken from here in code, never from the model's rewrite.
        self.user_turns: list[str] = []

    def add_user_turn(self, text: str) -> None:
        if text and text.strip():
            self.user_turns = [*self.user_turns, " ".join(text.split())][-_MAX_PENDING_TURNS:]

    def take_transcript(self) -> str:
        """What the caller said since the last FSM turn, one turn per line, and
        start afresh."""
        text, self.user_turns = "\n".join(self.user_turns), []
        return text

    def is_last_line(self, item: Any) -> bool:
        """The caller heard the whole of the fixed line the FSM gave last."""
        line = self.last_result.speech if self.last_result else None
        return bool(line) and not item.interrupted and (item.text_content or "").split() == line.split()


def build_instructions(fsm: HospitalFSM, ctx: CallContext) -> str:
    if ctx.language is None:
        base = GREETING_INSTRUCTIONS.format(hospital_name=HOSPITAL_NAME)
    else:
        base = SYSTEM_PROMPTS[ctx.language].format(hospital_name=HOSPITAL_NAME)
    return f"{base}\n\n{fsm.describe(ctx)}"


def _is_message(item: Any, *roles: str) -> bool:
    return item.type == "message" and item.role in roles


def _tool_call(answer: SpokenAnswer) -> llm.ChatChunk:
    """The tool call the LLM would have made for this answer."""
    args = answer.args
    if answer.action == "submit_new_patient_details":
        [(item, value)] = args.items()
        args = {"item": item, "value": value if isinstance(value, str) else "yes" if value else "no"}
    call = llm.FunctionToolCall(
        name=answer.action, arguments=json.dumps(args), call_id=utils.shortuuid("call_"))
    return llm.ChatChunk(id=utils.shortuuid("read_"), delta=llm.ChoiceDelta(role="assistant", tool_calls=[call]))


# --------------------------------------------------------------------------- #
# Agent: one tool per FSM action
# --------------------------------------------------------------------------- #

def build_tts(voice: TTSVoiceConfig) -> cartesia.TTS | fishaudio.TTS:
    """The voice the session starts with (TTS_PROVIDER)."""
    provider, model = voice.model.split("/", 1)
    if provider == "cartesia":
        return cartesia.TTS(model=model, voice=voice.voice_id, language=voice.language)
    return fishaudio.TTS(
        model=model, voice_id=voice.voice_id, speed=float(voice.speed), latency_mode="balanced")


class HospitalAgent(Agent):
    def __init__(self, call: HospitalCallSession):
        self.call = call
        super().__init__(instructions=build_instructions(call.fsm, call.ctx))
        self._all_tools = {tool.info.name: tool for tool in self.tools}
        self._ending = False
        self.feed: Optional[demo_feed.DemoFeed] = None  # demo call screen only

    async def on_enter(self) -> None:
        await self._sync_tools()

    # ------------------------------------------------------------------- #
    # Plumbing
    # ------------------------------------------------------------------- #

    async def act(self, action: str, **args: Any) -> str:
        """Run one FSM turn and apply its effects. Returns the instruction
        the model should follow for its reply."""
        async with self.call.lock:
            transcript = self.call.take_transcript()
            if action in _TRANSCRIPT_ACTIONS:
                args["transcript"] = transcript
            result = await self.call.fsm.handle_turn(self.call.ctx, action, **args)
            await self.apply(result)
            return result.say

    async def act_with_filler(self, run_ctx: Optional[RunContext], action: str, **args: Any) -> str:
        """`act` for steps that may search slots: if it takes long, tell the
        caller to wait instead of leaving silence on the line."""
        if run_ctx is None:  # called directly, outside a live session
            return await self.act(action, **args)
        filler = SLOT_SEARCH_FILLER[self.call.ctx.language or Language.ENGLISH]
        async with run_ctx.with_filler(filler, delay=LIMITS.slot_search_filler_delay_seconds):
            return await self.act(action, **args)

    async def apply(self, result: TurnResult) -> None:
        old = self.call.ctx
        new = result.ctx
        self.call.ctx = new
        self.call.last_result = result
        if old.language != new.language and new.language is not None:
            self._switch_language(new.language)
        if old.state != new.state or old.language != new.language or result.accepted:
            await self.update_instructions(build_instructions(self.call.fsm, new))
            await self._sync_tools()
        if new.is_terminal and not old.is_terminal:
            self._on_terminal(new)
        if self.feed is not None:
            self.feed.publish(new)

    async def _sync_tools(self) -> None:
        names = allowed_actions(self.call.ctx.state)
        await self.update_tools([tool for name, tool in self._all_tools.items() if name in names])

    def _switch_language(self, language: Language) -> None:
        """Lock STT and TTS to the caller's language for the rest of the call."""
        try:
            session = self.session
        except RuntimeError:  # not attached to a running session (tests)
            return
        ears, voice = STT_LANGUAGES[language], TTS_VOICES[language]
        if voice.model.startswith("sarvam/"):
            self._use_sarvam(ears, voice)
        else:
            if isinstance(session.stt, deepgram.STT):
                session.stt.update_options(model=ears.model, language=ears.language, keyterm=ears.keyterms)
            if isinstance(session.tts, cartesia.TTS):
                session.tts.update_options(voice=voice.voice_id, language=voice.language)
            elif isinstance(session.tts, fishaudio.TTS):
                session.tts.update_options(voice_id=voice.voice_id)
        logger.info("Session %s: language locked to %s", self.call.ctx.session_id, language.value)

    async def tts_node(self, text: AsyncIterable[str], model_settings: ModelSettings) -> AsyncIterable[rtc.AudioFrame]:
        """Cartesia speaks one language per request, but before the caller's language is known a line
        can hold Arabic and English (the greeting, the 997 advice): speak each part in its own voice."""
        tts = self.session.tts
        if self.call.ctx.language is not None or not isinstance(tts, cartesia.TTS):
            async for frame in Agent.default.tts_node(self, text, model_settings):
                yield frame
            return
        line = "".join([chunk async for chunk in text])
        for language, part in split_arabic_english(line):
            voice = TTS_VOICES[language]
            tts.update_options(voice=voice.voice_id, language=voice.language)
            async with tts.synthesize(part) as stream:
                async for audio in stream:
                    yield audio.frame

    def _use_sarvam(self, ears: STTLanguageConfig, voice: TTSVoiceConfig) -> None:
        """Listen and speak with Sarvam AI instead of Deepgram and the session's voice from now on."""
        try:
            stt = sarvam.STT(model=ears.model.split("/", 1)[1], language=ears.language, keyterms=ears.keyterms)
            tts = sarvam.TTS(
                model=voice.model.split("/", 1)[1], speaker=voice.voice_id,
                target_language_code=voice.language, speech_sample_rate=24000)
        except ValueError as exc:  # no API key, or a voice name Sarvam does not have
            logger.error("Session %s: Sarvam AI cannot be used for %s: %s",
                         self.call.ctx.session_id, voice.language, exc)
            return
        self.update_options(stt=stt, tts=tts)

    def _on_terminal(self, ctx: CallContext) -> None:
        logger.info("Session %s: terminal state %s", ctx.session_id, ctx.state.value)
        if ctx.state in (CallState.END_CALL, CallState.EMERGENCY_ESCALATION):
            # Hang up once the goodbye / 997 advice has been spoken (on_item_added).
            self._ending = True
        # HUMAN_RECEPTION_HANDOFF: EscalationEngine has already invoked the
        # transfer sink (SIP REFER once telephony is wired); the agent stays
        # on the line with no tools and only tells the caller they are being
        # transferred.

    def on_item_added(self, item: Any) -> bool:
        """Follow the conversation. True when the goodbye or the 997 advice has
        been heard in full, so the call can be closed."""
        role = getattr(item, "role", None)
        if role == "user":
            # The whole committed user turn (all final segments), before the LLM's tools run.
            self.call.add_user_turn(item.text_content or "")
        elif role == "assistant" and not item.interrupted:
            # The caller now answers this reply: older words no longer belong to the answer.
            self.call.user_turns = []
            return self._ending and self.call.is_last_line(item)
        return False

    # ------------------------------------------------------------------- #
    # Turns that need no LLM call
    # ------------------------------------------------------------------- #

    async def llm_node(
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool], model_settings: ModelSettings
    ) -> AsyncIterator[llm.ChatChunk | str]:
        reply = await self._reply_without_llm(chat_ctx, tools)
        if reply is not None:
            yield reply
            return
        async for chunk in Agent.default.llm_node(self, chat_ctx, tools, model_settings):
            yield chunk

    async def _reply_without_llm(
        self, chat_ctx: llm.ChatContext, tools: list[llm.Tool]
    ) -> Optional[llm.ChatChunk | str]:
        """The fixed line for the last FSM turn, or the tool call for a plain
        answer. None: ask the LLM. Changes nothing itself, because LiveKit may
        start a reply early and throw it away."""
        last = self.call.last_result
        if self._ending and last and last.speech:
            return last.speech  # the caller spoke over the goodbye: say it again
        items = list(chat_ctx.items)
        if last and any(_is_message(i, "system") and i.text_content == last.say for i in items):
            return None  # generate_reply() asked the LLM to word this result
        items = [i for i in items if i.type in ("function_call", "function_call_output")
                 or _is_message(i, "user", "assistant")]

        if items and items[-1].type == "function_call_output":
            several = len(items) > 1 and items[-2].type == "function_call_output"
            if last and items[-1].output == last.say and not several:
                return last.speech
            return None

        turns: list[str] = []
        while items and _is_message(items[-1], "user"):
            turns.insert(0, items.pop().text_content or "")
        if not turns:
            return None
        heard = bool(items) and _is_message(items[-1], "assistant") and self.call.is_last_line(items[-1])
        answer = self.call.fsm.read_answer(self.call.ctx, turns, question_heard=heard)
        if answer is None or answer.action not in {t.info.name for t in tools if hasattr(t, "info")}:
            return None
        if not answer.complete:
            # Half a number: the caller may only be pausing. If they go on, their
            # new turn replaces this reply.
            await self._wait_for_silence(LIMITS.digit_pause_seconds)
        logger.info("Session %s: %s read without the LLM", self.call.ctx.session_id, answer.action)
        return _tool_call(answer)

    async def _wait_for_silence(self, seconds: float) -> None:
        quiet_since = time.monotonic()
        while time.monotonic() - quiet_since < seconds:
            if self.session.user_state == "speaking":
                quiet_since = time.monotonic()
            await asyncio.sleep(0.1)

    # ------------------------------------------------------------------- #
    # Tools (the LLM extracts; the FSM decides)
    # ------------------------------------------------------------------- #

    @function_tool()
    async def select_language_and_intent(
        self,
        run_ctx: RunContext,
        language: str,
        intent: Optional[str] = None,
        new_patient: Optional[bool] = None,
    ) -> str:
        """Record the caller's language and, if they said it, what they want.

        Args:
            language: "ar" for Arabic, "en" for English, "ml" for Malayalam or "ta" for Tamil (the
                language the caller chose or is speaking).
            intent: "book", "reschedule" or "cancel" if the caller said what they want; otherwise omit.
            new_patient: true only if the caller already said this is their first visit; otherwise omit.
        """
        return await self.act(
            "select_language_and_intent", language=language, intent=intent, new_patient=new_patient
        )

    @function_tool()
    async def submit_identifier(self, run_ctx: RunContext, id_number: str) -> str:
        """Submit the 10-digit National ID, Iqama or Border number the caller said.

        Args:
            id_number: The digits exactly as spoken (Arabic or Western digits are both fine).
                Leave out any words around them, such as "my Iqama number is".
        """
        return await self.act("submit_identifier", id_number=id_number)

    @function_tool()
    async def confirm_rejected_id(self, run_ctx: RunContext) -> str:
        """The caller says the ID that was just rejected is correct (e.g. "that's correct", "yes, it's right")."""
        return await self.act("confirm_rejected_id")

    @function_tool()
    async def submit_patient_status(
        self,
        run_ctx: RunContext,
        for_self: Optional[bool] = None,
        visited_before: Optional[bool] = None,
    ) -> str:
        """Record who the appointment is for and whether the patient has visited before.
        Call it after each answer; pass only what the caller has said.

        Args:
            for_self: true if the appointment is for the caller, false if for someone else (e.g. a family member).
            visited_before: true if the patient has visited the hospital before, false if this is their first visit.
        """
        return await self.act("submit_patient_status", for_self=for_self, visited_before=visited_before)

    @function_tool()
    async def declare_new_patient(self, run_ctx: RunContext) -> str:
        """The caller says this is their first visit to the hospital or that they are a new patient."""
        return await self.act("declare_new_patient")

    @function_tool()
    async def verify_dob(self, run_ctx: RunContext, date_of_birth: str) -> str:
        """Submit the caller's date of birth for identity verification.

        Args:
            date_of_birth: Gregorian date as YYYY-MM-DD.
        """
        return await self.act("verify_dob", date_of_birth=date_of_birth)

    @function_tool()
    async def submit_pdpl_consent(self, run_ctx: RunContext, consented: bool) -> str:
        """Record whether the caller consents to creating a medical file (PDPL).

        Args:
            consented: True only if the caller clearly agreed.
        """
        return await self.act("submit_pdpl_consent", consented=consented)

    @function_tool()
    async def submit_new_patient_details(
        self,
        run_ctx: RunContext,
        item: Literal["full_name", "date_of_birth", "id_number", "mobile", "mobile_confirmed"],
        value: str,
    ) -> str:
        """Submit the one new-patient detail the caller just gave or corrected. Never send a
        detail again that did not change. For two details in one sentence, call it twice.

        Args:
            item: Which detail it is.
            value: full_name: the patient's full name. date_of_birth: Gregorian date as YYYY-MM-DD.
                id_number: the 10-digit National ID, Iqama or Border number, digits exactly as heard.
                mobile: the Saudi mobile number, digits exactly as heard (never add, drop or fix one).
                mobile_confirmed: the caller's answer after you read the mobile number back: "yes",
                or "no" for no or "I'll repeat it".
        """
        detail: Any = value
        if item == "mobile_confirmed":
            detail = {"yes": True, "true": True, "no": False, "false": False}.get(value.strip().lower())
        return await self.act("submit_new_patient_details", **{item: detail})

    @function_tool()
    async def verify_otp_code(self, run_ctx: RunContext, code: str) -> str:
        """Submit the SMS verification code the caller read out.

        Args:
            code: The digits of the code.
        """
        return await self.act("verify_otp_code", code=code)

    @function_tool()
    async def select_clinical_need(
        self,
        run_ctx: RunContext,
        specialty_id: Optional[str] = None,
        use_recent_visit: bool = False,
        symptoms: Optional[str] = None,
        doctor_name: Optional[str] = None,
    ) -> str:
        """Record which clinic the patient needs, after the caller agreed to it.

        Args:
            specialty_id: The clinic id from the clinic list in CURRENT STEP.
            use_recent_visit: True if the caller wants a follow-up with their recent clinic/doctor.
            symptoms: A short summary of the problem the caller described, if any.
            doctor_name: The doctor the caller asked for, if any, in English letters without "Dr".
        """
        return await self.act_with_filler(
            run_ctx, "select_clinical_need", specialty_id=specialty_id, use_recent_visit=use_recent_visit,
            symptoms=symptoms, doctor_name=doctor_name,
        )

    @function_tool()
    async def submit_safety_answer(self, run_ctx: RunContext, severe: bool) -> str:
        """Record the caller's answer to the safety question.

        Args:
            severe: True if they have trouble breathing, chest pain, or anything severe now.
        """
        return await self.act_with_filler(run_ctx, "submit_safety_answer", severe=severe)

    @function_tool()
    async def request_other_slots(
        self,
        run_ctx: RunContext,
        preferred_date: Optional[str] = None,
        time_of_day: Optional[str] = None,
        doctor_name: Optional[str] = None,
    ) -> str:
        """Search again when none of the offered slots suit the caller, or they want a certain doctor.

        Args:
            preferred_date: Preferred date as YYYY-MM-DD, if given.
            time_of_day: "morning", "afternoon" or "evening", if given.
            doctor_name: The doctor the caller asks for, in English letters without "Dr"; "any" if
                they now accept any doctor. Leave out if they did not mention a doctor.
        """
        return await self.act_with_filler(
            run_ctx, "request_other_slots", preferred_date=preferred_date, time_of_day=time_of_day,
            doctor_name=doctor_name,
        )

    @function_tool()
    async def select_slot(self, run_ctx: RunContext, option: int) -> str:
        """Choose one of the offered slots.

        Args:
            option: The option number from CURRENT STEP (1 or 2).
        """
        return await self.act("select_slot", option=option)

    @function_tool()
    async def confirm_action(self, run_ctx: RunContext, confirmed: bool) -> str:
        """Record the caller's yes/no answer to the current confirmation question.

        Args:
            confirmed: True only if the caller explicitly said yes; False for no.
        """
        return await self.act("confirm_action", confirmed=confirmed)

    @function_tool()
    async def select_upcoming_appointment(self, run_ctx: RunContext, option: int) -> str:
        """Choose which upcoming appointment the caller means.

        Args:
            option: The appointment number from CURRENT STEP.
        """
        return await self.act("select_upcoming_appointment", option=option)

    @function_tool()
    async def submit_reschedule_preference(
        self, run_ctx: RunContext, preferred_date: Optional[str] = None, time_of_day: Optional[str] = None
    ) -> str:
        """Record when the caller would like the new appointment.

        Args:
            preferred_date: Preferred date as YYYY-MM-DD, if given.
            time_of_day: "morning", "afternoon" or "evening", if given.
        """
        return await self.act_with_filler(
            run_ctx, "submit_reschedule_preference", preferred_date=preferred_date, time_of_day=time_of_day
        )

    @function_tool()
    async def provide_cancellation_reason(
        self, run_ctx: RunContext, wants_reschedule_instead: bool, reason: Optional[str] = None
    ) -> str:
        """Record the caller's answer to the offer to reschedule instead of cancelling.

        Args:
            wants_reschedule_instead: True if they would rather reschedule.
            reason: Short cancellation reason, if they gave one.
        """
        return await self.act(
            "provide_cancellation_reason", wants_reschedule_instead=wants_reschedule_instead, reason=reason
        )

    @function_tool()
    async def submit_whatsapp_consent(self, run_ctx: RunContext, agreed: bool) -> str:
        """Record whether the caller allows the confirmation and reminder by WhatsApp.

        Args:
            agreed: True only if the caller clearly said yes; False for no.
        """
        return await self.act("submit_whatsapp_consent", agreed=agreed)

    @function_tool()
    async def trigger_emergency_escalation(self, run_ctx: RunContext) -> str:
        """Call immediately if the caller describes an acute emergency (chest pain,
        trouble breathing, severe bleeding, unconsciousness, stroke)."""
        return await self.act("trigger_emergency_escalation")

    @function_tool()
    async def request_human_reception(self, run_ctx: RunContext) -> str:
        """Transfer to a human receptionist when the caller asks for a person."""
        return await self.act("request_human_reception")

    @function_tool()
    async def report_unclear_input(self, run_ctx: RunContext) -> str:
        """Call when the caller's answer does not fit the current question."""
        return await self.act("report_unclear_input")


# --------------------------------------------------------------------------- #
# LiveKit entrypoint
# --------------------------------------------------------------------------- #

async def _caller_number(job_ctx: JobContext) -> Optional[str]:
    """ANI from the SIP participant, if this is a phone call."""
    try:
        participant = await asyncio.wait_for(job_ctx.wait_for_participant(), timeout=10)
    except asyncio.TimeoutError:
        return None
    attrs = getattr(participant, "attributes", None)
    if not isinstance(attrs, Mapping):
        return None

    number = attrs.get("sip.phoneNumber")
    if not isinstance(number, str):
        return None

    cleaned = number.strip()
    return cleaned or None
    


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(job_ctx: JobContext) -> None:
    await job_ctx.connect()

    his_client = await asyncio.to_thread(HISClient)
    call = HospitalCallSession(his_client, caller_number=await _caller_number(job_ctx))
    logger.info("Session %s started", call.ctx.session_id)

    async def cleanup() -> None:
        # Always release uncommitted slot holds when the room goes away.
        call.ctx = await call.fsm.cleanup_holds(call.ctx)
        await his_client.aclose()
        logger.info("Session %s ended; holds released and resources closed", call.ctx.session_id)

    job_ctx.add_shutdown_callback(cleanup)

    stt_engine = deepgram.STT(
        model="nova-3-medical" if GREETING_STT_LANGUAGE == "en" else "nova-3",
        language=GREETING_STT_LANGUAGE,
        keyterm=STT_KEYTERMS_EN if GREETING_STT_LANGUAGE == "en" else STT_KEYTERMS_GREETING,
        interim_results=True,
    )
    llm_engine = lk_openai.LLM(model=LLM_SETTINGS.model, temperature=LLM_SETTINGS.temperature)

    @llm_engine.on("error")
    def _on_llm_error(ev: Any) -> None:
        chain = []
        cause = ev.error.__cause__
        while cause is not None and len(chain) < 5:
            chain.append(f"{type(cause).__module__}.{type(cause).__name__}")
            cause = cause.__cause__ or cause.__context__
        logger.warning(
            "LLM error in session %s (recoverable=%s): %s | cause chain: %s",
            call.ctx.session_id, ev.recoverable, type(ev.error).__name__, " <- ".join(chain) or "none",
        )

    tts_engine = build_tts(TTS_VOICES[Language.ENGLISH])
    vad_engine = silero.VAD.load(
        min_speech_duration=VAD_SETTINGS.min_speech_duration,
        min_silence_duration=VAD_SETTINGS.min_silence_duration,
        activation_threshold=VAD_SETTINGS.activation_threshold,
    )

    agent = HospitalAgent(call)
    session = AgentSession(stt=stt_engine, llm=llm_engine, tts=tts_engine, vad=vad_engine)

    async def apply_out_of_band(result: Optional[TurnResult]) -> None:
        """Apply a turn that did not come from an LLM tool (emergency guard,
        DTMF) and have the agent speak the next step."""
        if result is None:
            return
        await agent.apply(result)
        session.interrupt()
        if result.speech:
            # The goodbye and the 997 advice are said once, in full, before the call closes.
            session.say(result.speech, allow_interruptions=not agent._ending)
        else:
            session.generate_reply(instructions=result.say)

    async def guard_transcript(transcript: str) -> None:
        try:
            async with call.lock:
                result = await call.fsm.check_transcript(call.ctx, transcript)
            if result is not None:
                logger.warning("Session %s: emergency language detected", call.ctx.session_id)
                await apply_out_of_band(result)
        except Exception:
            logger.exception("Emergency guard failed for session %s", call.ctx.session_id)

    @session.on("user_input_transcribed")
    def _on_transcribed(ev: Any) -> None:
        if ev.is_final and ev.transcript:
            asyncio.create_task(guard_transcript(ev.transcript))

    @session.on("conversation_item_added")
    def _on_item_added(ev: Any) -> None:
        if agent.on_item_added(ev.item):
            logger.info("Session %s: closing call", call.ctx.session_id)
            session.shutdown()

    async def delete_room() -> None:
        await job_ctx.delete_room()

    @session.on("close")
    def _on_close(ev: Any) -> None:
        # The agent ended the call: disconnect the caller too, not only the agent.
        if agent._ending:
            job_ctx.add_shutdown_callback(delete_room)
            job_ctx.shutdown(reason="call completed")

    async def handle_dtmf(digit: str) -> None:
        try:
            async with call.lock:
                if digit == "*":
                    call.dtmf_buffer = ""
                    return
                expected = call.fsm.expected_dtmf_length(call.ctx)
                if expected is None:
                    return
                if digit != "#":
                    call.dtmf_buffer += digit
                if digit == "#" or len(call.dtmf_buffer) >= expected:
                    digits, call.dtmf_buffer = call.dtmf_buffer, ""
                    call.take_transcript()  # typed entry: spoken words before it are stale
                    result = await call.fsm.handle_dtmf(call.ctx, digits)
                else:
                    return
            await apply_out_of_band(result)
        except Exception:
            logger.exception("DTMF handling failed for session %s", call.ctx.session_id)

    @job_ctx.room.on("sip_dtmf_received")
    def _on_dtmf(dtmf: rtc.SipDTMF) -> None:
        asyncio.create_task(handle_dtmf(dtmf.digit))

    await session.start(
        agent=agent,
        room=job_ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )
    if demo_feed.enabled():
        agent.feed = demo_feed.DemoFeed(job_ctx.room, call.fsm)
        agent.feed.publish(call.ctx)
    session.say(
        BILINGUAL_GREETING.format(hospital_name=HOSPITAL_NAME, hospital_name_ar=HOSPITAL_NAME_AR),
        allow_interruptions=True,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli.run_app(server)
