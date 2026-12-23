"""
agent.py
--------
LiveKit Agents entrypoint for the hospital appointment voice agent.

Pipeline: Silero VAD + BVC noise cancellation -> Deepgram Nova-3 STT
(ar-SA / en medical) -> OpenAI gpt-4o-mini (function tools) -> Fish Audio
TTS (Arabic / English voices).

Who decides what:
  - state_machine.HospitalFSM owns every transition. Each LLM tool below is a
    thin extractor: it passes what the caller said to `fsm.handle_turn`, and
    the FSM validates it, calls the gateway and picks the next state.
  - After every turn the agent swaps its instructions to the new CURRENT
    STEP and exposes only the tools that step allows, so the model cannot
    jump ahead (e.g. book before identity is verified).
  - Guards that must not depend on the model run here in code: the
    emergency keyword check on every final transcript, DTMF keypad input,
    and releasing slot holds when the room shuts down.

Each LiveKit job (one call) runs in its own worker process; CallContext
lives only in that process's memory.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Mapping, Optional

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
    RoomInputOptions,
    RunContext,
    cli,
    function_tool,
)
from livekit.plugins import deepgram, fishaudio, noise_cancellation, openai as lk_openai, silero

from config import (
    BILINGUAL_GREETING,
    GREETING_INSTRUCTIONS,
    GREETING_STT_LANGUAGE,
    HOSPITAL_NAME,
    HOSPITAL_NAME_AR,
    LIMITS,
    LLM_SETTINGS,
    SLOT_SEARCH_FILLER,
    STT_KEYTERMS_AR,
    STT_KEYTERMS_EN,
    SYSTEM_PROMPTS,
    TTS_VOICES,
    VAD_SETTINGS,
    CallState,
    Language,
)
from escalation import EscalationEngine
from his_client import HISClient
from state_machine import (
    CallContext,
    HospitalFSM,
    TurnResult,
    allowed_actions,
    new_call_context,
)

logger = logging.getLogger("agent")

# Actions that read the caller's own words (digits, yes/no) in code.
_TRANSCRIPT_ACTIONS = frozenset({"report_unclear_input", "submit_new_patient_details"})
_MAX_PENDING_TURNS = 3  # a number said over a few short turns ("zero five" ... "seven six eight ...")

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
        # Caller turns since the last FSM turn. Digits (ID, mobile) are taken from
        # here in code, never from the model's rewrite of them.
        self.user_turns: list[str] = []

    def add_user_turn(self, text: str) -> None:
        if text and text.strip():
            self.user_turns = [*self.user_turns, text.strip()][-_MAX_PENDING_TURNS:]

    def take_transcript(self) -> str:
        """What the caller said since the last FSM turn, and start afresh."""
        text, self.user_turns = " ".join(self.user_turns), []
        return text


def build_instructions(fsm: HospitalFSM, ctx: CallContext) -> str:
    if ctx.language is None:
        base = GREETING_INSTRUCTIONS.format(hospital_name=HOSPITAL_NAME)
    else:
        base = SYSTEM_PROMPTS[ctx.language].format(hospital_name=HOSPITAL_NAME)
    return f"{base}\n\n{fsm.describe(ctx)}"


# --------------------------------------------------------------------------- #
# Agent: one tool per FSM action
# --------------------------------------------------------------------------- #

class HospitalAgent(Agent):
    def __init__(self, call: HospitalCallSession):
        self.call = call
        super().__init__(instructions=build_instructions(call.fsm, call.ctx))
        self._all_tools = {tool.info.name: tool for tool in self.tools}
        self._ending = False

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
        if old.language != new.language and new.language is not None:
            self._switch_language(new.language)
        if old.state != new.state or old.language != new.language or result.accepted:
            await self.update_instructions(build_instructions(self.call.fsm, new))
            await self._sync_tools()
        if new.is_terminal and not old.is_terminal:
            self._on_terminal(new)

    async def _sync_tools(self) -> None:
        names = allowed_actions(self.call.ctx.state)
        await self.update_tools([tool for name, tool in self._all_tools.items() if name in names])

    def _switch_language(self, language: Language) -> None:
        """Lock STT and TTS to the caller's language for the rest of the call."""
        try:
            session = self.session
        except RuntimeError:  # not attached to a running session (tests)
            return
        stt = session.stt
        if isinstance(stt, deepgram.STT):
            if language == Language.ARABIC:
                stt.update_options(model="nova-3", language="ar-SA", keyterm=STT_KEYTERMS_AR)
            else:
                stt.update_options(model="nova-3-medical", language="en", keyterm=STT_KEYTERMS_EN)
        tts = session.tts
        if isinstance(tts, fishaudio.TTS):
            tts.update_options(voice_id=TTS_VOICES[language].voice_id)
        logger.info("Session %s: language locked to %s", self.call.ctx.session_id, language.value)

    def _on_terminal(self, ctx: CallContext) -> None:
        logger.info("Session %s: terminal state %s", ctx.session_id, ctx.state.value)
        if ctx.state in (CallState.END_CALL, CallState.EMERGENCY_ESCALATION):
            # Hang up once the goodbye / 997 advice has been spoken.
            self._ending = True
        # HUMAN_RECEPTION_HANDOFF: EscalationEngine has already invoked the
        # transfer sink (SIP REFER once telephony is wired); the agent stays
        # on the line with no tools and only tells the caller they are being
        # transferred.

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
            language: "ar" for Arabic or "en" for English (the language the caller chose or is speaking).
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
        full_name: Optional[str] = None,
        date_of_birth: Optional[str] = None,
        id_number: Optional[str] = None,
        mobile: Optional[str] = None,
        mobile_confirmed: Optional[bool] = None,
    ) -> str:
        """Submit the new-patient detail the caller just gave (one per turn is normal).

        Args:
            full_name: Patient's full name.
            date_of_birth: Gregorian date as YYYY-MM-DD.
            id_number: 10-digit National ID, Iqama or Border number, digits exactly as heard.
            mobile: Saudi mobile number, the digits exactly as heard (never add, drop or fix one).
            mobile_confirmed: the caller's answer after you read the mobile number back: true for
                yes, false for no or "I'll repeat it"; otherwise omit.
        """
        return await self.act(
            "submit_new_patient_details", full_name=full_name, date_of_birth=date_of_birth,
            id_number=id_number, mobile=mobile, mobile_confirmed=mobile_confirmed,
        )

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
    


@server.rtc_session(agent_name="hospital-voice-agent")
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
        keyterm=STT_KEYTERMS_EN if GREETING_STT_LANGUAGE == "en" else STT_KEYTERMS_EN + STT_KEYTERMS_AR,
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

    english_voice = TTS_VOICES[Language.ENGLISH]
    tts_engine = fishaudio.TTS(
        model=english_voice.model.split("/", 1)[1],
        voice_id=english_voice.voice_id,
        speed=float(english_voice.speed),
        latency_mode="balanced",
    )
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
        # The whole committed user turn (all final segments), before the LLM's tools run.
        item = ev.item
        if getattr(item, "role", None) == "user":
            call.add_user_turn(getattr(item, "text_content", None) or "")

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

    closing: dict[str, bool] = {"started": False}

    async def close_after(handle: Any) -> None:
        try:
            await handle.wait_for_playout()
        finally:
            logger.info("Session %s: closing call", call.ctx.session_id)
            session.shutdown()

    @session.on("speech_created")
    def _on_speech_created(ev: Any) -> None:
        # The first speech after END_CALL / EMERGENCY is the goodbye or the
        # 997 advice: hang up once it has been played.
        if agent._ending and not closing["started"]:
            closing["started"] = True
            asyncio.create_task(close_after(ev.speech_handle))

    await session.start(
        agent=agent,
        room=job_ctx.room,
        room_input_options=RoomInputOptions(noise_cancellation=noise_cancellation.BVC()),
    )
    session.say(
        BILINGUAL_GREETING.format(hospital_name=HOSPITAL_NAME, hospital_name_ar=HOSPITAL_NAME_AR),
        allow_interruptions=True,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli.run_app(server)
