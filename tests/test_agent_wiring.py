"""The agent exposes only the tools the current FSM state allows and keeps
its instructions in step with the state."""

import os

import pytest

os.environ.setdefault("HIS_API_BASE_URL", "http://his.test")

from agent import HospitalAgent, HospitalCallSession  # noqa: E402
from config import CallState  # noqa: E402
from fakes import FakeGateway, make_valid_id  # noqa: E402

pytestmark = pytest.mark.asyncio


def tool_names(agent):
    return sorted(t.info.name for t in agent.tools)


async def test_tools_follow_state():
    gw = FakeGateway()
    nid = make_valid_id("1")
    gw.patients[nid] = {"patient_id": "P1", "mrn": "M1", "full_name": "N", "mobile": "0551234567",
                        "date_of_birth": "1990-04-12"}
    agent = HospitalAgent(HospitalCallSession(gw))
    await agent.on_enter()
    assert "select_language_and_intent" in tool_names(agent)
    assert "select_slot" not in tool_names(agent)

    await agent.select_language_and_intent(None, language="en", intent="book")
    assert agent.call.ctx.state == CallState.CHECK_PATIENT_STATUS
    assert "submit_patient_status" in tool_names(agent)
    assert "submit_identifier" not in tool_names(agent)
    assert "CURRENT STEP: CHECK_PATIENT_STATUS" in agent.instructions

    await agent.submit_patient_status(None, for_self=True, visited_before=True)
    assert agent.call.ctx.state == CallState.COLLECT_IDENTIFIER
    assert "submit_identifier" in tool_names(agent)
    assert "declare_new_patient" in tool_names(agent)
    assert "confirm_rejected_id" in tool_names(agent)
    assert "verify_dob" not in tool_names(agent)
    assert "CURRENT STEP: COLLECT_IDENTIFIER" in agent.instructions

    await agent.submit_identifier(None, id_number=nid)
    reply = await agent.verify_dob(None, date_of_birth="1990-04-12")
    assert agent.call.ctx.state == CallState.NARROW_CLINICAL_NEED
    assert "Cardiology" in reply and "select_clinical_need" in tool_names(agent)


async def test_terminal_state_removes_all_but_nothing_tools():
    agent = HospitalAgent(HospitalCallSession(FakeGateway()))
    await agent.on_enter()
    await agent.trigger_emergency_escalation(None)
    assert agent.call.ctx.state == CallState.EMERGENCY_ESCALATION
    assert tool_names(agent) == []
    assert agent._ending


async def test_new_patient_path_exposes_details_tool_with_id_and_mobile_check():
    gw = FakeGateway()
    agent = HospitalAgent(HospitalCallSession(gw))
    await agent.on_enter()
    await agent.select_language_and_intent(None, language="en", intent="book")
    await agent.submit_patient_status(None, for_self=True, visited_before=False)
    assert agent.call.ctx.state == CallState.NEW_PATIENT_CONSENT
    assert tool_names(agent).count("submit_pdpl_consent") == 1 and "submit_identifier" not in tool_names(agent)
    await agent.submit_pdpl_consent(None, consented=True)
    assert "submit_new_patient_details" in tool_names(agent)
    await agent.submit_new_patient_details(None, "full_name", "John Doe")
    await agent.submit_new_patient_details(None, "date_of_birth", "1984-01-01")
    await agent.submit_new_patient_details(None, "id_number", make_valid_id("2"))
    await agent.submit_new_patient_details(None, "mobile", "0501112222")
    await agent.submit_new_patient_details(None, "mobile_confirmed", "yes")
    assert agent.call.ctx.state == CallState.SMS_OTP_CHALLENGE


async def test_mobile_digits_come_from_the_callers_turn_not_the_model():
    gw = FakeGateway()
    agent = HospitalAgent(HospitalCallSession(gw))
    await agent.on_enter()
    await agent.select_language_and_intent(None, language="en", intent="book")
    await agent.submit_patient_status(None, for_self=True, visited_before=False)
    await agent.submit_pdpl_consent(None, consented=True)
    await agent.submit_new_patient_details(None, "full_name", "John Doe")
    await agent.submit_new_patient_details(None, "date_of_birth", "1984-01-01")
    await agent.submit_new_patient_details(None, "id_number", make_valid_id("2"))
    agent.call.add_user_turn("Zero five.")  # a number said over two short turns
    agent.call.add_user_turn("Seven six eight. One four three six four.")
    await agent.submit_new_patient_details(None, "mobile", "05768414364")
    assert agent.call.ctx.new_patient["mobile"] == "0576814364" and agent.call.user_turns == []


@pytest.mark.parametrize("language,word", [("en", "One moment"), ("ar", "لحظة")])
async def test_slot_search_plays_a_wait_message_in_the_callers_language(language, word):
    from contextlib import asynccontextmanager

    fillers = []

    class RunCtx:
        @asynccontextmanager
        async def with_filler(self, source, *, delay):
            fillers.append((source, delay))
            yield

    agent = HospitalAgent(HospitalCallSession(FakeGateway()))
    await agent.on_enter()
    await agent.select_language_and_intent(None, language=language, intent="book")
    agent.call.ctx = agent.call.ctx.evolve(
        state=CallState.NARROW_CLINICAL_NEED, departments=tuple(FakeGateway().departments))
    await agent.select_clinical_need(RunCtx(), specialty_id="10")
    assert agent.call.ctx.state == CallState.FETCH_SLOTS
    assert len(fillers) == 1 and fillers[0][0].startswith(word) and fillers[0][1] > 0


async def test_whatsapp_question_exposes_only_its_own_tool():
    agent = HospitalAgent(HospitalCallSession(FakeGateway()))
    agent.call.ctx = agent.call.ctx.evolve(
        state=CallState.WHATSAPP_CONSENT, mobile_on_file="0551234567",
        pending_message={"event": "booking_confirmed", "appointment_id": "101"})
    await agent.on_enter()
    assert "submit_whatsapp_consent" in tool_names(agent) and "confirm_action" not in tool_names(agent)
    await agent.submit_whatsapp_consent(None, agreed=True)
    assert agent.call.ctx.state == CallState.CLOSING


async def test_greeting_keyterms_stay_under_the_deepgram_limit():
    from config import STT_KEYTERMS_GREETING
    # Deepgram allows 500 tokens in total. A token is at least one byte, so bytes are a safe upper limit.
    assert sum(len(term.encode()) for term in STT_KEYTERMS_GREETING) <= 500


class _Session:
    """The parts of a live session that a language switch touches."""

    def __init__(self):
        from livekit.plugins import deepgram, fishaudio
        self.stt = deepgram.STT(api_key="x")
        self.tts = fishaudio.TTS(api_key="x", voice_id="start")


@pytest.mark.parametrize("language,model,code", [("en", "nova-3-medical", "en"), ("ar", "nova-3", "ar-SA")])
async def test_english_and_arabic_keep_deepgram_and_fish_audio(monkeypatch, language, model, code):
    from livekit.agents import utils
    session = _Session()
    monkeypatch.setattr(HospitalAgent, "session", property(lambda self: session))
    agent = HospitalAgent(HospitalCallSession(FakeGateway()))
    await agent.select_language_and_intent(None, language=language, intent="book")
    assert (session.stt._opts.model, str(session.stt._opts.language)) == (model, code)
    assert session.tts._opts.voice_id != "start"
    assert not utils.is_given(agent.stt) and not utils.is_given(agent.tts)


@pytest.mark.parametrize("language,code", [("ml", "ml-IN"), ("ta", "ta-IN")])
async def test_malayalam_and_tamil_use_sarvam(monkeypatch, language, code):
    monkeypatch.setenv("SARVAM_API_KEY", "x")
    session = _Session()
    monkeypatch.setattr(HospitalAgent, "session", property(lambda self: session))
    agent = HospitalAgent(HospitalCallSession(FakeGateway()))
    await agent.select_language_and_intent(None, language=language, intent="book")
    assert agent.stt.provider == agent.tts.provider == "Sarvam"
    assert (agent.stt.model, str(agent.stt._opts.language)) == ("saaras:v4", code)
    assert (agent.tts.model, str(agent.tts._opts.target_language_code)) == ("bulbul:v3", code)


async def test_missing_sarvam_key_does_not_break_the_call(monkeypatch, caplog):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    session = _Session()
    monkeypatch.setattr(HospitalAgent, "session", property(lambda self: session))
    agent = HospitalAgent(HospitalCallSession(FakeGateway()))
    await agent.select_language_and_intent(None, language="ml", intent="book")
    assert agent.call.ctx.state == CallState.CHECK_PATIENT_STATUS and "Sarvam AI cannot be used" in caplog.text
