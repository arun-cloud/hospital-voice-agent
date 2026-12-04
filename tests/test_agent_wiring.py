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
    assert agent.call.ctx.state == CallState.COLLECT_IDENTIFIER
    assert "submit_identifier" in tool_names(agent)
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
