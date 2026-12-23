"""Whole turns through a LiveKit session with a scripted LLM: which turns need
the LLM, what is spoken, and when the call closes."""

import json
import os

import pytest

os.environ.setdefault("HIS_API_BASE_URL", "http://his.test")

from livekit.agents import AgentSession, llm  # noqa: E402

import agent as agent_module  # noqa: E402
from agent import HospitalAgent, HospitalCallSession  # noqa: E402
from config import CallState  # noqa: E402
from fakes import FakeGateway, make_valid_id  # noqa: E402

pytestmark = pytest.mark.asyncio

NID = make_valid_id("1")
SPOKEN_ID = " ".join(NID)


class ScriptedLLM(llm.LLM):
    """Gives the next scripted reply: a text, or a list of (tool, args)."""

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)
        self.requests = 0

    def chat(self, *, chat_ctx, tools=None, conn_options=None, **_):
        self.requests += 1
        assert self.replies, "the LLM was called when the code should have answered"
        return _Stream(self, self.replies.pop(0), chat_ctx, tools or [], conn_options)


class _Stream(llm.LLMStream):
    def __init__(self, owner, reply, chat_ctx, tools, conn_options):
        super().__init__(owner, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._reply = reply

    async def _run(self):
        if isinstance(self._reply, str):
            delta = llm.ChoiceDelta(role="assistant", content=self._reply)
        else:
            delta = llm.ChoiceDelta(role="assistant", tool_calls=[
                llm.FunctionToolCall(name=name, arguments=json.dumps(args), call_id=f"c{i}")
                for i, (name, args) in enumerate(self._reply)])
        self._event_ch.send_nowait(llm.ChatChunk(id="x", delta=delta))


class Call:
    """One call in text mode, wired like the entrypoint."""

    def __init__(self, *llm_replies, gateway=None):
        self.gateway = gateway or FakeGateway()
        self.gateway.patients.setdefault(NID, {
            "patient_id": "P1", "mrn": "M1", "full_name": "Test Patient", "mobile": "0551234567",
            "date_of_birth": "1990-04-12"})
        self.call = HospitalCallSession(self.gateway)
        self.agent = HospitalAgent(self.call)
        self.llm = ScriptedLLM(*llm_replies)
        self.session = AgentSession(llm=self.llm)
        self.closed = False
        self.session.on("conversation_item_added", self._on_item)

    def _on_item(self, ev):
        self.closed = self.agent.on_item_added(ev.item) or self.closed

    async def __aenter__(self):
        await self.session.start(self.agent)
        return self

    async def __aexit__(self, *_):
        await self.session.aclose()

    @property
    def state(self):
        return self.call.ctx.state

    async def says(self, text):
        """The caller says this; what the agent answers."""
        result = await self.session.run(user_input=text)
        return " ".join(e.item.text_content for e in result.events
                        if e.type == "message" and e.item.role == "assistant")

    async def go_to(self, *steps):
        """Skip ahead, as if these steps had just been talked through."""
        for action, args in steps:
            result = await self.call.fsm.handle_turn(self.call.ctx, action, **args)
            await self.agent.apply(result)
        await self.session.say(result.speech)


START = ("select_language_and_intent", {"language": "en", "intent": "book"})
TO_ID = (START, ("submit_patient_status", {"for_self": True, "visited_before": True}))
TO_CONFIRM = (*TO_ID, ("submit_identifier", {"id_number": NID}), ("verify_dob", {"date_of_birth": "1990-04-12"}),
              ("select_clinical_need", {"specialty_id": "10"}), ("select_slot", {"option": 1}))


async def test_fixed_reply_is_spoken_without_a_second_llm_call():
    async with Call([START]) as call:
        assert (await call.says("I want to book an appointment")).startswith("Of course, I can help you with that.")
        assert call.llm.requests == 1


async def test_plain_answers_and_numbers_need_no_llm_call():
    async with Call() as call:
        await call.go_to(START)
        assert await call.says("For me.") == "Have you visited us before?"
        assert "National ID" in await call.says("Yes.")
        assert "date of birth" in await call.says(f"My ID is {SPOKEN_ID}.")
        assert call.state == CallState.VERIFY_IDENTITY and call.llm.requests == 0


async def test_booking_ends_with_goodbye_and_the_call_closes():
    async with Call() as call:
        await call.go_to(*TO_CONFIRM)
        assert (await call.says("Yes, book it.")).startswith("Your appointment is booked.")
        assert not call.closed
        assert (await call.says("No, thank you.")).endswith("Goodbye!")
        assert call.state == CallState.END_CALL and call.closed and call.llm.requests == 0


async def test_call_does_not_close_on_the_line_before_the_goodbye():
    async with Call() as call:
        await call.go_to(*TO_CONFIRM, ("confirm_action", {"confirmed": True}))
        await call.agent.act("confirm_action", confirmed=False)
        await call.session.say("Okay.")
        assert not call.closed
        await call.session.say(call.call.last_result.speech)
        assert call.closed


async def test_unclear_answer_goes_to_the_llm():
    async with Call("Sure, which day suits you?") as call:
        await call.go_to(*TO_CONFIRM)
        assert await call.says("Yes, but on another day") == "Sure, which day suits you?"
        assert call.state == CallState.CONFIRM_BOOKING and call.llm.requests == 1


async def test_yes_after_the_llms_own_question_goes_to_the_llm():
    async with Call("Do you need directions first?", "Take the main gate.") as call:
        await call.go_to(*TO_CONFIRM)
        await call.says("How do I get there?")
        await call.says("Yes")
        assert call.state == CallState.CONFIRM_BOOKING, "that yes was not for the booking"


async def test_two_details_in_one_sentence_are_worded_by_the_llm():
    details = [("submit_new_patient_details", {"item": "full_name", "value": "John Doe"}),
               ("submit_new_patient_details", {"item": "date_of_birth", "value": "1984-01-01"})]
    async with Call(details, "John Doe, born in 1984. What is your ID?") as call:
        await call.go_to(START, ("submit_patient_status", {"for_self": True, "visited_before": False}),
                         ("submit_pdpl_consent", {"consented": True}))
        assert await call.says("John Doe, first of January 1984") == "John Doe, born in 1984. What is your ID?"
        assert call.call.ctx.new_patient == {"full_name": "John Doe", "date_of_birth": "1984-01-01"}


async def test_half_a_number_waits_for_a_pause_before_it_is_used(monkeypatch):
    waits = []

    async def wait(self, seconds):
        waits.append(seconds)

    monkeypatch.setattr(agent_module.HospitalAgent, "_wait_for_silence", wait)
    async with Call() as call:
        await call.go_to(*TO_ID)
        assert "I heard" in await call.says(SPOKEN_ID[:11])
        assert waits == [agent_module.LIMITS.digit_pause_seconds]
        await call.says(SPOKEN_ID)
        assert len(waits) == 1 and call.state == CallState.VERIFY_IDENTITY


async def test_reply_with_instructions_is_worded_by_the_llm():
    async with Call("Your booking is ready to confirm.") as call:
        await call.go_to(*TO_CONFIRM)
        await call.session.generate_reply(user_input="Yes", instructions=call.call.last_result.say)
        assert call.llm.requests == 1 and call.state == CallState.CONFIRM_BOOKING


async def test_reply_heard_in_full_drops_older_caller_words():
    async with Call("Let me check.") as call:
        await call.go_to(*TO_ID)
        await call.says("I am looking for the card")
        assert call.call.user_turns == []
