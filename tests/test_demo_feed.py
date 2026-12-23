"""The demo call screen feed: right details, no private numbers, never breaks a call."""

import json

import pytest

import demo_feed
from config import CallState
from test_fsm import MOBILE, NID, build, start, verified

pytestmark = pytest.mark.asyncio


class FakeRoom:
    def __init__(self, fail=False):
        self.sent = []
        self.fail = fail
        self.local_participant = self

    async def set_attributes(self, attributes):
        if self.fail:
            raise RuntimeError("room closed")
        self.sent.append(json.loads(attributes[demo_feed.ATTRIBUTE]))


async def test_off_unless_enabled(monkeypatch):
    monkeypatch.delenv("DEMO_FEED", raising=False)
    assert not demo_feed.enabled()
    monkeypatch.setenv("DEMO_FEED", "true")
    assert demo_feed.enabled()


async def test_name_hidden_until_verified_and_numbers_never_sent():
    fsm, _, _ = build()
    room = FakeRoom()
    feed = demo_feed.DemoFeed(room, fsm)
    ctx = await start(fsm)
    feed.publish(ctx)
    await feed.flush()
    assert room.sent[-1]["state"] == "COLLECT_IDENTIFIER" and room.sent[-1]["keypad"] == 10

    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    feed.publish(ctx)
    await feed.flush()
    assert ctx.patient_name and room.sent[-1]["patient"] == ""

    ctx = (await fsm.handle_turn(ctx, "verify_dob", date_of_birth="1990-04-12")).ctx
    feed.publish(ctx)
    await feed.flush()
    assert room.sent[-1]["patient"] == "Test Patient" and room.sent[-1]["keypad"] == 0
    everything = json.dumps(room.sent)
    assert NID not in everything and MOBILE not in everything and "1990" not in everything


async def test_shows_the_chosen_slot():
    fsm, gw, _ = build()
    ctx = await verified(fsm)
    ctx = ctx.evolve(state=CallState.CONFIRM_BOOKING, specialty_name="Cardiology", selected_slot=gw.slots[0])
    data = demo_feed.snapshot(ctx, None)
    assert (data["clinic"], data["doctor"], data["time"]) == ("Cardiology", "Dr. Sami", gw.slots[0]["start_time"])


async def test_unchanged_details_are_sent_once_and_failures_are_swallowed():
    fsm, _, _ = build()
    ctx = await start(fsm)
    room = FakeRoom()
    feed = demo_feed.DemoFeed(room, fsm)
    feed.publish(ctx)
    feed.publish(ctx)
    await feed.flush()
    assert len(room.sent) == 1
    broken = demo_feed.DemoFeed(FakeRoom(fail=True), fsm)
    broken.publish(ctx)
    await broken.flush()
