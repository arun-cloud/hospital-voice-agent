"""
demo_feed.py
------------
Publishes the current call step to the demo call screen (hospital-voice-demo).

Off unless DEMO_FEED=true, because the details include the patient's name. IDs,
mobiles, dates of birth and SMS codes are never published.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Optional

from config import CallState
from state_machine import CallContext

logger = logging.getLogger("demo_feed")

ATTRIBUTE = "demo.call"

_EXISTING_APPOINTMENT_STATES = frozenset({
    CallState.GATHER_RESCHEDULE_PREFERENCE,
    CallState.CAPTURE_CANCELLATION_REASON,
    CallState.CONFIRM_CANCEL,
    CallState.CANCEL_COMMITTED,
})


def enabled() -> bool:
    return os.getenv("DEMO_FEED", "false").lower() == "true"


def snapshot(ctx: CallContext, keypad_digits: Optional[int]) -> dict[str, Any]:
    """What the call screen may show."""
    appointment = ctx.selected_slot
    if appointment is None and ctx.state in _EXISTING_APPOINTMENT_STATES:
        appointment = ctx.target_appointment
    appointment = appointment or {}
    # A name is only shown once the caller has proved who they are.
    name = ctx.patient_name if ctx.is_verified else None
    return {
        "state": ctx.state.value,
        "keypad": keypad_digits or 0,
        "patient": name or "",
        "clinic": ctx.specialty_name or appointment.get("department_name") or "",
        "doctor": appointment.get("doctor_name") or "",
        "time": appointment.get("start_time") or "",
        "reference": ctx.booking_reference or "",
    }


class DemoFeed:
    """Sends each change in the background, so the call never waits for the screen."""

    def __init__(self, room: Any, fsm: Any):
        self._room = room
        self._fsm = fsm
        self._last: Optional[dict[str, Any]] = None
        self._sending: Optional[asyncio.Task[None]] = None

    def publish(self, ctx: CallContext) -> None:
        data = snapshot(ctx, self._fsm.expected_dtmf_length(ctx))
        if data == self._last:
            return
        self._last = data
        self._sending = asyncio.create_task(self._send(data, self._sending))

    async def flush(self) -> None:
        if self._sending is not None:
            await self._sending

    async def _send(self, data: dict[str, Any], previous: Optional[asyncio.Task[None]]) -> None:
        if previous is not None:
            await previous  # keep the steps in order
        try:
            await self._room.local_participant.set_attributes({ATTRIBUTE: json.dumps(data, ensure_ascii=False)})
        except Exception as exc:
            logger.warning("Demo feed update failed: %s", type(exc).__name__)
