"""
state_machine.py
-----------------
Deterministic FSM for one call, implementing the spec's state-by-state
matrix (GREETING -> COLLECT_IDENTIFIER -> VERIFY_IDENTITY / new patient ->
booking, reschedule or cancel -> CLOSING), plus the global guards
(emergency override, retry escalation, hold cleanup).

Design:
  - The LLM never chooses a state. It only extracts what the caller said and
    calls a tool; agent.py turns every tool call into
    `HospitalFSM.handle_turn(ctx, action, **args)`. The FSM checks that the
    action is allowed in the current state, validates the arguments, calls
    the gateway, and decides the next state.
  - `CallContext` is immutable; each turn returns a new one via `evolve`, so
    every turn can be logged and replayed.
  - `TurnResult.say` is the instruction for what the agent should say next.
    `describe(ctx)` renders the CURRENT STEP block (state guidance plus the
    data the caller needs to hear: slots, appointments, read-backs).
  - No LiveKit, STT or TTS here: this is pure business logic, unit-tested
    with a fake gateway.
  - Logs carry state names, actions and masked identifiers only.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Optional

from config import (
    LANGUAGE_ALIASES,
    LIMITS,
    STATE_GUIDANCE,
    TERMINAL_STATES,
    CallIntent,
    CallState,
    EscalationReason,
    Language,
    OtpPurpose,
    PaymentMode,
)
from escalation import EscalationEngine, EscalationSignal
from his_client import HISUnavailableError, SlotUnavailableError, parse_local, riyadh_now
from identifiers import mask_id, normalize_digits, to_ascii_digits, normalize_saudi_mobile, parse_dob, validate_saudi_id

logger = logging.getLogger("state_machine")


# --------------------------------------------------------------------------- #
# Actions (one per LLM tool, plus the global ones)
# --------------------------------------------------------------------------- #

SELECT_LANGUAGE_AND_INTENT = "select_language_and_intent"
SUBMIT_IDENTIFIER = "submit_identifier"
VERIFY_DOB = "verify_dob"
SUBMIT_PDPL_CONSENT = "submit_pdpl_consent"
SUBMIT_NEW_PATIENT_DETAILS = "submit_new_patient_details"
VERIFY_OTP_CODE = "verify_otp_code"
SELECT_CLINICAL_NEED = "select_clinical_need"
REQUEST_OTHER_SLOTS = "request_other_slots"
SELECT_SLOT = "select_slot"
CONFIRM_ACTION = "confirm_action"
SELECT_UPCOMING_APPOINTMENT = "select_upcoming_appointment"
SUBMIT_RESCHEDULE_PREFERENCE = "submit_reschedule_preference"
PROVIDE_CANCELLATION_REASON = "provide_cancellation_reason"
TRIGGER_EMERGENCY_ESCALATION = "trigger_emergency_escalation"
REQUEST_HUMAN_RECEPTION = "request_human_reception"
REPORT_UNCLEAR_INPUT = "report_unclear_input"

GLOBAL_ACTIONS: frozenset[str] = frozenset({
    TRIGGER_EMERGENCY_ESCALATION, REQUEST_HUMAN_RECEPTION, REPORT_UNCLEAR_INPUT,
})

STATE_ACTIONS: dict[CallState, frozenset[str]] = {
    CallState.GREETING: frozenset({SELECT_LANGUAGE_AND_INTENT}),
    CallState.COLLECT_IDENTIFIER: frozenset({SUBMIT_IDENTIFIER}),
    CallState.VERIFY_IDENTITY: frozenset({VERIFY_DOB}),
    CallState.NEW_PATIENT_CONSENT: frozenset({SUBMIT_PDPL_CONSENT}),
    CallState.NEW_PATIENT_DETAILS: frozenset({SUBMIT_NEW_PATIENT_DETAILS}),
    CallState.SMS_OTP_CHALLENGE: frozenset({VERIFY_OTP_CODE}),
    CallState.NARROW_CLINICAL_NEED: frozenset({SELECT_CLINICAL_NEED}),
    CallState.FETCH_SLOTS: frozenset({SELECT_SLOT, REQUEST_OTHER_SLOTS}),
    CallState.CONFIRM_BOOKING: frozenset({CONFIRM_ACTION}),
    CallState.FETCH_UPCOMING_APPOINTMENTS: frozenset({SELECT_UPCOMING_APPOINTMENT}),
    CallState.GATHER_RESCHEDULE_PREFERENCE: frozenset({SUBMIT_RESCHEDULE_PREFERENCE}),
    CallState.CONFIRM_RESCHEDULE: frozenset({CONFIRM_ACTION}),
    CallState.CAPTURE_CANCELLATION_REASON: frozenset({PROVIDE_CANCELLATION_REASON}),
    CallState.CONFIRM_CANCEL: frozenset({CONFIRM_ACTION}),
    CallState.CLOSING: frozenset({SELECT_LANGUAGE_AND_INTENT, CONFIRM_ACTION}),
}


def allowed_actions(state: CallState) -> frozenset[str]:
    if state in TERMINAL_STATES:
        return frozenset()
    return STATE_ACTIONS.get(state, frozenset()) | GLOBAL_ACTIONS


# --------------------------------------------------------------------------- #
# Call context (immutable snapshot of session state)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CallContext:
    session_id: str
    state: CallState = CallState.GREETING
    language: Optional[Language] = None
    intent: CallIntent = CallIntent.UNKNOWN
    caller_number: Optional[str] = None  # ANI, normalized 05XXXXXXXX

    # Identity
    id_number: Optional[str] = None
    id_type: Optional[str] = None
    id_attempts: int = 0
    id_not_found: int = 0  # valid IDs that had no file (separate from id_attempts)
    patient_found: Optional[bool] = None
    patient_id: Optional[str] = None
    mrn: Optional[str] = None
    patient_name: Optional[str] = None
    mobile_on_file: Optional[str] = None
    dob_on_file: Optional[str] = None
    ani_matches_file: bool = False
    dob_attempts: int = 0
    is_verified: bool = False

    # OTP
    otp_purpose: Optional[OtpPurpose] = None
    otp_challenge_id: Optional[str] = None
    otp_attempts: int = 0

    # New patient
    pdpl_consent: bool = False
    new_patient: dict[str, str] = field(default_factory=dict)

    # Coverage
    payment_mode: PaymentMode = PaymentMode.CASH
    coverage_inforce: Optional[bool] = None
    eligibility_ref: Optional[str] = None
    self_pay_notice: bool = False

    # Clinical need / slots
    recent_visit: Optional[dict[str, str]] = None
    departments: tuple[dict[str, str], ...] = ()
    specialty_id: Optional[str] = None
    specialty_name: Optional[str] = None
    doctor_id: Optional[str] = None
    preferred_date: Optional[str] = None
    time_of_day: Optional[str] = None
    offered_slots: tuple[dict[str, Any], ...] = ()
    rejected_slot_ids: frozenset[str] = frozenset()
    selected_slot: Optional[dict[str, Any]] = None
    hold_id: Optional[str] = None

    # Existing appointments
    upcoming: tuple[dict[str, Any], ...] = ()
    target_appointment: Optional[dict[str, Any]] = None
    cancellation_reason: Optional[str] = None

    # Outcomes
    confirmed_appointment_id: Optional[str] = None
    booking_reference: Optional[str] = None
    last_outcome: Optional[str] = None

    # Guards
    nlu_failures: int = 0
    escalation_reason: Optional[str] = None

    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def evolve(self, **changes: Any) -> "CallContext":
        return replace(self, **changes)

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    @property
    def patient_profile(self) -> dict[str, Any]:
        return {
            "patient_id": self.patient_id,
            "mrn": self.mrn,
            "full_name": self.patient_name,
            "mobile": self.mobile_on_file,
            "id_number": self.id_number,
        }


def new_call_context(session_id: Optional[str] = None, caller_number: Optional[str] = None) -> CallContext:
    return CallContext(
        session_id=session_id or str(uuid.uuid4()),
        caller_number=normalize_saudi_mobile(caller_number) if caller_number else None,
    )


@dataclass(frozen=True)
class TurnResult:
    ctx: CallContext
    say: str
    accepted: bool = True


# --------------------------------------------------------------------------- #
# Parsing helpers for LLM-extracted values
# --------------------------------------------------------------------------- #

_INTENT_ALIASES: dict[str, CallIntent] = {
    "book": CallIntent.BOOK, "booking": CallIntent.BOOK, "new": CallIntent.BOOK,
    "book_new_appointment": CallIntent.BOOK, "new_appointment": CallIntent.BOOK,
    "reschedule": CallIntent.RESCHEDULE, "reschedule_appointment": CallIntent.RESCHEDULE,
    "change": CallIntent.RESCHEDULE,
    "cancel": CallIntent.CANCEL, "cancel_appointment": CallIntent.CANCEL,
}


def parse_language(value: Optional[str]) -> Optional[Language]:
    if not value:
        return None
    key = value.strip().lower()
    if key in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[key]
    try:
        return Language(value)
    except ValueError:
        return None


def parse_intent(value: Optional[str]) -> Optional[CallIntent]:
    if not value:
        return None
    return _INTENT_ALIASES.get(value.strip().lower())


def _parse_option(value: Any, options: tuple[dict[str, Any], ...], id_key: str) -> Optional[dict[str, Any]]:
    """Accept a 1-based option number or the item's id."""
    text = normalize_digits(str(value)) if value is not None else ""
    if text.isdigit() and 1 <= int(text) <= len(options):
        return options[int(text) - 1]
    return next((o for o in options if str(o.get(id_key)) == str(value)), None)


_AR_DAYS = ("الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد")
_AR_MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
              "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")


def _lang(ctx: "CallContext") -> str:
    return ctx.language.value if ctx.language else "en"


def speak_time(iso_local: str, language: Optional[str] = "en") -> str:
    """Date and time the way a receptionist would say it.
    '2026-12-09T14:30' -> 'Wednesday, 9 December at 2:30 PM'
                       -> 'الأربعاء 9 ديسمبر الساعة 2:30 مساءً' (Arabic).
    The year is only said when it is not the current year."""
    try:
        value = parse_local(iso_local)
    except ValueError:
        return iso_local
    hour12 = value.hour % 12 or 12
    clock = f"{hour12}" if value.minute == 0 else f"{hour12}:{value.minute:02d}"
    show_year = value.year != riyadh_now().year
    if (language or "en").startswith("ar"):
        period = "صباحاً" if value.hour < 12 else ("ظهراً" if value.hour == 12 else "مساءً")
        year = f" {value.year}" if show_year else ""
        return f"{_AR_DAYS[value.weekday()]} {value.day} {_AR_MONTHS[value.month - 1]}{year} الساعة {clock} {period}"
    year = f" {value.year}" if show_year else ""
    return f"{value.strftime('%A')}, {value.day} {value.strftime('%B')}{year} at {clock} {'AM' if value.hour < 12 else 'PM'}"


# --------------------------------------------------------------------------- #
# FSM
# --------------------------------------------------------------------------- #

Handler = Callable[..., Awaitable[TurnResult]]


class HospitalFSM:
    def __init__(
        self,
        gateway: Any,
        escalation_engine: EscalationEngine,
        *,
        now_fn: Callable[[], datetime] = riyadh_now,
    ):
        self._gw = gateway
        self._escalation = escalation_engine
        self._now = now_fn
        self._handlers: dict[str, Handler] = {
            SELECT_LANGUAGE_AND_INTENT: self._select_language_and_intent,
            SUBMIT_IDENTIFIER: self._submit_identifier,
            VERIFY_DOB: self._verify_dob,
            SUBMIT_PDPL_CONSENT: self._submit_pdpl_consent,
            SUBMIT_NEW_PATIENT_DETAILS: self._submit_new_patient_details,
            VERIFY_OTP_CODE: self._verify_otp_code,
            SELECT_CLINICAL_NEED: self._select_clinical_need,
            REQUEST_OTHER_SLOTS: self._request_other_slots,
            SELECT_SLOT: self._select_slot,
            CONFIRM_ACTION: self._confirm_action,
            SELECT_UPCOMING_APPOINTMENT: self._select_upcoming_appointment,
            SUBMIT_RESCHEDULE_PREFERENCE: self._submit_reschedule_preference,
            PROVIDE_CANCELLATION_REASON: self._provide_cancellation_reason,
            TRIGGER_EMERGENCY_ESCALATION: self._trigger_emergency,
            REQUEST_HUMAN_RECEPTION: self._request_human,
            REPORT_UNCLEAR_INPUT: self._report_unclear,
        }

    # ------------------------------------------------------------------- #
    # Entry points
    # ------------------------------------------------------------------- #

    async def handle_turn(self, ctx: CallContext, action: str, **args: Any) -> TurnResult:
        if action not in allowed_actions(ctx.state):
            logger.info(
                "Session %s: rejected action %s in state %s", ctx.session_id, action, ctx.state.value
            )
            if ctx.is_terminal:
                return TurnResult(ctx, "The call is being closed or transferred. Do not call tools.", accepted=False)
            return TurnResult(
                ctx,
                f"Action '{action}' is not available at this step. Follow the CURRENT STEP instead: "
                f"{self.describe(ctx)}",
                accepted=False,
            )

        handler = self._handlers[action]
        before = ctx.state
        try:
            result = await handler(ctx, **args)
        except HISUnavailableError as exc:
            logger.warning("Session %s: gateway unavailable during %s: %s", ctx.session_id, action, exc)
            result = await self._handoff(
                ctx,
                EscalationSignal.his_api_unavailable(str(exc)),
                "The hospital system is not responding.",
            )
        except Exception as exc:  # never let a bug drop the call silently
            logger.exception("Session %s: unhandled error in %s", ctx.session_id, action)
            result = await self._handoff(
                ctx, EscalationSignal.unhandled_exception(type(exc).__name__), "Something went wrong on our side."
            )

        if result.ctx.state != before:
            logger.info(
                "Session %s: %s -> %s via %s", ctx.session_id, before.value, result.ctx.state.value, action
            )
        return result

    async def check_transcript(self, ctx: CallContext, transcript: str) -> Optional[TurnResult]:
        """Global emergency guard, run on every final user transcript."""
        if ctx.state == CallState.EMERGENCY_ESCALATION or ctx.state == CallState.END_CALL:
            return None
        if self._escalation.contains_emergency_language(transcript, ctx.language):
            return await self._emergency(ctx)
        return None

    async def handle_dtmf(self, ctx: CallContext, digits: str) -> Optional[TurnResult]:
        """Keypad input. The agent buffers digits and calls this when a
        complete entry is available (1 digit at the greeting, 10 for an ID,
        LIMITS.otp_length for an OTP)."""
        if ctx.state == CallState.GREETING and ctx.language is None:
            from config import DTMF_LANGUAGE
            language = DTMF_LANGUAGE.get(digits[:1])
            if language is None:
                return None
            return await self.handle_turn(ctx, SELECT_LANGUAGE_AND_INTENT, language=language.value)
        if ctx.state == CallState.COLLECT_IDENTIFIER:
            return await self.handle_turn(ctx, SUBMIT_IDENTIFIER, id_number=digits)
        if ctx.state == CallState.SMS_OTP_CHALLENGE:
            return await self.handle_turn(ctx, VERIFY_OTP_CODE, code=digits)
        return None

    def expected_dtmf_length(self, ctx: CallContext) -> Optional[int]:
        if ctx.state == CallState.GREETING and ctx.language is None:
            return 1
        if ctx.state == CallState.COLLECT_IDENTIFIER:
            return 10
        if ctx.state == CallState.SMS_OTP_CHALLENGE:
            return LIMITS.otp_length
        return None

    async def cleanup_holds(self, ctx: CallContext) -> CallContext:
        """Release an uncommitted slot hold. Called on hang-up, room
        teardown, escalation and whenever the caller says no."""
        if ctx.hold_id:
            logger.info("Session %s: releasing hold %s", ctx.session_id, ctx.hold_id)
            try:
                await self._gw.release_hold(ctx.hold_id)
            except Exception:
                logger.warning("Session %s: hold release failed; it will lapse server-side", ctx.session_id)
        return ctx.evolve(hold_id=None, selected_slot=None)

    # ------------------------------------------------------------------- #
    # Prompt rendering
    # ------------------------------------------------------------------- #

    def describe(self, ctx: CallContext) -> str:
        """The CURRENT STEP block: what to do now, plus the facts to read."""
        guidance = STATE_GUIDANCE.get(ctx.state, "").replace("{otp_length}", str(LIMITS.otp_length))
        lines = [f"CURRENT STEP: {ctx.state.value}", guidance]
        if ctx.state == CallState.GREETING and ctx.language is None:
            lines[1] = (
                "The caller has not chosen a language yet. When they say Arabic or English, or "
                "speak in one of them, call select_language_and_intent (add the intent if they said it)."
            )
        elif ctx.state == CallState.NARROW_CLINICAL_NEED:
            if ctx.recent_visit:
                rv = ctx.recent_visit
                lines.append(
                    f"Recent visit: {rv.get('department_name')} with {rv.get('doctor_name')} on "
                    f"{rv.get('visit_date')}. Offer a follow-up (select_clinical_need with use_recent_visit=true)."
                )
            lines.append("Clinics (id: name): " + "; ".join(
                f"{d['department_id']}: {d['department_name']}" for d in ctx.departments
            ))
        elif ctx.state == CallState.FETCH_SLOTS:
            for i, slot in enumerate(ctx.offered_slots, 1):
                lines.append(f"Option {i}: {slot.get('doctor_name') or 'the doctor'}, {speak_time(slot['start_time'], _lang(ctx))}")
            lines.append(self._payment_line(ctx))
        elif ctx.state in (CallState.CONFIRM_BOOKING, CallState.CONFIRM_RESCHEDULE) and ctx.selected_slot:
            slot = ctx.selected_slot
            if ctx.state == CallState.CONFIRM_RESCHEDULE and ctx.target_appointment:
                lines.append(f"OLD: {speak_time(ctx.target_appointment['start_time'], _lang(ctx))}")
                lines.append(f"NEW: {slot.get('doctor_name')}, {speak_time(slot['start_time'], _lang(ctx))}")
            else:
                lines.append(
                    f"Doctor: {slot.get('doctor_name')}; Clinic: {ctx.specialty_name or ''}; "
                    f"When: {speak_time(slot['start_time'], _lang(ctx))}"
                )
            lines.append(self._payment_line(ctx))
        elif ctx.state == CallState.FETCH_UPCOMING_APPOINTMENTS:
            for i, appt in enumerate(ctx.upcoming, 1):
                who = appt.get("doctor_name") or appt.get("department_name") or "the clinic"
                lines.append(f"Appointment {i}: {who}, {speak_time(appt['start_time'], _lang(ctx))}")
        elif ctx.state == CallState.CONFIRM_CANCEL and ctx.target_appointment:
            appt = ctx.target_appointment
            lines.append(f"Appointment: {appt.get('doctor_name') or 'the clinic'}, {speak_time(appt['start_time'], _lang(ctx))}")
        allowed = sorted(allowed_actions(ctx.state))
        if allowed:
            lines.append("Tools you may call now: " + ", ".join(allowed))
        return "\n".join(line for line in lines if line)

    @staticmethod
    def _payment_line(ctx: CallContext) -> str:
        if ctx.payment_mode == PaymentMode.INSURANCE:
            return "Payment mode: Insurance."
        if ctx.self_pay_notice:
            return (
                "Payment mode: Self-pay (cash). Insurance does not cover this clinic for this visit; "
                "tell the caller clearly before they confirm."
            )
        return "Payment mode: Self-pay (cash)."

    def _result(self, ctx: CallContext, note: str = "") -> TurnResult:
        text = f"{note}\n{self.describe(ctx)}" if note else self.describe(ctx)
        return TurnResult(ctx, text.strip())

    # ------------------------------------------------------------------- #
    # Global guards
    # ------------------------------------------------------------------- #

    async def _handoff(self, ctx: CallContext, signal: EscalationSignal, note: str = "") -> TurnResult:
        ctx = await self.cleanup_holds(ctx)
        context = {
            "state": ctx.state.value,
            "intent": ctx.intent.value,
            "id": mask_id(ctx.id_number),
            "verified": ctx.is_verified,
            "target_appointment_id": (ctx.target_appointment or {}).get("appointment_id"),
        }
        await self._escalation.log_event(
            ctx.session_id,
            EscalationSignal.for_reason(signal.reason, f"{signal.detail} context={context}", signal.severity),
        )
        ctx = ctx.evolve(state=CallState.HUMAN_RECEPTION_HANDOFF, escalation_reason=signal.reason.value)
        return self._result(ctx, note)

    async def _emergency(self, ctx: CallContext) -> TurnResult:
        ctx = await self.cleanup_holds(ctx)
        await self._escalation.log_event(ctx.session_id, EscalationSignal.emergency_detected())
        ctx = ctx.evolve(
            state=CallState.EMERGENCY_ESCALATION,
            escalation_reason=EscalationReason.EMERGENCY_DETECTED.value,
        )
        return self._result(ctx)

    async def _trigger_emergency(self, ctx: CallContext, **_: Any) -> TurnResult:
        return await self._emergency(ctx)

    async def _request_human(self, ctx: CallContext, **_: Any) -> TurnResult:
        return await self._handoff(ctx, EscalationSignal.explicit_human_request())

    async def _nlu_failure(self, ctx: CallContext, note: str) -> TurnResult:
        failures = ctx.nlu_failures + 1
        ctx = ctx.evolve(nlu_failures=failures)
        if failures >= LIMITS.max_nlu_failures:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.NLU_RETRIES_EXHAUSTED, f"{failures} unclear answers"),
                "I am having trouble understanding.",
            )
        return self._result(ctx, note)

    async def _report_unclear(self, ctx: CallContext, **_: Any) -> TurnResult:
        return await self._nlu_failure(ctx, "The answer was unclear. Politely ask again, more simply.")

    # ------------------------------------------------------------------- #
    # GREETING / CLOSING
    # ------------------------------------------------------------------- #

    async def _select_language_and_intent(
        self, ctx: CallContext, language: Optional[str] = None, intent: Optional[str] = None, **_: Any
    ) -> TurnResult:
        if ctx.language is None:
            parsed_language = parse_language(language)
            if parsed_language is None:
                return await self._nlu_failure(ctx, "Language not recognised. Ask: Arabic or English?")
            # The language is locked from here on.
            ctx = ctx.evolve(language=parsed_language, nlu_failures=0)

        parsed_intent = parse_intent(intent)
        if parsed_intent is None:
            if intent:
                return await self._nlu_failure(ctx, "Intent not recognised. Ask: book, reschedule or cancel?")
            return self._result(ctx, "Language set.")

        ctx = ctx.evolve(intent=parsed_intent, nlu_failures=0)
        if ctx.state == CallState.CLOSING:
            ctx = self._reset_transaction(ctx)
        return await self._route_for_intent(ctx)

    async def _route_for_intent(self, ctx: CallContext) -> TurnResult:
        if ctx.is_verified:
            return await self._route_verified(ctx)
        if ctx.patient_found is False and ctx.id_number:
            if ctx.intent == CallIntent.BOOK:
                return self._result(ctx.evolve(state=CallState.NEW_PATIENT_CONSENT))
            return self._result(
                ctx.evolve(state=CallState.CLOSING),
                "There is no medical file or booking under this ID. Offer to book a new appointment instead.",
            )
        return self._result(ctx.evolve(state=CallState.COLLECT_IDENTIFIER))

    @staticmethod
    def _reset_transaction(ctx: CallContext) -> CallContext:
        return ctx.evolve(
            specialty_id=None, specialty_name=None, doctor_id=None, preferred_date=None,
            time_of_day=None, offered_slots=(), rejected_slot_ids=frozenset(), selected_slot=None,
            hold_id=None, upcoming=(), target_appointment=None, cancellation_reason=None,
            confirmed_appointment_id=None, booking_reference=None, self_pay_notice=False,
            payment_mode=PaymentMode.INSURANCE if ctx.coverage_inforce else PaymentMode.CASH,
        )

    # ------------------------------------------------------------------- #
    # COLLECT_IDENTIFIER
    # ------------------------------------------------------------------- #

    async def _submit_identifier(self, ctx: CallContext, id_number: str = "", **_: Any) -> TurnResult:
        check = validate_saudi_id(id_number)
        if not check.ok:
            attempts = ctx.id_attempts + 1
            ctx = ctx.evolve(id_attempts=attempts)
            logger.info("Session %s: ID rejected locally (%s), attempt %d", ctx.session_id, check.error, attempts)
            if attempts >= LIMITS.max_id_attempts:
                return await self._handoff(
                    ctx,
                    EscalationSignal.for_reason(EscalationReason.ID_VALIDATION_FAILED, f"{attempts} invalid IDs"),
                    "The ID could not be validated.",
                )
            reason = {
                "length": "It must be exactly 10 digits.",
                "prefix": "It must start with 1 (National ID), 2 (Iqama), or 3/4 (Border number).",
                "checksum": "One of the digits seems wrong.",
            }.get(check.error or "", "")
            return self._result(ctx, f"That ID is not valid. {reason} Ask them to repeat it slowly or type it.")

        ctx = ctx.evolve(id_number=check.id_number, id_type=check.id_type.value if check.id_type else None, nlu_failures=0)
        lookup = await self._gw.lookup_patient_and_eligibility(check.id_number)
        coverage = lookup.get("coverage") or {}
        inforce = coverage.get("inforce")
        ctx = ctx.evolve(
            coverage_inforce=inforce,
            payment_mode=PaymentMode.INSURANCE if inforce else PaymentMode.CASH,
        )

        if not lookup.get("found"):
            misses = ctx.id_not_found + 1
            ctx = ctx.evolve(id_not_found=misses)
            logger.info(
                "Session %s: no MRN for id=%s, miss %d", ctx.session_id, mask_id(check.id_number), misses
            )
            if misses < LIMITS.max_id_not_found:
                # First miss: the ID may have been misheard. Re-check it from the keypad.
                return self._result(
                    ctx,
                    "We could not find that ID. Do not say they are a new patient yet. Ask them to type "
                    "the 10-digit ID on the phone keypad so we can check it once more.",
                )
            ctx = ctx.evolve(patient_found=False)
            no_match = "Tell the caller, in one short neutral sentence, that no matching record was found."
            if ctx.intent == CallIntent.BOOK:
                return self._result(
                    ctx.evolve(state=CallState.NEW_PATIENT_CONSENT),
                    f"{no_match} Then continue as a new patient.",
                )
            return self._result(
                ctx.evolve(state=CallState.CLOSING),
                f"{no_match} There is no upcoming booking under this ID. Offer to register them and "
                "book a new appointment.",
            )

        patient = lookup.get("patient") or {}
        mobile_on_file = normalize_saudi_mobile(patient.get("mobile") or "") if patient.get("mobile") else None
        ctx = ctx.evolve(
            patient_found=True,
            patient_id=patient.get("patient_id") or None,
            mrn=patient.get("mrn") or None,
            patient_name=patient.get("full_name") or None,
            mobile_on_file=mobile_on_file,
            dob_on_file=patient.get("date_of_birth"),
            recent_visit=lookup.get("recent_visit"),
            # Caller-ID match is recorded for audit only: DOB is still mandatory.
            ani_matches_file=bool(ctx.caller_number and mobile_on_file and ctx.caller_number == mobile_on_file),
        )
        if not ctx.dob_on_file:
            # Cannot do the DOB check against an empty record: fall back to the OTP challenge.
            logger.info("Session %s: no DOB on file; using SMS OTP challenge", ctx.session_id)
            return await self._start_otp(ctx, ctx.mobile_on_file, OtpPurpose.VERIFY_EXISTING)
        return self._result(ctx.evolve(state=CallState.VERIFY_IDENTITY))

    # ------------------------------------------------------------------- #
    # VERIFY_IDENTITY
    # ------------------------------------------------------------------- #

    async def _verify_dob(self, ctx: CallContext, date_of_birth: str = "", **_: Any) -> TurnResult:
        dob = parse_dob(date_of_birth)
        if dob is None:
            return await self._nlu_failure(ctx, "Could not understand that date. Ask for day, month and year.")
        if dob.isoformat() == (ctx.dob_on_file or "")[:10]:
            logger.info("Session %s: identity verified by DOB (ani_match=%s)", ctx.session_id, ctx.ani_matches_file)
            return await self._route_verified(ctx.evolve(is_verified=True, nlu_failures=0))

        attempts = ctx.dob_attempts + 1
        ctx = ctx.evolve(dob_attempts=attempts, nlu_failures=0)
        logger.info("Session %s: DOB mismatch, attempt %d", ctx.session_id, attempts)
        if attempts >= LIMITS.max_dob_attempts:
            return await self._start_otp(ctx, ctx.mobile_on_file, OtpPurpose.VERIFY_EXISTING)
        return self._result(ctx, "That date of birth does not match our records. Ask them to try once more.")

    async def _start_otp(self, ctx: CallContext, mobile: Optional[str], purpose: OtpPurpose) -> TurnResult:
        if not mobile:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.VERIFICATION_FAILED, "no mobile on file for OTP"),
                "Identity could not be verified by phone.",
            )
        challenge_id = await self._gw.send_otp(mobile)
        ctx = ctx.evolve(
            state=CallState.SMS_OTP_CHALLENGE,
            otp_purpose=purpose,
            otp_challenge_id=challenge_id,
            otp_attempts=0,
        )
        note = (
            "We could not confirm the date of birth, so a verification code was sent by SMS to the "
            "mobile number registered on the file."
            if purpose == OtpPurpose.VERIFY_EXISTING
            else "A verification code was sent by SMS to the mobile number they gave."
        )
        return self._result(ctx, note)

    # ------------------------------------------------------------------- #
    # New patient: consent, details, OTP
    # ------------------------------------------------------------------- #

    async def _submit_pdpl_consent(self, ctx: CallContext, consented: bool = False, **_: Any) -> TurnResult:
        if not consented:
            return await self._handoff(
                ctx.evolve(pdpl_consent=False),
                EscalationSignal.for_reason(EscalationReason.CONSENT_DECLINED, "caller declined PDPL consent"),
                "No file can be created without consent.",
            )
        logger.info("Session %s: PDPL consent given", ctx.session_id)
        return self._result(ctx.evolve(pdpl_consent=True, state=CallState.NEW_PATIENT_DETAILS, nlu_failures=0))

    async def _submit_new_patient_details(
        self,
        ctx: CallContext,
        full_name: Optional[str] = None,
        date_of_birth: Optional[str] = None,
        mobile: Optional[str] = None,
        **_: Any,
    ) -> TurnResult:
        details = dict(ctx.new_patient)
        problems = []
        if full_name and full_name.strip():
            details["full_name"] = " ".join(full_name.split())
        if date_of_birth:
            dob = parse_dob(date_of_birth)
            if dob:
                details["date_of_birth"] = dob.isoformat()
            else:
                problems.append("the date of birth was not a valid date")
        if mobile:
            normalized = normalize_saudi_mobile(mobile)
            if normalized:
                details["mobile"] = normalized
            else:
                problems.append("the mobile must be a Saudi number like 05XXXXXXXX")
        ctx = ctx.evolve(new_patient=details)
        if problems:
            return await self._nlu_failure(ctx, "Please re-check: " + "; ".join(problems) + ".")

        missing = [k for k in ("full_name", "date_of_birth", "mobile") if k not in details]
        if missing:
            return self._result(ctx.evolve(nlu_failures=0), "Still needed: " + ", ".join(missing) + ".")
        return await self._start_otp(ctx.evolve(nlu_failures=0), details["mobile"], OtpPurpose.REGISTER_NEW)

    async def _verify_otp_code(self, ctx: CallContext, code: str = "", **_: Any) -> TurnResult:
        digits = normalize_digits(code)
        if len(digits) != LIMITS.otp_length:
            return await self._nlu_failure(ctx, f"The code has {LIMITS.otp_length} digits. Ask them to repeat it.")
        if not ctx.otp_challenge_id:
            return await self._handoff(
                ctx, EscalationSignal.for_reason(EscalationReason.OTP_FAILED, "no active OTP challenge")
            )

        if not await self._gw.verify_otp(ctx.otp_challenge_id, digits):
            attempts = ctx.otp_attempts + 1
            ctx = ctx.evolve(otp_attempts=attempts, nlu_failures=0)
            logger.info("Session %s: OTP mismatch, attempt %d", ctx.session_id, attempts)
            if attempts >= LIMITS.max_otp_attempts:
                return await self._handoff(
                    ctx,
                    EscalationSignal.for_reason(EscalationReason.OTP_FAILED, f"{attempts} wrong codes", "high"),
                    "The code could not be verified.",
                )
            return self._result(ctx, "That code is not correct. Ask them to check the SMS and try again.")

        ctx = ctx.evolve(otp_challenge_id=None, nlu_failures=0)
        if ctx.otp_purpose == OtpPurpose.REGISTER_NEW:
            created = await self._gw.create_patient({
                "full_name": ctx.new_patient["full_name"],
                "date_of_birth": ctx.new_patient["date_of_birth"],
                "mobile": ctx.new_patient["mobile"],
                "national_id": ctx.id_number,
                "id_type": ctx.id_type,
                "pdpl_consent": ctx.pdpl_consent,
            })
            ctx = ctx.evolve(
                patient_found=True,
                patient_id=created.get("patient_id") or None,
                mrn=created.get("mrn") or None,
                patient_name=ctx.new_patient["full_name"],
                mobile_on_file=ctx.new_patient["mobile"],
                dob_on_file=ctx.new_patient["date_of_birth"],
            )
            logger.info("Session %s: new patient file created", ctx.session_id)
        logger.info("Session %s: identity verified by OTP", ctx.session_id)
        return await self._route_verified(ctx.evolve(is_verified=True))

    # ------------------------------------------------------------------- #
    # Verified routing
    # ------------------------------------------------------------------- #

    async def _route_verified(self, ctx: CallContext) -> TurnResult:
        verified = self._verified_note(ctx)
        if ctx.intent == CallIntent.BOOK:
            if not ctx.departments:
                ctx = ctx.evolve(departments=tuple(await self._gw.list_departments()))
            return self._result(ctx.evolve(state=CallState.NARROW_CLINICAL_NEED), verified)
        if ctx.intent in (CallIntent.RESCHEDULE, CallIntent.CANCEL):
            return await self._enter_upcoming(ctx, verified)
        return self._result(ctx.evolve(state=CallState.CLOSING), f"{verified} Ask what they need.")

    @staticmethod
    def _verified_note(ctx: CallContext) -> str:
        """Tell the model to greet the verified caller by first name, once."""
        first_name = (ctx.patient_name or "").split()[0] if (ctx.patient_name or "").strip() else ""
        if not first_name:
            return "Identity verified. Thank the caller briefly."
        return (f"Identity verified. Thank the caller by first name ({first_name.title()}) once, "
                "warmly (e.g. 'Thank you, Ahmed.'), then continue.")

    # ------------------------------------------------------------------- #
    # Booking: clinical need, NPHIES stage 2, slots, hold, commit
    # ------------------------------------------------------------------- #

    async def _select_clinical_need(
        self,
        ctx: CallContext,
        specialty_id: Optional[str] = None,
        use_recent_visit: bool = False,
        symptoms: Optional[str] = None,
        **_: Any,
    ) -> TurnResult:
        if symptoms and self._escalation.contains_emergency_language(symptoms, ctx.language):
            return await self._emergency(ctx)

        doctor_id = None
        if use_recent_visit and ctx.recent_visit and ctx.recent_visit.get("department_id"):
            dept_id = ctx.recent_visit["department_id"]
            dept_name = ctx.recent_visit.get("department_name") or dept_id
            doctor_id = ctx.recent_visit.get("doctor_id") or None
        else:
            dept = next(
                (d for d in ctx.departments
                 if specialty_id and (d["department_id"] == str(specialty_id)
                                      or d["department_name"].lower() == str(specialty_id).lower())),
                None,
            )
            if dept is None:
                return await self._nlu_failure(ctx, "That clinic is not in the list. Confirm one clinic from the list.")
            dept_id, dept_name = dept["department_id"], dept["department_name"]

        ctx = ctx.evolve(specialty_id=dept_id, specialty_name=dept_name, doctor_id=doctor_id, nlu_failures=0)
        ctx = await self._stage2_eligibility(ctx, self._now().date().isoformat())
        return await self._fetch_slots(ctx)

    async def _stage2_eligibility(self, ctx: CallContext, service_date: str) -> CallContext:
        """Stage-2 NPHIES: anything other than 'eligible' means self-pay."""
        if ctx.payment_mode != PaymentMode.INSURANCE or not ctx.id_number or not ctx.specialty_id:
            return ctx
        result = await self._gw.nphies_site_eligibility(ctx.id_number, ctx.specialty_id, service_date)
        status = str(result.get("siteEligibility") or "unknown").lower()
        logger.info("Session %s: NPHIES site eligibility=%s", ctx.session_id, status)
        if status == "eligible":
            return ctx.evolve(eligibility_ref=result.get("eligibility_ref"))
        return ctx.evolve(payment_mode=PaymentMode.CASH, self_pay_notice=True, eligibility_ref=None)

    async def _fetch_slots(self, ctx: CallContext, note: str = "") -> TurnResult:
        slots = await self._gw.get_available_slots(
            ctx.specialty_id or "",
            ctx.payment_mode.value,
            ctx.doctor_id,
            ctx.preferred_date,
            time_of_day=ctx.time_of_day,
            limit=LIMITS.max_slot_offers,
            exclude_slot_ids=ctx.rejected_slot_ids,
        )
        if not slots:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.NO_SLOTS, "no open slots in search window"),
                "There are no open slots in the next two weeks.",
            )
        ctx = ctx.evolve(state=CallState.FETCH_SLOTS, offered_slots=tuple(slots), selected_slot=None, hold_id=None)
        return self._result(ctx, note)

    async def _request_other_slots(
        self, ctx: CallContext, preferred_date: Optional[str] = None, time_of_day: Optional[str] = None, **_: Any
    ) -> TurnResult:
        previous = ctx
        ctx = ctx.evolve(
            preferred_date=self._clean_date(preferred_date) or ctx.preferred_date,
            time_of_day=self._clean_time_of_day(time_of_day),
            rejected_slot_ids=ctx.rejected_slot_ids | {s["slot_id"] for s in ctx.offered_slots},
            nlu_failures=0,
        )
        slots = await self._gw.get_available_slots(
            ctx.specialty_id or "", ctx.payment_mode.value, ctx.doctor_id, ctx.preferred_date,
            time_of_day=ctx.time_of_day, limit=LIMITS.max_slot_offers, exclude_slot_ids=ctx.rejected_slot_ids,
        )
        if not slots:
            return self._result(previous, "No other slots match that preference. Offer the same options again.")
        return self._result(ctx.evolve(offered_slots=tuple(slots)), "New options found.")

    async def _select_slot(self, ctx: CallContext, option: Any = None, **_: Any) -> TurnResult:
        slot = _parse_option(option, ctx.offered_slots, "slot_id")
        if slot is None:
            return await self._nlu_failure(ctx, "Ask which of the offered options they want (first or second).")

        rescheduling = ctx.intent == CallIntent.RESCHEDULE and ctx.target_appointment is not None
        try:
            hold = await self._gw.hold_slot(
                slot,
                ctx.patient_profile,
                ttl_seconds=LIMITS.slot_hold_duration_seconds,
                session_id=ctx.session_id,
                language=(ctx.language or Language.ENGLISH).value,
                rescheduled_from=ctx.target_appointment["appointment_id"] if rescheduling else None,
                visit_type="follow_up" if ctx.doctor_id and ctx.recent_visit else "new",
            )
        except SlotUnavailableError as exc:
            logger.info("Session %s: slot conflict on hold (%s)", ctx.session_id, exc.code)
            ctx = ctx.evolve(rejected_slot_ids=ctx.rejected_slot_ids | {slot["slot_id"]})
            return await self._fetch_slots(
                ctx, "Sorry, that slot was just taken. Apologise and offer the next available options."
            )

        ctx = ctx.evolve(selected_slot=slot, hold_id=hold["hold_id"], nlu_failures=0)
        if rescheduling:
            # Re-check NPHIES coverage against the NEW date.
            ctx = ctx.evolve(payment_mode=PaymentMode.INSURANCE if ctx.coverage_inforce else PaymentMode.CASH,
                             self_pay_notice=False)
            ctx = await self._stage2_eligibility(ctx, slot["start_time"][:10])
            return self._result(ctx.evolve(state=CallState.CONFIRM_RESCHEDULE))
        return self._result(ctx.evolve(state=CallState.CONFIRM_BOOKING))

    async def _confirm_action(self, ctx: CallContext, confirmed: bool = False, **_: Any) -> TurnResult:
        if ctx.state == CallState.CONFIRM_BOOKING:
            return await self._confirm_booking(ctx, confirmed)
        if ctx.state == CallState.CONFIRM_RESCHEDULE:
            return await self._confirm_reschedule(ctx, confirmed)
        if ctx.state == CallState.CONFIRM_CANCEL:
            return await self._confirm_cancel(ctx, confirmed)
        # CLOSING: "anything else?"
        if confirmed:
            return self._result(ctx, "Ask what else they need: book, reschedule or cancel.")
        ctx = await self.cleanup_holds(ctx)
        return self._result(ctx.evolve(state=CallState.END_CALL))

    async def _decline_hold(self, ctx: CallContext, note: str) -> TurnResult:
        rejected = ctx.rejected_slot_ids | ({ctx.selected_slot["slot_id"]} if ctx.selected_slot else set())
        ctx = await self.cleanup_holds(ctx)
        return await self._fetch_slots(ctx.evolve(rejected_slot_ids=rejected), note)

    async def _confirm_booking(self, ctx: CallContext, confirmed: bool) -> TurnResult:
        if not confirmed:
            return await self._decline_hold(ctx, "No problem. Offer these other options.")
        try:
            booking = await self._gw.commit_booking(
                {"hold_id": ctx.hold_id, "idempotency_key": f"book-{ctx.session_id}-{ctx.hold_id}"}
            )
        except SlotUnavailableError:
            return await self._decline_hold(ctx, "The hold expired before confirmation. Apologise and offer new options.")

        slot = ctx.selected_slot or {}
        ctx = ctx.evolve(
            state=CallState.BOOKING_COMMITTED,
            confirmed_appointment_id=booking["appointment_id"],
            booking_reference=booking.get("reference"),
            hold_id=None,
        )
        logger.info("Session %s: booking committed (%s)", ctx.session_id, booking["appointment_id"])
        await self._gw.send_sms_notification(ctx.mobile_on_file or "", "booking_confirmed", {
            "doctor": slot.get("doctor_name"), "when": speak_time(slot.get("start_time", ""), _lang(ctx)),
            "reference": booking.get("reference"), "language": (ctx.language or Language.ENGLISH).value,
        })
        ctx = ctx.evolve(state=CallState.CLOSING, last_outcome="booked")
        return self._result(ctx, "The appointment is booked and an SMS confirmation was sent. Tell the caller.")

    # ------------------------------------------------------------------- #
    # Reschedule / cancel
    # ------------------------------------------------------------------- #

    async def _enter_upcoming(self, ctx: CallContext, note: str = "") -> TurnResult:
        appointments = tuple(await self._gw.get_upcoming_appointments(ctx.patient_id or ctx.mrn or ""))
        ctx = ctx.evolve(upcoming=appointments, state=CallState.FETCH_UPCOMING_APPOINTMENTS)
        if not appointments:
            return self._result(
                ctx.evolve(state=CallState.CLOSING),
                f"{note} There are no upcoming appointments on this file. Tell the caller and offer to book one.",
            )
        if len(appointments) == 1:
            return await self._apply_target(ctx, appointments[0], note)
        return self._result(ctx, note)

    async def _select_upcoming_appointment(self, ctx: CallContext, option: Any = None, **_: Any) -> TurnResult:
        appt = _parse_option(option, ctx.upcoming, "appointment_id")
        if appt is None:
            return await self._nlu_failure(ctx, "Ask which of the listed appointments they mean.")
        return await self._apply_target(ctx.evolve(nlu_failures=0), appt)

    def within_cutoff(self, start_iso: str) -> bool:
        return parse_local(start_iso) - self._now() <= timedelta(hours=LIMITS.modification_cutoff_hours)

    async def _apply_target(self, ctx: CallContext, appt: dict[str, Any], note: str = "") -> TurnResult:
        ctx = ctx.evolve(target_appointment=appt)
        if self.within_cutoff(appt["start_time"]):
            logger.info("Session %s: appointment within 24h cutoff; handing off", ctx.session_id)
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.CUTOFF_WINDOW, "change requested within 24h"),
                "Per hospital policy, appointments cannot be changed or cancelled by phone within 24 hours "
                "of the visit. Explain this policy before the transfer.",
            )
        if ctx.intent == CallIntent.RESCHEDULE:
            return self._result(ctx.evolve(state=CallState.GATHER_RESCHEDULE_PREFERENCE),
                                f"{note} Appointment found: {speak_time(appt['start_time'], _lang(ctx))}.".strip())
        return self._result(ctx.evolve(state=CallState.CAPTURE_CANCELLATION_REASON),
                            f"{note} Appointment found: {speak_time(appt['start_time'], _lang(ctx))}.".strip())

    @staticmethod
    def _clean_date(value: Optional[str]) -> Optional[str]:
        if not value:
            return None
        try:
            return datetime.fromisoformat(to_ascii_digits(value.strip())[:10]).date().isoformat()
        except ValueError:
            return None

    @staticmethod
    def _clean_time_of_day(value: Optional[str]) -> Optional[str]:
        value = (value or "").strip().lower()
        return value if value in ("morning", "afternoon", "evening") else None

    async def _submit_reschedule_preference(
        self, ctx: CallContext, preferred_date: Optional[str] = None, time_of_day: Optional[str] = None, **_: Any
    ) -> TurnResult:
        target = ctx.target_appointment or {}
        ctx = ctx.evolve(
            preferred_date=self._clean_date(preferred_date),
            time_of_day=self._clean_time_of_day(time_of_day),
            # Same doctor and clinic as the appointment being moved.
            doctor_id=target.get("doctor_id") or None,
            specialty_id=target.get("department_id") or ctx.specialty_id,
            specialty_name=target.get("department_name") or ctx.specialty_name,
            nlu_failures=0,
        )
        return await self._fetch_slots(ctx)

    async def _confirm_reschedule(self, ctx: CallContext, confirmed: bool) -> TurnResult:
        if not confirmed:
            return await self._decline_hold(ctx, "No problem, the current appointment is unchanged. Offer other options.")
        old_id = (ctx.target_appointment or {}).get("appointment_id")
        try:
            result = await self._gw.reschedule_appointment(old_id, ctx.hold_id, ctx.patient_id or ctx.mrn or "")
        except SlotUnavailableError:
            return await self._decline_hold(ctx, "The hold expired before confirmation. The old appointment is unchanged. Offer new options.")

        slot = ctx.selected_slot or {}
        ctx = ctx.evolve(
            state=CallState.RESCHEDULE_COMMITTED,
            confirmed_appointment_id=result["appointment_id"],
            booking_reference=result.get("reference"),
            hold_id=None,
        )
        logger.info("Session %s: reschedule committed (old %s -> new %s)", ctx.session_id, old_id, result["appointment_id"])
        await self._gw.send_sms_notification(ctx.mobile_on_file or "", "appointment_rescheduled", {
            "doctor": slot.get("doctor_name"), "when": speak_time(slot.get("start_time", ""), _lang(ctx)),
            "reference": result.get("reference"), "language": (ctx.language or Language.ENGLISH).value,
        })
        ctx = ctx.evolve(state=CallState.CLOSING, last_outcome="rescheduled")
        return self._result(ctx, "The appointment has been moved and an SMS was sent. Tell the caller.")

    async def _provide_cancellation_reason(
        self, ctx: CallContext, wants_reschedule_instead: bool = False, reason: Optional[str] = None, **_: Any
    ) -> TurnResult:
        if wants_reschedule_instead:
            return self._result(ctx.evolve(intent=CallIntent.RESCHEDULE, state=CallState.GATHER_RESCHEDULE_PREFERENCE,
                                           nlu_failures=0))
        clean_reason = (reason or "").strip()[:200] or "patient_requested"
        return self._result(ctx.evolve(cancellation_reason=clean_reason, state=CallState.CONFIRM_CANCEL, nlu_failures=0))

    async def _confirm_cancel(self, ctx: CallContext, confirmed: bool) -> TurnResult:
        if not confirmed:
            return self._result(ctx.evolve(state=CallState.CLOSING), "The appointment is kept as it is.")
        appt = ctx.target_appointment or {}
        result = await self._gw.cancel_appointment(
            appt.get("appointment_id"),
            ctx.cancellation_reason or "patient_requested",
            idempotency_key=f"cancel-{ctx.session_id}-{appt.get('appointment_id')}",
        )
        if not result.get("cancelled"):
            return await self._handoff(
                ctx,
                EscalationSignal.his_api_unavailable("cancel not applied"),
                "The cancellation could not be completed.",
            )
        ctx = ctx.evolve(state=CallState.CANCEL_COMMITTED)
        logger.info("Session %s: cancellation committed (%s)", ctx.session_id, appt.get("appointment_id"))
        await self._gw.send_sms_notification(ctx.mobile_on_file or "", "appointment_cancelled", {
            "when": speak_time(appt.get("start_time", ""), _lang(ctx)), "language": (ctx.language or Language.ENGLISH).value,
        })
        ctx = ctx.evolve(state=CallState.CLOSING, last_outcome="cancelled")
        return self._result(ctx, "The appointment is cancelled and an SMS was sent. Tell the caller.")
