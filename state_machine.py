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
  - `TurnResult.speech` is the exact line to speak (phrases.py). It is None when
    the step needs judgement; then the LLM words the reply from `say`.
  - `read_answer` reads plain answers (yes/no, ID, mobile, OTP) in code, so the
    LLM is only asked about answers that need understanding.
  - No LiveKit, STT or TTS here: this is pure business logic, unit-tested
    with a fake gateway.
  - Logs carry state names, actions and masked identifiers only.
"""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from typing import Any, Awaitable, Callable, Optional, Sequence

from answers import (
    clear_yes_no,
    for_self as says_for_self,
    has_unreadable_number,
    is_only_a_number,
    says_both_yes_and_no,
    visited_before as says_visited_before,
)
from config import (
    LANGUAGE_ALIASES,
    LIMITS,
    STATE_GUIDANCE,
    TERMINAL_STATES,
    WHATSAPP_ENABLED,
    CallIntent,
    CallState,
    EscalationReason,
    Language,
    OtpPurpose,
    PaymentMode,
)
from escalation import EscalationEngine, EscalationSignal
from his_client import (
    DuplicatePatientError,
    HISUnavailableError,
    SlotUnavailableError,
    parse_local,
    riyadh_now,
)
from identifiers import (
    WORD_END,
    WORD_START,
    extract_id_digits,
    extract_spoken_digits,
    mask_id,
    newest_number,
    normalize_digits,
    normalize_saudi_mobile,
    normalize_script,
    parse_dob,
    to_ascii_digits,
    validate_saudi_id,
)
from phrases import PHRASES, phrase

logger = logging.getLogger("state_machine")


# --------------------------------------------------------------------------- #
# Actions (one per LLM tool, plus the global ones)
# --------------------------------------------------------------------------- #

SELECT_LANGUAGE_AND_INTENT = "select_language_and_intent"
SUBMIT_IDENTIFIER = "submit_identifier"
CONFIRM_REJECTED_ID = "confirm_rejected_id"
DECLARE_NEW_PATIENT = "declare_new_patient"
SUBMIT_PATIENT_STATUS = "submit_patient_status"
VERIFY_DOB = "verify_dob"
SUBMIT_PDPL_CONSENT = "submit_pdpl_consent"
SUBMIT_NEW_PATIENT_DETAILS = "submit_new_patient_details"
VERIFY_OTP_CODE = "verify_otp_code"
SELECT_CLINICAL_NEED = "select_clinical_need"
SUBMIT_SAFETY_ANSWER = "submit_safety_answer"
REQUEST_OTHER_SLOTS = "request_other_slots"
SELECT_SLOT = "select_slot"
CONFIRM_ACTION = "confirm_action"
SELECT_UPCOMING_APPOINTMENT = "select_upcoming_appointment"
SUBMIT_RESCHEDULE_PREFERENCE = "submit_reschedule_preference"
PROVIDE_CANCELLATION_REASON = "provide_cancellation_reason"
SUBMIT_WHATSAPP_CONSENT = "submit_whatsapp_consent"
TRIGGER_EMERGENCY_ESCALATION = "trigger_emergency_escalation"
REQUEST_HUMAN_RECEPTION = "request_human_reception"
REPORT_UNCLEAR_INPUT = "report_unclear_input"

GLOBAL_ACTIONS: frozenset[str] = frozenset({
    TRIGGER_EMERGENCY_ESCALATION, REQUEST_HUMAN_RECEPTION, REPORT_UNCLEAR_INPUT,
})

STATE_ACTIONS: dict[CallState, frozenset[str]] = {
    CallState.GREETING: frozenset({SELECT_LANGUAGE_AND_INTENT}),
    CallState.CHECK_PATIENT_STATUS: frozenset({SUBMIT_PATIENT_STATUS, DECLARE_NEW_PATIENT}),
    CallState.COLLECT_IDENTIFIER: frozenset({SUBMIT_IDENTIFIER, DECLARE_NEW_PATIENT, CONFIRM_REJECTED_ID}),
    CallState.VERIFY_IDENTITY: frozenset({VERIFY_DOB}),
    CallState.NEW_PATIENT_CONSENT: frozenset({SUBMIT_PDPL_CONSENT}),
    CallState.NEW_PATIENT_DETAILS: frozenset({SUBMIT_NEW_PATIENT_DETAILS, CONFIRM_REJECTED_ID}),
    CallState.SMS_OTP_CHALLENGE: frozenset({VERIFY_OTP_CODE}),
    CallState.SAFETY_CHECK: frozenset({SUBMIT_SAFETY_ANSWER}),
    CallState.NARROW_CLINICAL_NEED: frozenset({SELECT_CLINICAL_NEED}),
    CallState.FETCH_SLOTS: frozenset({SELECT_SLOT, REQUEST_OTHER_SLOTS}),
    CallState.CONFIRM_BOOKING: frozenset({CONFIRM_ACTION}),
    CallState.FETCH_UPCOMING_APPOINTMENTS: frozenset({SELECT_UPCOMING_APPOINTMENT}),
    CallState.GATHER_RESCHEDULE_PREFERENCE: frozenset({SUBMIT_RESCHEDULE_PREFERENCE}),
    CallState.CONFIRM_RESCHEDULE: frozenset({CONFIRM_ACTION}),
    CallState.CAPTURE_CANCELLATION_REASON: frozenset({PROVIDE_CANCELLATION_REASON}),
    CallState.CONFIRM_CANCEL: frozenset({CONFIRM_ACTION}),
    CallState.WHATSAPP_CONSENT: frozenset({SUBMIT_WHATSAPP_CONSENT}),
    CallState.CLOSING: frozenset({SELECT_LANGUAGE_AND_INTENT, CONFIRM_ACTION}),
}


# States where the agent asks for the patient's own details.
_PATIENT_DETAIL_STATES: frozenset[CallState] = frozenset({
    CallState.COLLECT_IDENTIFIER, CallState.VERIFY_IDENTITY,
    CallState.NEW_PATIENT_CONSENT, CallState.NEW_PATIENT_DETAILS,
})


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
    id_rejected: bool = False  # the last ID given failed the local check
    id_keypad_asks: int = 0  # times we asked for the ID on the keypad after a rejection
    mobile_attempts: int = 0  # new-patient mobiles that were invalid or rejected at read-back
    mobile_keypad_offered: bool = False
    declared_new_patient: bool = False  # caller said this is their first visit
    booking_for_self: Optional[bool] = None  # None = not asked yet; False = for a family member etc.
    visited_before: Optional[bool] = None  # answer to "have you visited us before?"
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
    asked_doctor: Optional[str] = None  # doctor name the caller asked for
    asked_doctor_ids: tuple[str, ...] = ()  # doctors in the clinic matching that name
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

    # WhatsApp
    whatsapp_consent: Optional[bool] = None  # None = not asked yet; asked once per call
    pending_message: Optional[dict[str, Any]] = None  # booking message waiting for the answer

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
    speech: Optional[str] = None  # exact words to speak; None = the LLM words the reply


@dataclass(frozen=True)
class SpokenAnswer:
    """What the caller said, read in code: the action to run and its arguments."""
    action: str
    args: dict[str, Any]
    complete: bool = True  # False: a number with digits still missing; the caller may only be pausing


# Yes/no steps: the action, its argument, and words that also mean yes there.
_YES_NO_STEPS: dict[CallState, tuple[str, str, frozenset[str]]] = {
    CallState.NEW_PATIENT_CONSENT: (SUBMIT_PDPL_CONSENT, "consented", frozenset()),
    CallState.SAFETY_CHECK: (SUBMIT_SAFETY_ANSWER, "severe", frozenset()),
    CallState.CONFIRM_BOOKING: (CONFIRM_ACTION, "confirmed", frozenset({"book", "احجز", "احجزه", "ബുക്ക്", "புக்"})),
    CallState.CONFIRM_RESCHEDULE: (CONFIRM_ACTION, "confirmed", frozenset({"move", "change", "غيره", "മാറ്റൂ", "മാറ്റിക്കോളൂ", "மாற்றுங்கள்", "மாத்துங்க"})),
    CallState.CONFIRM_CANCEL: (CONFIRM_ACTION, "confirmed", frozenset({
        "cancel", "الغيه", "റദ്ദാക്കൂ", "റദ്ദാക്കിക്കോളൂ", "ക്യാൻസൽ", "ரத்து", "கேன்சல்"})),
    CallState.CAPTURE_CANCELLATION_REASON: (PROVIDE_CANCELLATION_REASON, "wants_reschedule_instead", frozenset()),
    CallState.WHATSAPP_CONSENT: (SUBMIT_WHATSAPP_CONSENT, "agreed", frozenset({
        "send", "ارسل", "ارسله", "അയക്കൂ", "അയച്ചോളൂ", "அனுப்புங்கள்", "அனுப்புங்க"})),
}
_MIN_NUMBER_PART = 3  # fewer digits than this may just be words ("one moment", "two of us")
_LATIN_RE = re.compile(r"[A-Za-z]")
# After these lines the question is a repeat, so its short form is enough.
_ASK_AGAIN = frozenset({"not_caught", "date_not_caught", "yes_or_no", "otp_length"})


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
    key = normalize_script(value).strip().lower()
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


def _group_digits(digits: str) -> str:
    """'2383823833' -> '2 3 8, 3 8 2, 3 8 3 3' (easy to read back on a call)."""
    if not digits:
        return ""
    chunks = [digits[i:i + 3] for i in range(0, len(digits), 3)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        last = chunks.pop()
        chunks[-1] += last
    return ", ".join(" ".join(chunk) for chunk in chunks)


# Read-back answers, checked in code so a "no" is never lost to the model.
# A no-cue wins over a yes-cue ("no, that's not right"); "I'll repeat it" is a no.
_NO_RE = re.compile(
    WORD_START + r"(no|nope|not|wrong|incorrect|mistake|repeat|لا|غلط|خطأ|خطا|مو|مش|أعيد|اعيد|"
    r"ഇല്ല|അല്ല|വേണ്ട|നോ|തെറ്റ്|തെറ്റാണ്|ശരിയല്ല|വീണ്ടും|ഒന്നുകൂടി|"
    r"இல்லை|இல்ல|வேண்டாம்|நோ|தவறு|தப்பு|சரியில்லை|மறுபடியும்|மீண்டும்|திரும்ப)" + WORD_END, re.IGNORECASE
)
_YES_RE = re.compile(
    WORD_START + r"(yes|yeah|yep|yup|correct|right|exactly|ok|okay|sure|"
    r"نعم|ايوه|أيوه|ايوا|اي|صح|صحيح|تمام|بالضبط|اكيد|أكيد|"
    r"അതെ|അതേ|ശരി|ശരിയാണ്|ഓക്കെ|ഓക്കേ|ഓകെ|യെസ്|ഉവ്വ്|ആ|"
    r"ஆம்|ஆமாம்|ஆமா|சரி|சரிதான்|ஓகே|ஓக்கே|எஸ்|யெஸ்)" + WORD_END,
    re.IGNORECASE,
)
_REPEAT_RE = re.compile(
    WORD_START + r"(repeat|again|أعيد|اعيد|مرة ثانية|مرة ثانيه|വീണ്ടും|ഒന്നുകൂടി|மறுபடியும்|மீண்டும்|திரும்ப)" + WORD_END,
    re.IGNORECASE,
)


def spoken_yes_no(transcript: str) -> Optional[bool]:
    """False if the caller said no (or that they will repeat), True if only
    yes, None if neither was heard."""
    if not transcript:
        return None
    transcript = normalize_script(transcript)
    if _NO_RE.search(transcript):
        return False
    if _YES_RE.search(transcript):
        return True
    return None


def _parse_option(value: Any, options: tuple[dict[str, Any], ...], id_key: str) -> Optional[dict[str, Any]]:
    """Accept a 1-based option number or the item's id."""
    text = normalize_digits(str(value)) if value is not None else ""
    if text.isdigit() and 1 <= int(text) <= len(options):
        return options[int(text) - 1]
    return next((o for o in options if str(o.get(id_key)) == str(value)), None)


_AR_DAYS = ("الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد")
_AR_MONTHS = ("يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو",
              "يوليو", "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر")


@dataclass(frozen=True)
class _IndicWords:
    """Words for dates and times in a language that says them in the order
    'Monday, December 7, afternoon 2 o'clock 30 minutes'."""
    days: tuple[str, ...]     # from Monday
    months: tuple[str, ...]
    periods: tuple[str, str, str, str]  # morning, noon to 4 PM, to 7 PM, night
    on_the_hour: str
    with_minutes: str
    doctor: str
    clinic: str
    or_: str
    and_: str


_INDIC: dict[str, _IndicWords] = {
    "ml": _IndicWords(
        days=("തിങ്കളാഴ്ച", "ചൊവ്വാഴ്ച", "ബുധനാഴ്ച", "വ്യാഴാഴ്ച", "വെള്ളിയാഴ്ച", "ശനിയാഴ്ച", "ഞായറാഴ്ച"),
        months=("ജനുവരി", "ഫെബ്രുവരി", "മാർച്ച്", "ഏപ്രിൽ", "മേയ്", "ജൂൺ",
                "ജൂലൈ", "ഓഗസ്റ്റ്", "സെപ്റ്റംബർ", "ഒക്ടോബർ", "നവംബർ", "ഡിസംബർ"),
        periods=("രാവിലെ", "ഉച്ചയ്ക്ക്", "വൈകിട്ട്", "രാത്രി"),
        on_the_hour="{hour} മണിക്ക്", with_minutes="{hour} മണി {minute} മിനിറ്റിന്",
        doctor="ഡോക്ടർ", clinic="ക്ലിനിക്ക്", or_=", അല്ലെങ്കിൽ ", and_="; പിന്നെ ",
    ),
    "ta": _IndicWords(
        days=("திங்கட்கிழமை", "செவ்வாய்க்கிழமை", "புதன்கிழமை", "வியாழக்கிழமை", "வெள்ளிக்கிழமை", "சனிக்கிழமை",
              "ஞாயிற்றுக்கிழமை"),
        months=("ஜனவரி", "பிப்ரவரி", "மார்ச்", "ஏப்ரல்", "மே", "ஜூன்",
                "ஜூலை", "ஆகஸ்ட்", "செப்டம்பர்", "அக்டோபர்", "நவம்பர்", "டிசம்பர்"),
        periods=("காலை", "மதியம்", "மாலை", "இரவு"),
        on_the_hour="{hour} மணிக்கு", with_minutes="{hour} மணி {minute} நிமிடத்துக்கு",
        doctor="டாக்டர்", clinic="கிளினிக்", or_=", அல்லது ", and_="; மேலும் ",
    ),
}


_DOCTOR_TITLES = frozenset({"dr", "doctor", "prof", "professor", "al", "el", "دكتور", "دكتورة", "الدكتور", "الدكتورة", "د"})
_ANY_DOCTOR = frozenset({"any", "anyone", "any doctor"})


def _name_words(name: str) -> list[str]:
    words = re.sub(r"[^\w]+|_", " ", name.lower()).split()
    return [w for w in words if w not in _DOCTOR_TITLES]


def match_doctors(name: str, doctors: list[dict[str, str]]) -> tuple[dict[str, str], ...]:
    """Doctors whose name fits what the caller said. Every word said must be
    close to a word of the name, so 'Mohammed' finds 'Mohamed'. Returns the
    best matches: more than one when the name is shared (two Dr. Ahmeds)."""
    said = _name_words(name)
    if not said:
        return ()
    scored = []
    for doctor in doctors:
        words = _name_words(doctor.get("doctor_name") or "")
        closest = [max((SequenceMatcher(None, w, x).ratio() for x in words), default=0.0) for w in said]
        if min(closest) >= 0.8:
            scored.append((sum(closest) / len(closest), doctor))
    best = max((score for score, _ in scored), default=0.0)
    return tuple(doctor for score, doctor in scored if score >= best - 0.05)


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
    return f"{_speak_day(value, language)} {_speak_clock(value, language)}"


def _speak_day(value: datetime, language: Optional[str]) -> str:
    year = f" {value.year}" if value.year != riyadh_now().year else ""
    if (language or "en").startswith("ar"):
        return f"{_AR_DAYS[value.weekday()]} {value.day} {_AR_MONTHS[value.month - 1]}{year}"
    if words := _INDIC.get(language or ""):
        return f"{words.days[value.weekday()]}, {words.months[value.month - 1]} {value.day}{year and ',' + year},"
    return f"{value.strftime('%A')}, {value.day} {value.strftime('%B')}{year}"


def _speak_clock(value: datetime, language: Optional[str]) -> str:
    hour12 = value.hour % 12 or 12
    clock = f"{hour12}" if value.minute == 0 else f"{hour12}:{value.minute:02d}"
    if (language or "en").startswith("ar"):
        period = "صباحاً" if value.hour < 12 else ("ظهراً" if value.hour == 12 else "مساءً")
        return f"الساعة {clock} {period}"
    if words := _INDIC.get(language or ""):
        period = words.periods[(value.hour >= 12) + (value.hour >= 16) + (value.hour >= 19)]
        pattern = words.with_minutes if value.minute else words.on_the_hour
        return f"{period} {pattern.format(hour=hour12, minute=value.minute)}"
    return f"at {clock} {'AM' if value.hour < 12 else 'PM'}"


def speak_name(name: str, *, keep_short: bool = False) -> str:
    """The hospital system stores names in capitals; the voice may spell those out.
    `keep_short` leaves short clinic names such as ENT in capitals."""
    return " ".join(
        w.title() if w.isupper() and not (keep_short and len(w) <= 3) else w for w in (name or "").split()
    )


def speak_slots(slots: Sequence[dict[str, Any]], language: Optional[str] = "en") -> str:
    """The offered times in one phrase, without repeating a doctor or a day:
    'Dr. Sami on Monday, 7 December at 11 AM, or at 12 PM'."""
    arabic = (language or "en").startswith("ar")
    indic = _INDIC.get(language or "")
    no_name = indic.doctor if indic else "الدكتور" if arabic else "the doctor"
    parts: list[str] = []
    last_doctor = last_day = None
    for slot in slots:
        value = parse_local(slot["start_time"])
        doctor = speak_name(slot.get("doctor_name") or "") or no_name
        day, clock = _speak_day(value, language), _speak_clock(value, language)
        words = []
        if doctor != last_doctor:
            words.append(f"{doctor}," if indic else doctor)
        if doctor != last_doctor or day != last_day:
            words.append(day if indic else f"يوم {day}" if arabic else f"on {day}")
        parts.append(" ".join([*words, clock]))
        last_doctor, last_day = doctor, day
    return (indic.or_ if indic else "، أو " if arabic else ", or ").join(parts)


_EN_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen")
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_EN_ORDINALS = (
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
    "eighteenth", "nineteenth", "twentieth", "twenty-first", "twenty-second", "twenty-third",
    "twenty-fourth", "twenty-fifth", "twenty-sixth", "twenty-seventh", "twenty-eighth",
    "twenty-ninth", "thirtieth", "thirty-first",
)
_AR_ORDINALS = (
    "الأول", "الثاني", "الثالث", "الرابع", "الخامس", "السادس", "السابع", "الثامن", "التاسع",
    "العاشر", "الحادي عشر", "الثاني عشر", "الثالث عشر", "الرابع عشر", "الخامس عشر",
    "السادس عشر", "السابع عشر", "الثامن عشر", "التاسع عشر", "العشرون", "الحادي والعشرون",
    "الثاني والعشرون", "الثالث والعشرون", "الرابع والعشرون", "الخامس والعشرون",
    "السادس والعشرون", "السابع والعشرون", "الثامن والعشرون", "التاسع والعشرون", "الثلاثون",
    "الحادي والثلاثون",
)


def _en_under_100(n: int) -> str:
    if n < 20:
        return _EN_ONES[n]
    tens, ones = divmod(n, 10)
    return _EN_TENS[tens] + (f"-{_EN_ONES[ones]}" if ones else "")


def _en_year(year: int) -> str:
    """1984 -> 'nineteen eighty-four', 2005 -> 'two thousand and five', 2012 -> 'twenty twelve'."""
    if 2000 <= year < 2010:
        return "two thousand" + (f" and {_EN_ONES[year - 2000]}" if year > 2000 else "")
    high, low = divmod(year, 100)
    if low == 0:
        return f"{_en_under_100(high)} hundred"
    return f"{_en_under_100(high)} {'oh ' + _EN_ONES[low] if low < 10 else _en_under_100(low)}"


def speak_dob(iso_date: str, language: Optional[str] = "en") -> str:
    """Date of birth in words, for read-back: '1984-01-01' -> 'the first of January,
    nineteen eighty-four' / 'الأول من يناير عام 1984'. Never digits for day or month."""
    try:
        value = datetime.fromisoformat(iso_date[:10]).date()
    except ValueError:
        return iso_date
    if (language or "en").startswith("ar"):
        return f"{_AR_ORDINALS[value.day - 1]} من {_AR_MONTHS[value.month - 1]} عام {value.year}"
    if words := _INDIC.get(language or ""):
        return f"{value.year} {words.months[value.month - 1]} {value.day}"
    return f"the {_EN_ORDINALS[value.day - 1]} of {value.strftime('%B')}, {_en_year(value.year)}"


# New-patient fields, in the order they are asked (one per turn).
_NEW_PATIENT_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("full_name", "the patient's full name"),
    ("date_of_birth", "the patient's date of birth"),
    ("id_number", "the patient's 10-digit National ID, Iqama or Border number (they may also type it "
                  "on the keypad)"),
    ("mobile", "a Saudi mobile number for SMS messages"),
    ("mobile_confirmed", "whether the mobile number you read back is correct (call "
                         "submit_new_patient_details with item mobile_confirmed and value yes or no)"),
)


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
        whatsapp_enabled: bool = WHATSAPP_ENABLED,
    ):
        self._gw = gateway
        self._escalation = escalation_engine
        self._now = now_fn
        self._whatsapp_enabled = whatsapp_enabled
        self._handlers: dict[str, Handler] = {
            SELECT_LANGUAGE_AND_INTENT: self._select_language_and_intent,
            SUBMIT_IDENTIFIER: self._submit_identifier,
            CONFIRM_REJECTED_ID: self._confirm_rejected_id,
            DECLARE_NEW_PATIENT: self._declare_new_patient,
            SUBMIT_PATIENT_STATUS: self._submit_patient_status,
            VERIFY_DOB: self._verify_dob,
            SUBMIT_PDPL_CONSENT: self._submit_pdpl_consent,
            SUBMIT_NEW_PATIENT_DETAILS: self._submit_new_patient_details,
            SUBMIT_SAFETY_ANSWER: self._submit_safety_answer,
            VERIFY_OTP_CODE: self._verify_otp_code,
            SELECT_CLINICAL_NEED: self._select_clinical_need,
            REQUEST_OTHER_SLOTS: self._request_other_slots,
            SELECT_SLOT: self._select_slot,
            CONFIRM_ACTION: self._confirm_action,
            SELECT_UPCOMING_APPOINTMENT: self._select_upcoming_appointment,
            SUBMIT_RESCHEDULE_PREFERENCE: self._submit_reschedule_preference,
            PROVIDE_CANCELLATION_REASON: self._provide_cancellation_reason,
            SUBMIT_WHATSAPP_CONSENT: self._submit_whatsapp_consent,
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
                lead="why_system_down",
            )
        except Exception as exc:  # never let a bug drop the call silently
            logger.exception("Session %s: unhandled error in %s", ctx.session_id, action)
            result = await self._handoff(
                ctx, EscalationSignal.unhandled_exception(type(exc).__name__), "Something went wrong on our side.",
                lead="why_error",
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
        if self._expects_new_patient_id(ctx):
            return await self.handle_turn(ctx, SUBMIT_NEW_PATIENT_DETAILS, id_number=digits)
        if self._expects_mobile(ctx):
            return await self.handle_turn(ctx, SUBMIT_NEW_PATIENT_DETAILS, mobile=digits)
        if ctx.state == CallState.SMS_OTP_CHALLENGE:
            return await self.handle_turn(ctx, VERIFY_OTP_CODE, code=digits)
        return None

    def expected_dtmf_length(self, ctx: CallContext) -> Optional[int]:
        if ctx.state == CallState.GREETING and ctx.language is None:
            return 1
        if ctx.state == CallState.COLLECT_IDENTIFIER or self._expects_new_patient_id(ctx):
            return 10
        if self._expects_mobile(ctx):
            return 10
        if ctx.state == CallState.SMS_OTP_CHALLENGE:
            return LIMITS.otp_length
        return None

    def read_answer(
        self, ctx: CallContext, turns: Sequence[str], *, question_heard: bool
    ) -> Optional[SpokenAnswer]:
        """Read a plain answer without the LLM: an ID, a mobile number, a code, or
        a clear yes or no. None means the LLM must read it. `turns` is what the
        caller said since the agent last spoke. A yes or no counts only when the
        caller heard the whole question it answers (`question_heard`)."""
        if ctx.language is None or ctx.is_terminal:
            return None
        text = " ".join(turns)
        length = self.expected_dtmf_length(ctx)
        if length and extract_spoken_digits(text):
            return self._read_number(ctx, turns, length)
        return self._read_yes_no(ctx, text) if question_heard else None

    def _read_number(self, ctx: CallContext, turns: Sequence[str], length: int) -> Optional[SpokenAnswer]:
        text = " ".join(turns)
        if has_unreadable_number(text) or "?" in text or "؟" in text:
            return None
        if ctx.state == CallState.SMS_OTP_CHALLENGE:
            digits = extract_spoken_digits(text)
            action, name, complete = VERIFY_OTP_CODE, "code", len(digits) == length
        elif self._expects_mobile(ctx):
            digits = newest_number(turns)
            action, name = SUBMIT_NEW_PATIENT_DETAILS, "mobile"
            complete = normalize_saudi_mobile(digits) is not None
        else:
            digits = newest_number(turns)
            action = SUBMIT_IDENTIFIER if ctx.state == CallState.COLLECT_IDENTIFIER else SUBMIT_NEW_PATIENT_DETAILS
            name, complete = "id_number", len(digits) == length
        if complete:
            return SpokenAnswer(action, {name: digits})
        if _MIN_NUMBER_PART <= len(digits) < length and is_only_a_number(text):
            return SpokenAnswer(action, {name: digits}, complete=False)
        return None

    def _read_yes_no(self, ctx: CallContext, text: str) -> Optional[SpokenAnswer]:
        if ctx.state == CallState.CHECK_PATIENT_STATUS:
            if ctx.booking_for_self is None:
                return SpokenAnswer(SUBMIT_PATIENT_STATUS, {"for_self": True}) if says_for_self(text) else None
            visited = says_visited_before(text)
            return None if visited is None else SpokenAnswer(SUBMIT_PATIENT_STATUS, {"visited_before": visited})
        if ctx.state == CallState.NEW_PATIENT_DETAILS and self._awaiting_mobile_yes_no(ctx):
            correct = clear_yes_no(text)
            return None if correct is None else SpokenAnswer(
                SUBMIT_NEW_PATIENT_DETAILS, {"mobile_confirmed": correct})
        if ctx.state == CallState.CLOSING:
            # Only "no, thank you": after a yes the LLM hears what else they want.
            return SpokenAnswer(CONFIRM_ACTION, {"confirmed": False}) if clear_yes_no(text) is False else None
        if ctx.state in _YES_NO_STEPS:
            action, name, extra_yes = _YES_NO_STEPS[ctx.state]
            answer = clear_yes_no(text, extra_yes)
            return None if answer is None else SpokenAnswer(action, {name: answer})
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
                "The caller has not chosen a language yet. When they say Arabic, English, Malayalam or "
                "Tamil, or speak in one of them, call select_language_and_intent (add the intent if they said it)."
            )
        elif ctx.state == CallState.COLLECT_IDENTIFIER:
            if ctx.declared_new_patient:
                lines.append(
                    "The caller is a NEW patient. Their ID is needed to open the medical file and check "
                    "insurance, so say that briefly when you ask for it. Do not ask again whether they "
                    "have visited before."
                )
        elif ctx.state == CallState.NEW_PATIENT_DETAILS:
            field_name = self._next_new_patient_field(ctx)
            question = dict(_NEW_PATIENT_QUESTIONS).get(field_name or "")
            if question:
                lines.append(f"Next: ask only for {question}.")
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
            if ctx.state == CallState.CONFIRM_BOOKING and ctx.patient_name:
                lines.append(f"Patient: {ctx.patient_name}")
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
                lines.append(f"Appointment {i}: {self._appointment_line(ctx, appt)}")
        elif ctx.state == CallState.GATHER_RESCHEDULE_PREFERENCE and ctx.target_appointment:
            lines.append(f"Appointment being moved: {self._appointment_line(ctx, ctx.target_appointment)}")
        elif ctx.state == CallState.CONFIRM_CANCEL and ctx.target_appointment:
            lines.append(f"Appointment: {self._appointment_line(ctx, ctx.target_appointment)}")
        if ctx.booking_for_self is False and ctx.state in _PATIENT_DETAIL_STATES:
            lines.append(
                "The caller is booking for SOMEONE ELSE (e.g. a family member). Ask for the "
                "PATIENT's details, not the caller's, e.g. 'the patient's date of birth'."
            )
        if ctx.state == CallState.CHECK_PATIENT_STATUS and ctx.declared_new_patient:
            lines.append("The caller already said this is a first visit; do not ask again whether they visited before.")
        if ctx.id_rejected and self._expects_id(ctx):
            lines.append(
                "The last ID did not pass the check. If the caller says the number is correct, call "
                "confirm_rejected_id. If they say digits again, call the ID tool with the digits."
            )
        allowed = sorted(allowed_actions(ctx.state))
        if allowed:
            lines.append("Tools you may call now: " + ", ".join(allowed))
        return "\n".join(line for line in lines if line)

    @staticmethod
    def _appointment_who(appt: dict[str, Any]) -> str:
        return ", ".join(n for n in (appt.get("doctor_name"), appt.get("department_name")) if n) or "the clinic"

    @staticmethod
    def _speak_who(ctx: CallContext, appt: dict[str, Any]) -> str:
        doctor = speak_name(appt.get("doctor_name") or "")
        clinic = speak_name(appt.get("department_name") or "", keep_short=True)
        words = _INDIC.get(_lang(ctx))
        return ", ".join(n for n in (doctor, clinic) if n) or (words.clinic if words else "the clinic")

    @classmethod
    def _appointment_line(cls, ctx: CallContext, appt: dict[str, Any]) -> str:
        return f"{cls._appointment_who(appt)}, {speak_time(appt['start_time'], _lang(ctx))}"

    @staticmethod
    def _sent_note(sent_by: Optional[str]) -> str:
        """The caller must only hear about a message that really went out."""
        if sent_by:
            return f"{sent_by} was sent; mention it."
        return "No SMS was sent and no WhatsApp message; do not say that one was or will be."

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

    def _result(
        self, ctx: CallContext, note: str = "", *, lead: str | tuple[str, ...] | None = None,
        ask: Optional[str] = None, **values: Any,
    ) -> TurnResult:
        """`note` tells the LLM what happened. `lead` and `ask` are phrases.py keys
        that say the same to the caller: `lead` before the step's question ("" when
        the question alone is enough), `ask` instead of it. `values` fill them in."""
        text = f"{note}\n{self.describe(ctx)}" if note else self.describe(ctx)
        return TurnResult(ctx, text.strip(), speech=self._speech(ctx, note, lead, ask, values))

    def _speech(
        self, ctx: CallContext, note: str, lead: str | tuple[str, ...] | None, ask: Optional[str],
        values: dict[str, Any],
    ) -> Optional[str]:
        """The exact line to speak, or None when the LLM must word it: a note with
        no phrase for it, or a step with no fixed question."""
        if ctx.state == CallState.EMERGENCY_ESCALATION and ctx.language is None:
            return f"{phrase('emergency', Language.ARABIC)} {phrase('emergency', Language.ENGLISH)}"
        if ctx.language is None or (note and lead is None and ask is None):
            return None
        question = phrase(ask, ctx.language, **values) if ask else self._question(ctx, again=lead in _ASK_AGAIN)
        if question is None:
            return None
        before = (lead,) if isinstance(lead, str) else lead or ()
        spoken = " ".join([*(phrase(key, ctx.language, **values) for key in before if key), question])
        if ctx.language == Language.ARABIC and _LATIN_RE.search(spoken):
            # Doctor, clinic and patient names come in English from the hospital
            # system. The LLM says them in Arabic; the voice would misread them.
            return None
        return spoken

    def _question(self, ctx: CallContext, again: bool = False) -> Optional[str]:
        """The fixed question (or closing line) of the current step. `again` picks
        the short form where there is one. None: the LLM must word this step."""
        def say(key: str, **values: Any) -> str:
            # The caller may be speaking for someone else, e.g. a family member.
            options = [f"{key}_again"] if again else []
            options += [f"{key}_patient"] if ctx.booking_for_self is False else []
            return phrase(next((k for k in options if k in PHRASES), key), ctx.language, **values)

        state, lang = ctx.state, _lang(ctx)
        if state == CallState.GREETING:
            return say("ask_intent")
        if state == CallState.CHECK_PATIENT_STATUS:
            return say("ask_for_whom" if ctx.booking_for_self is None else "ask_visited")
        if state == CallState.COLLECT_IDENTIFIER:
            # A new patient is told why the ID is needed: the LLM words that.
            return None if ctx.declared_new_patient else say("ask_id")
        if state == CallState.VERIFY_IDENTITY:
            return say("ask_dob")
        if state == CallState.NEW_PATIENT_CONSENT:
            return say("ask_consent")
        if state == CallState.NEW_PATIENT_DETAILS:
            field_name = self._next_new_patient_field(ctx)
            if field_name == "mobile_confirmed":
                return say("ask_mobile_correct", mobile=_group_digits(ctx.new_patient["mobile"]))
            key = {"full_name": "ask_name", "date_of_birth": "ask_dob", "id_number": "ask_id",
                   "mobile": "ask_mobile"}.get(field_name or "")
            return say(key) if key else None
        if state == CallState.SMS_OTP_CHALLENGE:
            return say("ask_otp", length=LIMITS.otp_length)
        if state == CallState.SAFETY_CHECK:
            return say("ask_severe")
        if state == CallState.FETCH_SLOTS and ctx.offered_slots:
            return say("ask_which_slot" if len(ctx.offered_slots) > 1 else "ask_one_slot",
                       options=speak_slots(ctx.offered_slots, lang))
        if state == CallState.CONFIRM_BOOKING and ctx.selected_slot:
            slot = ctx.selected_slot
            if not (ctx.patient_name and slot.get("doctor_name") and ctx.specialty_name):
                return None
            clinic = speak_name(ctx.specialty_name, keep_short=True)
            if ctx.language == Language.ENGLISH and not clinic.lower().endswith("clinic"):
                clinic = f"{clinic} clinic"
            return say("ask_book", patient=speak_name(ctx.patient_name), doctor=speak_name(slot["doctor_name"]), clinic=clinic,
                       when=speak_time(slot["start_time"], lang), payment=self._payment_speech(ctx))
        if state == CallState.CONFIRM_RESCHEDULE and ctx.selected_slot and ctx.target_appointment:
            slot = ctx.selected_slot
            if not slot.get("doctor_name"):
                return None
            return say("ask_move", old=speak_time(ctx.target_appointment["start_time"], lang),
                       new=speak_time(slot["start_time"], lang), doctor=speak_name(slot["doctor_name"]),
                       payment=self._payment_speech(ctx))
        if state == CallState.FETCH_UPCOMING_APPOINTMENTS and ctx.upcoming:
            words = _INDIC.get(lang)
            separator = words.and_ if words else "، و" if ctx.language == Language.ARABIC else "; and "
            return say("ask_which_appointment",
                       appointments=separator.join(
                           f"{self._speak_who(ctx, a)}, {speak_time(a['start_time'], lang)}" for a in ctx.upcoming))
        if state in (CallState.GATHER_RESCHEDULE_PREFERENCE, CallState.CAPTURE_CANCELLATION_REASON):
            question = say("ask_new_time" if state == CallState.GATHER_RESCHEDULE_PREFERENCE else "ask_move_instead")
            if again or not ctx.target_appointment:
                return question
            found = say("appointment_found", who=self._speak_who(ctx, ctx.target_appointment),
                        when=speak_time(ctx.target_appointment["start_time"], lang))
            return f"{found} {question}"
        if state == CallState.CONFIRM_CANCEL and ctx.target_appointment:
            return say("ask_cancel", who=self._speak_who(ctx, ctx.target_appointment),
                       when=speak_time(ctx.target_appointment["start_time"], lang))
        if state == CallState.WHATSAPP_CONSENT:
            return say("ask_whatsapp")
        if state == CallState.CLOSING:
            return say("ask_anything_else")
        if state == CallState.HUMAN_RECEPTION_HANDOFF:
            return say("transfer")
        if state == CallState.EMERGENCY_ESCALATION:
            return say("emergency")
        if state == CallState.END_CALL:
            name = self._caller_first_name(ctx)
            if not name or (ctx.language == Language.ARABIC and _LATIN_RE.search(name)):
                return say("goodbye")
            return say("goodbye_name", name=name)
        return None  # NARROW_CLINICAL_NEED: the caller may have said the reason already

    @staticmethod
    def _first_name(ctx: CallContext) -> str:
        words = (ctx.patient_name or "").split()
        return words[0].title() if words else ""

    @classmethod
    def _caller_first_name(cls, ctx: CallContext) -> str:
        """The name to call the caller by: only when verified, and not when the
        file is someone else's."""
        return cls._first_name(ctx) if ctx.is_verified and ctx.booking_for_self is not False else ""

    @staticmethod
    def _payment_speech(ctx: CallContext) -> str:
        if ctx.payment_mode == PaymentMode.INSURANCE:
            return phrase("pay_insurance", ctx.language)
        return phrase("pay_self_not_covered" if ctx.self_pay_notice else "pay_self", ctx.language)

    # ------------------------------------------------------------------- #
    # Global guards
    # ------------------------------------------------------------------- #

    async def _handoff(
        self, ctx: CallContext, signal: EscalationSignal, note: str = "", lead: Optional[str] = None
    ) -> TurnResult:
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
        return self._result(ctx, note, lead=lead)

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

    async def _nlu_failure(
        self, ctx: CallContext, note: str, lead: str = "not_caught", **values: Any
    ) -> TurnResult:
        failures = ctx.nlu_failures + 1
        ctx = ctx.evolve(nlu_failures=failures)
        if failures >= LIMITS.max_nlu_failures:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.NLU_RETRIES_EXHAUSTED, f"{failures} unclear answers"),
                "I am having trouble understanding.",
                lead="why_not_understood",
            )
        return self._result(ctx, note, lead=lead, **values)

    async def _report_unclear(self, ctx: CallContext, transcript: str = "", **_: Any) -> TurnResult:
        # At an ID step the caller often wraps the number in words that STT mishears
        # ("my Gamma number is ..."). If the transcript holds exactly 10 digits, use them.
        digits = extract_id_digits(transcript) if self._expects_id(ctx) else None
        if digits:
            logger.info("Session %s: ID digits recovered from an 'unclear' answer", ctx.session_id)
            if ctx.state == CallState.COLLECT_IDENTIFIER:
                return await self._submit_identifier(ctx, id_number=digits)
            return await self._submit_new_patient_details(ctx, id_number=digits)
        if self._expects_mobile(ctx):
            # Digits or a read-back "no" are a real answer, not an unclear one.
            if extract_spoken_digits(transcript) or (
                self._awaiting_mobile_yes_no(ctx) and spoken_yes_no(transcript) is not None
            ):
                return await self._submit_new_patient_details(ctx, transcript=transcript)
            if _REPEAT_RE.search(normalize_script(transcript)):
                return self._result(ctx, "The caller will say the number again. Say 'go ahead' briefly and listen.",
                                    ask="go_ahead")
        return await self._nlu_failure(ctx, "The answer was unclear. Politely ask again, more simply.")

    # ------------------------------------------------------------------- #
    # GREETING / CLOSING
    # ------------------------------------------------------------------- #

    async def _select_language_and_intent(
        self,
        ctx: CallContext,
        language: Optional[str] = None,
        intent: Optional[str] = None,
        new_patient: Optional[bool] = None,
        **_: Any,
    ) -> TurnResult:
        if new_patient:
            ctx = ctx.evolve(declared_new_patient=True)
        if ctx.language is None:
            parsed_language = parse_language(language)
            if parsed_language is None:
                return await self._nlu_failure(ctx, "Language not recognised. Ask in English: Arabic, English, "
                                               "Malayalam or Tamil?")
            # The language is locked from here on.
            ctx = ctx.evolve(language=parsed_language, nlu_failures=0)

        parsed_intent = parse_intent(intent)
        if parsed_intent is None:
            if intent:
                return await self._nlu_failure(ctx, "Intent not recognised. Ask: book, reschedule or cancel?")
            return self._result(ctx, "Language set.", lead="")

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
        if ctx.intent == CallIntent.BOOK and not self._patient_status_known(ctx):
            return self._result(ctx.evolve(state=CallState.CHECK_PATIENT_STATUS))
        return self._after_patient_status(ctx)

    def _after_patient_status(self, ctx: CallContext) -> TurnResult:
        """First visit (booking) -> open a new file; otherwise ask for the ID."""
        if ctx.declared_new_patient and ctx.intent == CallIntent.BOOK:
            return self._result(ctx.evolve(state=CallState.NEW_PATIENT_CONSENT))
        return self._result(ctx.evolve(state=CallState.COLLECT_IDENTIFIER))

    @staticmethod
    def _patient_status_known(ctx: CallContext) -> bool:
        return ctx.booking_for_self is not None and (ctx.visited_before is not None or ctx.declared_new_patient)

    # ------------------------------------------------------------------- #
    # CHECK_PATIENT_STATUS (booking only)
    # ------------------------------------------------------------------- #

    async def _submit_patient_status(
        self,
        ctx: CallContext,
        for_self: Optional[bool] = None,
        visited_before: Optional[bool] = None,
        **_: Any,
    ) -> TurnResult:
        if for_self is None and visited_before is None:
            return await self._nlu_failure(ctx, "Answer not understood. Ask the question again.")
        if for_self is not None:
            ctx = ctx.evolve(booking_for_self=bool(for_self))
        if visited_before is not None:
            ctx = ctx.evolve(visited_before=bool(visited_before))
            if not visited_before:
                ctx = ctx.evolve(declared_new_patient=True)
        ctx = ctx.evolve(nlu_failures=0)
        logger.info(
            "Session %s: patient status for_self=%s visited_before=%s",
            ctx.session_id, ctx.booking_for_self, ctx.visited_before,
        )
        if ctx.booking_for_self is None:
            return self._result(ctx, "Still missing: is the appointment for the caller or for someone else?", lead="")
        if not self._patient_status_known(ctx):
            question = "Have you visited us before?" if ctx.booking_for_self else "Has the patient visited us before?"
            return self._result(ctx, f"Still missing: ask '{question}'", lead="")
        return self._after_patient_status(ctx)

    @staticmethod
    def _reset_transaction(ctx: CallContext) -> CallContext:
        return ctx.evolve(
            specialty_id=None, specialty_name=None, doctor_id=None, asked_doctor=None,
            asked_doctor_ids=(), preferred_date=None,
            time_of_day=None, offered_slots=(), rejected_slot_ids=frozenset(), selected_slot=None,
            hold_id=None, upcoming=(), target_appointment=None, cancellation_reason=None,
            confirmed_appointment_id=None, booking_reference=None, pending_message=None, self_pay_notice=False,
            payment_mode=PaymentMode.INSURANCE if ctx.coverage_inforce else PaymentMode.CASH,
        )

    # ------------------------------------------------------------------- #
    # COLLECT_IDENTIFIER
    # ------------------------------------------------------------------- #

    async def _invalid_id(self, ctx: CallContext, check: Any) -> TurnResult:
        """A locally invalid ID. Used by both ID steps.
        Checksum failure: 1st -> ask for the keypad; any later one -> reception.
        Length/prefix: read back what was heard; the last try asks for it slowly;
        after max_id_attempts, reception."""
        attempts = ctx.id_attempts + 1
        ctx = ctx.evolve(id_attempts=attempts, id_rejected=True, nlu_failures=0)
        logger.info("Session %s: ID rejected locally (%s), attempt %d", ctx.session_id, check.error, attempts)
        if check.error == "checksum":
            if ctx.id_keypad_asks:
                return await self._id_handoff(ctx, f"checksum failed again after keypad ask ({attempts} invalid IDs)")
            return self._ask_id_on_keypad(
                ctx, "That ID did not pass our check; a digit was probably misheard.", lead="id_check_failed"
            )
        if attempts >= LIMITS.max_id_attempts:
            return await self._id_handoff(ctx, f"{attempts} invalid IDs")
        reason = {
            "length": "It must be exactly 10 digits.",
            "prefix": "It must start with 1 (National ID), 2 (Iqama), or 3/4 (Border number).",
        }.get(check.error or "", "")
        heard = _group_digits(check.id_number)
        readback = (
            f" Read back what you heard, in groups, so they can spot the wrong digit: {heard}."
            if heard else ""
        )
        if attempts == LIMITS.max_id_attempts - 1:
            ask = (
                "This is the last try. Ask them to say it slowly, three digits at a time, or to "
                "type it on the phone keypad."
            )
        else:
            ask = "Ask them to repeat it slowly or type it."
        last_try = attempts == LIMITS.max_id_attempts - 1
        return self._result(
            ctx, f"That ID is not valid. {reason}{readback} {ask}",
            lead=f"id_{check.error}" if heard and reason else "not_caught",
            ask="repeat_id_last" if last_try else "repeat_id", heard=heard,
        )

    def _ask_id_on_keypad(self, ctx: CallContext, reason: str, lead: str) -> TurnResult:
        ctx = ctx.evolve(id_keypad_asks=ctx.id_keypad_asks + 1)
        return self._result(
            ctx,
            f"{reason} Do not read the number back. Ask them, in one short sentence, to type the "
            "10-digit ID on the phone keypad.",
            lead=lead, ask="type_id",
        )

    async def _id_handoff(self, ctx: CallContext, detail: str) -> TurnResult:
        return await self._handoff(
            ctx,
            EscalationSignal.for_reason(EscalationReason.ID_VALIDATION_FAILED, detail),
            "The ID could not be checked. Say one short, neutral sentence that a receptionist will "
            "help with it; do not blame the caller.",
            lead="why_id",
        )

    async def _confirm_rejected_id(self, ctx: CallContext, **_: Any) -> TurnResult:
        """The caller insists a rejected ID is right ("that's correct"). It still
        failed the check, so it cannot be used: ask for the keypad (once more at
        most), then hand over. Never loops."""
        if not (ctx.id_rejected and self._expects_id(ctx)):
            return await self._nlu_failure(ctx, "No ID is waiting to be confirmed. Follow the CURRENT STEP.")
        ctx = ctx.evolve(nlu_failures=0)
        if ctx.id_keypad_asks >= 2:
            return await self._id_handoff(ctx, "caller insists on an ID that fails the check")
        return self._ask_id_on_keypad(
            ctx,
            "The caller says the number is correct, but it did not pass our check. Say you "
            "understand, and that typing it avoids a hearing mistake.",
            lead="id_typing_helps",
        )

    async def _lookup_id(self, ctx: CallContext, check: Any) -> tuple[CallContext, dict[str, Any]]:
        """Store a valid ID, look it up, and set coverage / payment mode."""
        ctx = ctx.evolve(
            id_number=check.id_number, id_type=check.id_type.value if check.id_type else None,
            id_rejected=False, nlu_failures=0,
        )
        lookup = await self._gw.lookup_patient_and_eligibility(check.id_number)
        inforce = (lookup.get("coverage") or {}).get("inforce")
        ctx = ctx.evolve(
            coverage_inforce=inforce,
            payment_mode=PaymentMode.INSURANCE if inforce else PaymentMode.CASH,
        )
        return ctx, lookup

    @staticmethod
    def _apply_patient_record(ctx: CallContext, lookup: dict[str, Any]) -> CallContext:
        """Load an existing file into the context (not yet verified)."""
        patient = lookup.get("patient") or {}
        mobile_on_file = normalize_saudi_mobile(patient.get("mobile") or "") if patient.get("mobile") else None
        return ctx.evolve(
            patient_found=True,
            declared_new_patient=False,
            patient_id=patient.get("patient_id") or None,
            mrn=patient.get("mrn") or None,
            patient_name=patient.get("full_name") or None,
            mobile_on_file=mobile_on_file,
            dob_on_file=patient.get("date_of_birth"),
            recent_visit=lookup.get("recent_visit"),
            # Caller-ID match is recorded for audit only: DOB is still mandatory.
            ani_matches_file=bool(ctx.caller_number and mobile_on_file and ctx.caller_number == mobile_on_file),
        )

    async def _submit_identifier(self, ctx: CallContext, id_number: str = "", **_: Any) -> TurnResult:
        check = validate_saudi_id(id_number)
        if not check.ok:
            return await self._invalid_id(ctx, check)
        ctx, lookup = await self._lookup_id(ctx, check)

        if not lookup.get("found"):
            misses = ctx.id_not_found + 1
            ctx = ctx.evolve(id_not_found=misses)
            logger.info(
                "Session %s: no MRN for id=%s, miss %d", ctx.session_id, mask_id(check.id_number), misses
            )
            if misses < LIMITS.max_id_not_found and not ctx.declared_new_patient:
                # First miss: the ID may have been misheard. Re-check it from the keypad.
                # Skipped when the caller already told us this is their first visit.
                return self._result(
                    ctx,
                    "We could not find that ID. Do not say they are a new patient yet. Ask them to type "
                    "the 10-digit ID on the phone keypad so we can check it once more.",
                    lead="id_not_found", ask="type_id",
                )
            ctx = ctx.evolve(patient_found=False)
            if ctx.declared_new_patient and ctx.intent == CallIntent.BOOK:
                return self._result(
                    ctx.evolve(state=CallState.NEW_PATIENT_CONSENT),
                    "Thank them. Continue opening their new file.",
                    lead="thanks",
                )
            no_match = "Tell the caller, in one short neutral sentence, that no matching record was found."
            if ctx.intent == CallIntent.BOOK:
                return self._result(
                    ctx.evolve(state=CallState.NEW_PATIENT_CONSENT),
                    f"{no_match} Then continue as a new patient.",
                    lead="no_record",
                )
            return self._result(
                ctx.evolve(state=CallState.CLOSING),
                f"{no_match} There is no upcoming booking under this ID. Offer to register them and "
                "book a new appointment.",
            )

        if ctx.declared_new_patient:
            # They thought they were new, but a file exists: use it and verify as usual.
            logger.info("Session %s: declared new patient already has a file", ctx.session_id)
        ctx = self._apply_patient_record(ctx, lookup)
        if not ctx.dob_on_file:
            # Cannot do the DOB check against an empty record: fall back to the OTP challenge.
            logger.info("Session %s: no DOB on file; using SMS OTP challenge", ctx.session_id)
            return await self._start_otp(ctx, ctx.mobile_on_file, OtpPurpose.VERIFY_EXISTING)
        return self._result(ctx.evolve(state=CallState.VERIFY_IDENTITY))

    async def _declare_new_patient(self, ctx: CallContext, **_: Any) -> TurnResult:
        """Caller says this is their first visit / they are a new patient.
        Booking: switch to the new-file path (the ID is asked there, after name
        and DOB). Reschedule/cancel: stay at the ID step but skip the keypad
        re-check, since a new patient is unlikely to have a file."""
        logger.info("Session %s: caller declared new patient", ctx.session_id)
        ctx = ctx.evolve(declared_new_patient=True, visited_before=False, nlu_failures=0)
        if ctx.intent != CallIntent.BOOK:
            return self._result(ctx, "Noted: first visit.", lead="")
        if ctx.booking_for_self is None:
            return self._result(
                ctx.evolve(state=CallState.CHECK_PATIENT_STATUS),
                "Noted: first visit. Still missing: is the appointment for the caller or for someone else?",
                lead="",
            )
        return self._result(ctx.evolve(state=CallState.NEW_PATIENT_CONSENT), "Noted: first visit.", lead="")

    # ------------------------------------------------------------------- #
    # VERIFY_IDENTITY
    # ------------------------------------------------------------------- #

    async def _verify_dob(self, ctx: CallContext, date_of_birth: str = "", **_: Any) -> TurnResult:
        dob = parse_dob(date_of_birth)
        if dob is None:
            return await self._nlu_failure(ctx, "Could not understand that date. Ask for day, month and year.",
                                           lead="date_not_caught")
        if dob.isoformat() == (ctx.dob_on_file or "")[:10]:
            logger.info("Session %s: identity verified by DOB (ani_match=%s)", ctx.session_id, ctx.ani_matches_file)
            return await self._route_verified(ctx.evolve(is_verified=True, nlu_failures=0))

        attempts = ctx.dob_attempts + 1
        ctx = ctx.evolve(dob_attempts=attempts, nlu_failures=0)
        logger.info("Session %s: DOB mismatch, attempt %d", ctx.session_id, attempts)
        if attempts >= LIMITS.max_dob_attempts:
            return await self._start_otp(ctx, ctx.mobile_on_file, OtpPurpose.VERIFY_EXISTING)
        return self._result(ctx, "That date of birth does not match our records. Ask them to try once more.",
                            lead="dob_mismatch")

    async def _start_otp(
        self, ctx: CallContext, mobile: Optional[str], purpose: OtpPurpose, prefix: str = ""
    ) -> TurnResult:
        if not mobile:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.VERIFICATION_FAILED, "no mobile on file for OTP"),
                "Identity could not be verified by phone.",
                lead="why_identity",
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
        sent = "otp_sent_file" if purpose == OtpPurpose.VERIFY_EXISTING else "otp_sent_new"
        return self._result(ctx, f"{prefix} {note}".strip(), lead=None if prefix else sent)

    # ------------------------------------------------------------------- #
    # New patient: consent, details, OTP
    # ------------------------------------------------------------------- #

    async def _submit_pdpl_consent(self, ctx: CallContext, consented: bool = False, **_: Any) -> TurnResult:
        if not consented:
            return await self._handoff(
                ctx.evolve(pdpl_consent=False),
                EscalationSignal.for_reason(EscalationReason.CONSENT_DECLINED, "caller declined PDPL consent"),
                "No file can be created without consent.",
                lead="why_consent",
            )
        logger.info("Session %s: PDPL consent given", ctx.session_id)
        return self._result(ctx.evolve(pdpl_consent=True, state=CallState.NEW_PATIENT_DETAILS, nlu_failures=0))

    @staticmethod
    def _next_new_patient_field(ctx: CallContext) -> Optional[str]:
        """The next new-patient field to ask for, in the agreed order:
        name -> DOB -> ID (skipped if already known) -> mobile -> mobile read-back."""
        details = ctx.new_patient
        for name, _question in _NEW_PATIENT_QUESTIONS:
            if name == "id_number":
                if not ctx.id_number:
                    return name
            elif name not in details:
                return name
        return None

    def _expects_new_patient_id(self, ctx: CallContext) -> bool:
        return ctx.state == CallState.NEW_PATIENT_DETAILS and self._next_new_patient_field(ctx) == "id_number"

    def _expects_id(self, ctx: CallContext) -> bool:
        return ctx.state == CallState.COLLECT_IDENTIFIER or self._expects_new_patient_id(ctx)

    def _expects_mobile(self, ctx: CallContext) -> bool:
        """The mobile step: asking for the number or for the read-back answer."""
        return ctx.state == CallState.NEW_PATIENT_DETAILS and self._next_new_patient_field(ctx) in (
            "mobile", "mobile_confirmed",
        )

    @staticmethod
    def _awaiting_mobile_yes_no(ctx: CallContext) -> bool:
        return bool(ctx.new_patient.get("mobile")) and "mobile_confirmed" not in ctx.new_patient

    def _mobile_from_turn(
        self, ctx: CallContext, mobile: Optional[str], transcript: str, mixed: bool
    ) -> Optional[str]:
        """The mobile digits the caller said this turn. At the mobile step the
        transcript (one caller turn per line) wins over the model's value, which may
        add, drop or fix digits.
        No transcript (keypad, tests) or other fields in the same call -> the
        model's value. A turn with no spoken digits has no new number."""
        if not transcript or mixed or not self._expects_mobile(ctx):
            return mobile or None
        return newest_number(transcript.splitlines()) or None

    async def _mobile_retry(self, ctx: CallContext, reason: str, lead: str) -> TurnResult:
        """A failed mobile try (invalid, or "no" at the read-back). 1st -> ask
        again; 2nd -> offer the keypad; 3rd -> reception, but only after the
        keypad was offered. Never counts as an unclear answer."""
        attempts = ctx.mobile_attempts + 1
        ctx = ctx.evolve(mobile_attempts=attempts, nlu_failures=0)
        logger.info("Session %s: mobile try %d failed", ctx.session_id, attempts)
        if attempts >= LIMITS.max_mobile_attempts and ctx.mobile_keypad_offered:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.MOBILE_VALIDATION_FAILED, f"{attempts} failed mobile tries"),
                "The mobile number could not be taken. Say one short, neutral sentence that a "
                "receptionist will help with it; do not blame the caller.",
                lead="why_mobile",
            )
        if attempts >= LIMITS.max_mobile_attempts - 1 and not ctx.mobile_keypad_offered:
            ctx = ctx.evolve(mobile_keypad_offered=True)
            ask = "Then ask them, in one short sentence, to type the 10-digit mobile number on the phone keypad."
            question = "type_mobile"
        else:
            ask = "Then ask them to say the mobile number again."
            question = "repeat_mobile"
        return self._result(ctx, f"{reason} {ask}", lead=lead, ask=question)

    async def _submit_new_patient_details(
        self,
        ctx: CallContext,
        full_name: Optional[str] = None,
        date_of_birth: Optional[str] = None,
        id_number: Optional[str] = None,
        mobile: Optional[str] = None,
        mobile_confirmed: Optional[bool] = None,
        transcript: str = "",
        **_: Any,
    ) -> TurnResult:
        # The model often resends every field it has; only changed ones count.
        stored = ctx.new_patient
        if full_name and " ".join(full_name.split()) == stored.get("full_name"):
            full_name = None
        if date_of_birth and (dob := parse_dob(date_of_birth)) and dob.isoformat() == stored.get("date_of_birth"):
            date_of_birth = None
        if id_number and ctx.id_number and normalize_digits(id_number) == ctx.id_number:
            id_number = None
        heard_mobile = self._mobile_from_turn(
            ctx, mobile, transcript, mixed=bool(full_name or date_of_birth or id_number)
        )
        awaiting_yes_no = self._awaiting_mobile_yes_no(ctx)
        details = dict(ctx.new_patient)
        notes: list[str] = []
        leads: list[tuple[str, dict[str, Any]]] = []  # the same notes, as phrases
        problems: list[str] = []
        if full_name and full_name.strip():
            details["full_name"] = " ".join(full_name.split())
            notes.append(
                f"Read the name back to check it: {details['full_name']}. If the name sounds unusual, "
                "ask them to spell it, then call this tool again with the corrected name."
            )
            leads.append(("name_noted", {"name": details["full_name"]}))
        if date_of_birth:
            dob = parse_dob(date_of_birth)
            if dob:
                details["date_of_birth"] = dob.isoformat()
                notes.append(
                    f"Read the date of birth back in words, exactly like this: "
                    f"'{speak_dob(dob.isoformat(), _lang(ctx))}'. Never say it as numbers."
                )
                leads.append(("dob_noted", {"dob": speak_dob(dob.isoformat(), _lang(ctx))}))
            else:
                problems.append("the date of birth was not a valid date")
        ctx = ctx.evolve(new_patient=details)
        if problems:
            return await self._nlu_failure(
                ctx, "Please re-check: " + "; ".join(problems) + ".", lead="date_not_caught")

        # Mobile: the code checks the digits and the read-back answer; the model
        # only relays them. mobile_confirmed is set only by a yes to a read-back.
        stored_mobile = details.get("mobile")
        if heard_mobile:
            normalized = normalize_saudi_mobile(heard_mobile)
            if normalized is None or normalized != stored_mobile:
                # A different number replaces an unconfirmed one: that is a "no".
                if awaiting_yes_no:
                    details.pop("mobile", None)
                    ctx = ctx.evolve(new_patient=details)
                if normalized is None:
                    return await self._mobile_retry(
                        ctx,
                        f"That mobile number is not valid (heard {len(heard_mobile)} digits: "
                        f"{_group_digits(heard_mobile)}). Tell the caller in one short line: a Saudi "
                        "mobile is 10 digits starting with 05.",
                        lead="mobile_invalid",
                    )
                if awaiting_yes_no and ctx.mobile_attempts + 1 >= LIMITS.max_mobile_attempts - 1:
                    # The second failed number: stop reading back; keypad next, then reception.
                    return await self._mobile_retry(
                        ctx, "The mobile number could not be confirmed by voice.", lead="mobile_not_confirmed")
                if awaiting_yes_no:
                    ctx = ctx.evolve(mobile_attempts=ctx.mobile_attempts + 1)
                # A new number must be read back before any SMS is sent.
                details["mobile"] = normalized
                ctx = ctx.evolve(new_patient=details)
                notes.append(
                    f"Read the mobile number back in groups: {_group_digits(normalized)}. "
                    "Ask if it is correct."
                )
            elif awaiting_yes_no and spoken_yes_no(transcript) is None and mobile_confirmed is None:
                notes.append(f"Read the mobile number back again: {_group_digits(normalized)}. Ask if it is correct.")
            else:
                heard_mobile = None  # same number repeated: treat the turn as the read-back answer
        elif mobile and transcript and self._expects_mobile(ctx) and not awaiting_yes_no:
            notes.append("No mobile digits were heard. Ask for the mobile number again.")
            leads.append(("not_caught", {}))
        if awaiting_yes_no and not heard_mobile:
            answer = spoken_yes_no(transcript)
            if answer is None:
                answer = mobile_confirmed
            if answer is True:
                details["mobile_confirmed"] = "yes"
                ctx = ctx.evolve(new_patient=details)
            elif answer is False:
                details.pop("mobile", None)
                return await self._mobile_retry(
                    ctx.evolve(new_patient=details), "The caller says the number is wrong. Apologise briefly.",
                    lead="mobile_wrong",
                )

        if id_number:
            check = validate_saudi_id(id_number)
            if not check.ok:
                return await self._invalid_id(ctx, check)
            ctx, lookup = await self._lookup_id(ctx, check)
            if lookup.get("found"):
                return await self._new_patient_has_file(ctx, lookup)
            ctx = ctx.evolve(patient_found=False)
            logger.info("Session %s: no file for new patient id=%s", ctx.session_id, mask_id(check.id_number))
            notes.append("Thank them for the ID.")
            leads.append(("thanks", {}))

        ctx = ctx.evolve(nlu_failures=0)
        note = " ".join(notes)
        if self._next_new_patient_field(ctx) is None:
            return await self._start_otp(ctx, details["mobile"], OtpPurpose.REGISTER_NEW, note)
        if len(leads) > 1:
            return self._result(ctx, note)  # several details at once: the LLM words the read-back
        # The mobile read-back needs no lead: it is the step's question.
        lead, values = leads[0] if leads else ("", {})
        return self._result(ctx, note, lead=lead, **values)

    async def _new_patient_has_file(self, ctx: CallContext, lookup: dict[str, Any]) -> TurnResult:
        """The 'new' patient's ID already has a file: use it, never open a second one.
        DOB given and matching -> verified. DOB not matching or none on file -> SMS
        code to the mobile on file. DOB not asked yet -> the normal DOB check."""
        given_dob = ctx.new_patient.get("date_of_birth")
        ctx = self._apply_patient_record(ctx, lookup).evolve(new_patient={}, nlu_failures=0)
        logger.info("Session %s: new-patient ID already has a file; using it", ctx.session_id)
        found = "A medical file already exists under this ID, so do not open a new one."
        if not given_dob:
            return self._result(ctx.evolve(state=CallState.VERIFY_IDENTITY), found)
        if ctx.dob_on_file and given_dob == ctx.dob_on_file[:10]:
            logger.info("Session %s: identity verified by DOB on existing file", ctx.session_id)
            return await self._route_verified(ctx.evolve(is_verified=True), f"{found} Tell the caller briefly.")
        return await self._start_otp(ctx, ctx.mobile_on_file, OtpPurpose.VERIFY_EXISTING, found)

    async def _verify_otp_code(self, ctx: CallContext, code: str = "", **_: Any) -> TurnResult:
        digits = normalize_digits(code)
        if len(digits) != LIMITS.otp_length:
            return await self._nlu_failure(ctx, f"The code has {LIMITS.otp_length} digits. Ask them to repeat it.",
                                           lead="otp_length", length=LIMITS.otp_length)
        if not ctx.otp_challenge_id:
            return await self._handoff(
                ctx, EscalationSignal.for_reason(EscalationReason.OTP_FAILED, "no active OTP challenge"),
                lead="why_otp",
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
                    lead="why_otp",
                )
            return self._result(ctx, "That code is not correct. Ask them to check the SMS and try again.",
                                lead="otp_wrong")

        ctx = ctx.evolve(otp_challenge_id=None, nlu_failures=0)
        if ctx.otp_purpose == OtpPurpose.REGISTER_NEW:
            try:
                created = await self._gw.create_patient({
                    "full_name": ctx.new_patient["full_name"],
                    "date_of_birth": ctx.new_patient["date_of_birth"],
                    "mobile": ctx.new_patient["mobile"],
                    "national_id": ctx.id_number,
                    "id_type": ctx.id_type,
                    "pdpl_consent": ctx.pdpl_consent,
                })
            except DuplicatePatientError:
                # The OTP proved the caller's own mobile, not that this ID is theirs.
                return await self._handoff(
                    ctx,
                    EscalationSignal.for_reason(
                        EscalationReason.REGISTRATION_MISMATCH, "ID already on file with other details"
                    ),
                    "The registration could not be completed. Say one short, neutral sentence that a "
                    "receptionist will help with it; do not say that this ID is already registered.",
                    lead="why_registration",
                )
            ctx = ctx.evolve(
                patient_found=True,
                patient_id=created.get("patient_id") or None,
                mrn=created.get("mrn") or None,
                patient_name=ctx.new_patient["full_name"],
                mobile_on_file=ctx.new_patient["mobile"],
                dob_on_file=ctx.new_patient["date_of_birth"],
            )
            logger.info("Session %s: new patient registration ready", ctx.session_id)
        logger.info("Session %s: identity verified by OTP", ctx.session_id)
        return await self._route_verified(ctx.evolve(is_verified=True))

    # ------------------------------------------------------------------- #
    # Verified routing
    # ------------------------------------------------------------------- #

    async def _route_verified(self, ctx: CallContext, prefix: str = "") -> TurnResult:
        verified = f"{prefix} {self._verified_note(ctx)}".strip()
        if ctx.intent == CallIntent.BOOK:
            if not ctx.departments:
                ctx = ctx.evolve(departments=tuple(await self._gw.list_departments()))
            return self._result(ctx.evolve(state=CallState.NARROW_CLINICAL_NEED), verified)
        if ctx.intent in (CallIntent.RESCHEDULE, CallIntent.CANCEL):
            if prefix:
                return await self._enter_upcoming(ctx, verified)
            name = self._caller_first_name(ctx)
            return await self._enter_upcoming(ctx, verified, lead="thanks_name" if name else "thanks", name=name)
        return self._result(ctx.evolve(state=CallState.CLOSING), f"{verified} Ask what they need.")

    @classmethod
    def _verified_note(cls, ctx: CallContext) -> str:
        """Tell the model to greet the verified caller by first name, once."""
        first_name = cls._first_name(ctx)
        if not first_name:
            return "Identity verified. Thank the caller briefly."
        return (f"Identity verified. Thank the caller by first name ({first_name}) once, "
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
        doctor_name: Optional[str] = None,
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

        ctx = ctx.evolve(specialty_id=dept_id, specialty_name=dept_name, doctor_id=doctor_id,
                         asked_doctor=None, asked_doctor_ids=(), nlu_failures=0)
        if doctor_id is None:
            ctx = await self._apply_asked_doctor(ctx, doctor_name)
        if symptoms and symptoms.strip():
            logger.info("Session %s: safety check asked", ctx.session_id)
            return self._result(ctx.evolve(state=CallState.SAFETY_CHECK))
        return await self._continue_to_slots(ctx)

    async def _continue_to_slots(self, ctx: CallContext) -> TurnResult:
        ctx = await self._stage2_eligibility(ctx, self._now().date().isoformat())
        return await self._fetch_slots(ctx, await self._doctor_not_found_note(ctx))

    async def _apply_asked_doctor(self, ctx: CallContext, doctor_name: Optional[str]) -> CallContext:
        """Limit the slot search to the doctor the caller named; 'any' lifts the limit."""
        name = " ".join((doctor_name or "").split())
        if not name:
            return ctx
        if name.lower() in _ANY_DOCTOR:
            return ctx.evolve(doctor_id=None, asked_doctor=None, asked_doctor_ids=())
        matches = match_doctors(name, await self._gw.list_doctors(ctx.specialty_id or ""))
        logger.info("Session %s: caller asked for a doctor by name, %d match(es)", ctx.session_id, len(matches))
        if not matches:
            # Keep any earlier doctor choice; the note tells the caller.
            return ctx.evolve(asked_doctor=name, asked_doctor_ids=())
        return ctx.evolve(doctor_id=None, asked_doctor=name,
                          asked_doctor_ids=tuple(d["doctor_id"] for d in matches))

    async def _doctor_not_found_note(self, ctx: CallContext) -> str:
        if not ctx.asked_doctor or ctx.asked_doctor_ids:
            return ""
        names = "; ".join(d["doctor_name"] for d in await self._gw.list_doctors(ctx.specialty_id or ""))
        return (
            f"No doctor called '{ctx.asked_doctor}' was matched in this clinic. Doctors here: {names}. If one "
            "of these is clearly the doctor they meant, call request_other_slots with doctor_name exactly as "
            "written here. Otherwise tell the caller you could not find that doctor in this clinic and offer "
            "the options below. Do not read out the list of doctors."
        )

    async def _submit_safety_answer(self, ctx: CallContext, severe: Optional[bool] = None, **_: Any) -> TurnResult:
        if severe is None:
            return await self._nlu_failure(ctx, "Ask again: yes or no, is anything severe right now?")
        if severe:
            return await self._emergency(ctx)
        logger.info("Session %s: safety check passed", ctx.session_id)
        return await self._continue_to_slots(ctx)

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

    async def _search_slots(self, ctx: CallContext) -> list[dict[str, Any]]:
        return await self._gw.get_available_slots(
            ctx.specialty_id or "",
            ctx.payment_mode.value,
            ctx.doctor_id,
            ctx.preferred_date,
            doctor_ids=ctx.asked_doctor_ids,
            time_of_day=ctx.time_of_day,
            limit=LIMITS.max_slot_offers,
            exclude_slot_ids=ctx.rejected_slot_ids,
        )

    async def _fetch_slots(self, ctx: CallContext, note: str = "", lead: Optional[str] = None) -> TurnResult:
        slots = await self._search_slots(ctx)
        if not slots:
            lead = None  # the search is widened below: the LLM explains how
        if not slots and ctx.asked_doctor_ids:
            note = (f"{note} {ctx.asked_doctor} has no other open times that fit. Say so, then offer "
                    "these times with other doctors in the same clinic.").strip()
            ctx = ctx.evolve(asked_doctor=None, asked_doctor_ids=())
            slots = await self._search_slots(ctx)
        if not slots and ctx.time_of_day:
            note = (f"{note} Nothing is open in the {ctx.time_of_day}. Say so, then offer these other "
                    "times.").strip()
            ctx = ctx.evolve(time_of_day=None)
            slots = await self._search_slots(ctx)
        if not slots and ctx.preferred_date:
            note = "Nothing is open from the day they asked for. Say so, then offer these earlier times."
            ctx = ctx.evolve(preferred_date=None)
            slots = await self._search_slots(ctx)
        if not slots:
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.NO_SLOTS, "no open slots in search window"),
                "There are no open slots in the next two weeks.",
                lead="why_no_slots",
            )
        ctx = ctx.evolve(state=CallState.FETCH_SLOTS, offered_slots=tuple(slots), selected_slot=None, hold_id=None)
        return self._result(ctx, note, lead=lead)

    async def _request_other_slots(
        self, ctx: CallContext, preferred_date: Optional[str] = None, time_of_day: Optional[str] = None,
        doctor_name: Optional[str] = None, **_: Any
    ) -> TurnResult:
        if doctor_name and ctx.intent == CallIntent.RESCHEDULE:
            return self._result(ctx, "An appointment can only be moved with the same doctor. Say so, and offer "
                                     "these options or ask for another day.", lead="same_doctor_only")
        previous = ctx
        if doctor_name:
            ctx = await self._apply_asked_doctor(ctx, doctor_name)
            not_found = await self._doctor_not_found_note(ctx)
            if not_found:
                return self._result(previous, not_found)
        ctx = ctx.evolve(
            preferred_date=self._clean_date(preferred_date) or ctx.preferred_date,
            time_of_day=self._clean_time_of_day(time_of_day),
            # Asking for a doctor is not turning down that doctor's offered time.
            rejected_slot_ids=ctx.rejected_slot_ids | {
                s["slot_id"] for s in ctx.offered_slots if not doctor_name or s["doctor_id"] not in ctx.asked_doctor_ids
            },
            nlu_failures=0,
        )
        slots = await self._search_slots(ctx)
        if not slots:
            return self._result(previous, "No other slots match that preference. Offer the same options again.",
                                lead="no_other_slots")
        return self._result(ctx.evolve(offered_slots=tuple(slots)), "New options found.", lead="")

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
                visit_type="follow_up" if self._is_follow_up(ctx, slot) else "new",
            )
        except SlotUnavailableError as exc:
            logger.info("Session %s: slot conflict on hold (%s)", ctx.session_id, exc.code)
            ctx = ctx.evolve(rejected_slot_ids=ctx.rejected_slot_ids | {slot["slot_id"]})
            return await self._fetch_slots(
                ctx, "Sorry, that slot was just taken. Apologise and offer the next available options.",
                lead="slot_taken",
            )

        ctx = ctx.evolve(selected_slot=slot, hold_id=hold["hold_id"], nlu_failures=0)
        if rescheduling:
            # Re-check NPHIES coverage against the NEW date. The slot always carries its
            # clinic; the appointment being moved may not.
            ctx = ctx.evolve(specialty_id=slot.get("department_id") or ctx.specialty_id,
                             payment_mode=PaymentMode.INSURANCE if ctx.coverage_inforce else PaymentMode.CASH,
                             self_pay_notice=False)
            ctx = await self._stage2_eligibility(ctx, slot["start_time"][:10])
            return self._result(ctx.evolve(state=CallState.CONFIRM_RESCHEDULE))
        return self._result(ctx.evolve(state=CallState.CONFIRM_BOOKING))

    @staticmethod
    def _is_follow_up(ctx: CallContext, slot: dict[str, Any]) -> bool:
        """A repeat visit to the recent doctor, whether offered or asked for by name."""
        if not ctx.recent_visit:
            return False
        return bool(ctx.doctor_id) or slot["doctor_id"] == ctx.recent_visit.get("doctor_id")

    async def _confirm_action(self, ctx: CallContext, confirmed: bool = False, **_: Any) -> TurnResult:
        if ctx.state == CallState.CONFIRM_BOOKING:
            return await self._confirm_booking(ctx, confirmed)
        if ctx.state == CallState.CONFIRM_RESCHEDULE:
            return await self._confirm_reschedule(ctx, confirmed)
        if ctx.state == CallState.CONFIRM_CANCEL:
            return await self._confirm_cancel(ctx, confirmed)
        # CLOSING: "anything else?"
        if confirmed:
            return self._result(ctx, "Ask what else they need: book, reschedule or cancel.",
                                lead="of_course", ask="ask_intent")
        ctx = await self.cleanup_holds(ctx)
        return self._result(ctx.evolve(state=CallState.END_CALL))

    async def _decline_hold(self, ctx: CallContext, note: str, lead: str) -> TurnResult:
        rejected = ctx.rejected_slot_ids | ({ctx.selected_slot["slot_id"]} if ctx.selected_slot else set())
        ctx = await self.cleanup_holds(ctx)
        return await self._fetch_slots(ctx.evolve(rejected_slot_ids=rejected), note, lead)

    async def _confirm_booking(self, ctx: CallContext, confirmed: bool) -> TurnResult:
        if not confirmed:
            return await self._decline_hold(ctx, "No problem. Offer these other options.", lead="no_problem")
        try:
            booking = await self._gw.commit_booking(
                {"hold_id": ctx.hold_id, "idempotency_key": f"book-{ctx.session_id}-{ctx.hold_id}"}
            )
        except SlotUnavailableError:
            return await self._decline_hold(ctx, "The hold expired before confirmation. Apologise and offer new options.",
                                            lead="hold_expired")

        slot = ctx.selected_slot or {}
        ctx = ctx.evolve(
            state=CallState.BOOKING_COMMITTED,
            confirmed_appointment_id=booking["appointment_id"],
            booking_reference=booking.get("reference"),
            hold_id=None,
        )
        logger.info("Session %s: booking committed (%s)", ctx.session_id, booking["appointment_id"])
        return await self._after_commit(
            ctx.evolve(last_outcome="booked"), "The appointment is booked. Tell the caller.",
            self._message("booking_confirmed", booking["appointment_id"], slot, booking.get("reference")),
            lead="booked",
        )

    # ------------------------------------------------------------------- #
    # Reschedule / cancel
    # ------------------------------------------------------------------- #

    async def _enter_upcoming(
        self, ctx: CallContext, note: str = "", lead: Optional[str] = None, **values: Any
    ) -> TurnResult:
        appointments = tuple(await self._gw.get_upcoming_appointments(ctx.patient_id or ctx.mrn or ""))
        ctx = ctx.evolve(upcoming=appointments, state=CallState.FETCH_UPCOMING_APPOINTMENTS)
        if not appointments:
            return self._result(
                ctx.evolve(state=CallState.CLOSING),
                f"{note} There are no upcoming appointments on this file. Tell the caller and offer to book one.",
            )
        if len(appointments) == 1:
            return await self._apply_target(ctx, appointments[0], note, lead, **values)
        return self._result(ctx, note, lead=lead, **values)

    async def _select_upcoming_appointment(self, ctx: CallContext, option: Any = None, **_: Any) -> TurnResult:
        appt = _parse_option(option, ctx.upcoming, "appointment_id")
        if appt is None:
            return await self._nlu_failure(ctx, "Ask which of the listed appointments they mean.")
        return await self._apply_target(ctx.evolve(nlu_failures=0), appt)

    def within_cutoff(self, start_iso: str) -> bool:
        return parse_local(start_iso) - self._now() <= timedelta(hours=LIMITS.modification_cutoff_hours)

    async def _apply_target(
        self, ctx: CallContext, appt: dict[str, Any], note: str = "", lead: Optional[str] = None, **values: Any
    ) -> TurnResult:
        ctx = ctx.evolve(target_appointment=appt)
        if self.within_cutoff(appt["start_time"]):
            logger.info("Session %s: appointment within 24h cutoff; handing off", ctx.session_id)
            return await self._handoff(
                ctx,
                EscalationSignal.for_reason(EscalationReason.CUTOFF_WINDOW, "change requested within 24h"),
                "Per hospital policy, appointments cannot be changed or cancelled by phone within 24 hours "
                "of the visit. Explain this policy before the transfer.",
                lead="why_cutoff",
            )
        if ctx.intent == CallIntent.RESCHEDULE:
            return self._result(ctx.evolve(state=CallState.GATHER_RESCHEDULE_PREFERENCE), note,
                                lead=lead, **values)
        return self._result(ctx.evolve(state=CallState.CAPTURE_CANCELLATION_REASON),
                            f"{note} Appointment found: {self._appointment_line(ctx, appt)}.".strip(),
                            lead=None if note and lead is None else lead or "", **values)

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
            # Never offer the time they already have.
            rejected_slot_ids=ctx.rejected_slot_ids | {f"{target.get('doctor_id')}|{target.get('start_time')}"},
            nlu_failures=0,
        )
        return await self._fetch_slots(ctx)

    async def _confirm_reschedule(self, ctx: CallContext, confirmed: bool) -> TurnResult:
        if not confirmed:
            return await self._decline_hold(ctx, "No problem, the current appointment is unchanged. Offer other options.",
                                            lead="no_problem_unchanged")
        old_id = (ctx.target_appointment or {}).get("appointment_id")
        try:
            result = await self._gw.reschedule_appointment(old_id, ctx.hold_id, ctx.patient_id or ctx.mrn or "")
        except SlotUnavailableError:
            return await self._decline_hold(ctx, "The hold expired before confirmation. The old appointment is unchanged. Offer new options.",
                                            lead="hold_expired_unchanged")

        slot = ctx.selected_slot or {}
        ctx = ctx.evolve(
            state=CallState.RESCHEDULE_COMMITTED,
            confirmed_appointment_id=result["appointment_id"],
            booking_reference=result.get("reference"),
            hold_id=None,
        )
        logger.info("Session %s: reschedule committed (old %s -> new %s)", ctx.session_id, old_id, result["appointment_id"])
        return await self._after_commit(
            ctx.evolve(last_outcome="rescheduled"), "The appointment has been moved. Tell the caller.",
            self._message("appointment_rescheduled", result["appointment_id"], slot, result.get("reference")),
            lead="moved",
        )

    async def _provide_cancellation_reason(
        self, ctx: CallContext, wants_reschedule_instead: bool = False, reason: Optional[str] = None, **_: Any
    ) -> TurnResult:
        if wants_reschedule_instead:
            return self._result(ctx.evolve(intent=CallIntent.RESCHEDULE, state=CallState.GATHER_RESCHEDULE_PREFERENCE,
                                           nlu_failures=0), ask="ask_new_time")
        clean_reason = (reason or "").strip()[:200] or "patient_requested"
        return self._result(ctx.evolve(cancellation_reason=clean_reason, state=CallState.CONFIRM_CANCEL, nlu_failures=0))

    async def _confirm_cancel(self, ctx: CallContext, confirmed: bool) -> TurnResult:
        if not confirmed:
            return self._result(ctx.evolve(state=CallState.CLOSING), "The appointment is kept as it is.",
                                lead="kept")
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
                lead="why_cancel_failed",
            )
        ctx = ctx.evolve(state=CallState.CANCEL_COMMITTED)
        logger.info("Session %s: cancellation committed (%s)", ctx.session_id, appt.get("appointment_id"))
        # No question here: a cancellation goes to WhatsApp only if the patient agreed before.
        return await self._send_and_close(
            ctx.evolve(last_outcome="cancelled"), "The appointment is cancelled. Tell the caller.",
            self._message("appointment_cancelled", appt.get("appointment_id"), appt, None),
            lead="cancelled",
        )

    # ------------------------------------------------------------------- #
    # Booking messages (WhatsApp, else SMS)
    # ------------------------------------------------------------------- #

    @staticmethod
    def _message(event: str, appointment_id: Any, slot: dict[str, Any], reference: Optional[str]) -> dict[str, Any]:
        return {
            "event": event, "appointment_id": appointment_id, "reference": reference,
            "doctor_name": slot.get("doctor_name"), "start_time": slot.get("start_time"),
        }

    async def _after_commit(self, ctx: CallContext, note: str, message: dict[str, Any], lead: str) -> TurnResult:
        """After a booking or a move: ask once per call for permission to use WhatsApp."""
        if self._whatsapp_enabled and ctx.mobile_on_file and ctx.whatsapp_consent is None:
            return self._result(ctx.evolve(state=CallState.WHATSAPP_CONSENT, pending_message=message), note, lead=lead)
        return await self._send_and_close(ctx, note, message, lead)

    async def _submit_whatsapp_consent(
        self, ctx: CallContext, agreed: Optional[bool] = None, transcript: str = "", **_: Any
    ) -> TurnResult:
        # "No. Okay. Send it." is not a clear answer, whatever the model made of it.
        if agreed is None or says_both_yes_and_no(transcript):
            return await self._nlu_failure(
                ctx, "Answer not understood. Ask again: may we send it by WhatsApp, yes or no?", lead="yes_or_no")
        logger.info("Session %s: WhatsApp consent=%s", ctx.session_id, bool(agreed))
        message = ctx.pending_message or {}
        ctx = ctx.evolve(whatsapp_consent=bool(agreed), pending_message=None, nlu_failures=0)
        return await self._send_and_close(ctx, "", message, lead="" if agreed else "no_problem")

    async def _send_and_close(self, ctx: CallContext, note: str, message: dict[str, Any], lead: str) -> TurnResult:
        language = (ctx.language or Language.ENGLISH).value
        sent_by, sent_lead = None, ""
        # Also called after a "no", so that the gateway stores it and sends no reminder.
        if self._whatsapp_enabled and ctx.mobile_on_file and await self._gw.send_whatsapp_notification(
            message["event"], message, ctx.patient_profile, consent=ctx.whatsapp_consent, language=language,
        ):
            sent_by, sent_lead = "A WhatsApp message", "sent_whatsapp"
        elif await self._gw.send_sms_notification(ctx.mobile_on_file or "", message["event"], {
            "doctor": message.get("doctor_name"), "when": speak_time(message.get("start_time") or "", _lang(ctx)),
            "reference": message.get("reference"), "language": language,
        }):
            sent_by, sent_lead = "An SMS", "sent_sms"
        return self._result(ctx.evolve(state=CallState.CLOSING), f"{note} {self._sent_note(sent_by)}".strip(),
                            lead=(lead, sent_lead))
