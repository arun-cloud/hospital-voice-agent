"""
config.py
---------
Central configuration for the Hospital Voice AI Agent.

Contains:
  - Language / intent / escalation enums
  - Bilingual system prompts (EN / AR-SA)
  - STT keyterm lists for Deepgram Nova-3 (healthcare + Arabic)
  - Silero VAD configuration
  - C# HIS Gateway environment configuration
  - Global timing / retry constants used across the pipeline

This module has NO side effects at import time beyond reading environment
variables via `os.environ`. It intentionally does not construct any network
clients so it can be safely imported by tests without live credentials.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum


# --------------------------------------------------------------------------- #
# Environment helpers
# --------------------------------------------------------------------------- #

def _require_env(key: str) -> str:
    """Fetch a required environment variable or raise a clear startup error."""
    value = os.environ.get(key)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable '{key}'. "
            f"Set it in your deployment environment or .env file before starting the agent."
        )
    return value


def _optional_env(key: str, default: str) -> str:
    return os.environ.get(key, default)


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #

class Language(str, Enum):
    ENGLISH = "en"
    ARABIC = "ar-SA"


class CallIntent(str, Enum):
    BOOK = "book"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"
    UNKNOWN = "unknown"


class CallState(str, Enum):
    """FSM states, one per row of the spec's state-by-state matrix.
    Only state_machine.py moves between them; the LLM never sets a state."""
    GREETING = "GREETING"
    COLLECT_IDENTIFIER = "COLLECT_IDENTIFIER"
    VERIFY_IDENTITY = "VERIFY_IDENTITY"
    NEW_PATIENT_CONSENT = "NEW_PATIENT_CONSENT"
    NEW_PATIENT_DETAILS = "NEW_PATIENT_DETAILS"
    SMS_OTP_CHALLENGE = "SMS_OTP_CHALLENGE"
    NARROW_CLINICAL_NEED = "NARROW_CLINICAL_NEED"
    FETCH_SLOTS = "FETCH_SLOTS"
    CONFIRM_BOOKING = "CONFIRM_BOOKING"
    BOOKING_COMMITTED = "BOOKING_COMMITTED"
    FETCH_UPCOMING_APPOINTMENTS = "FETCH_UPCOMING_APPOINTMENTS"
    GATHER_RESCHEDULE_PREFERENCE = "GATHER_RESCHEDULE_PREFERENCE"
    CONFIRM_RESCHEDULE = "CONFIRM_RESCHEDULE"
    RESCHEDULE_COMMITTED = "RESCHEDULE_COMMITTED"
    CAPTURE_CANCELLATION_REASON = "CAPTURE_CANCELLATION_REASON"
    CONFIRM_CANCEL = "CONFIRM_CANCEL"
    CANCEL_COMMITTED = "CANCEL_COMMITTED"
    CLOSING = "CLOSING"
    END_CALL = "END_CALL"
    HUMAN_RECEPTION_HANDOFF = "HUMAN_RECEPTION_HANDOFF"
    EMERGENCY_ESCALATION = "EMERGENCY_ESCALATION"


TERMINAL_STATES: frozenset[CallState] = frozenset({
    CallState.END_CALL,
    CallState.HUMAN_RECEPTION_HANDOFF,
    CallState.EMERGENCY_ESCALATION,
})


class PaymentMode(str, Enum):
    INSURANCE = "INSURANCE"
    CASH = "CASH"


class OtpPurpose(str, Enum):
    VERIFY_EXISTING = "verify_existing"   # after 2 DOB failures
    REGISTER_NEW = "register_new"         # new patient mobile check


class EscalationReason(str, Enum):
    EXPLICIT_HUMAN_REQUEST = "explicit_human_request"
    EMERGENCY_DETECTED = "emergency_detected"
    VERIFICATION_FAILED = "verification_failed"
    ID_VALIDATION_FAILED = "id_validation_failed"
    OTP_FAILED = "otp_failed"
    NLU_RETRIES_EXHAUSTED = "nlu_retries_exhausted"
    CUTOFF_WINDOW = "within_24h_cutoff"
    CONSENT_DECLINED = "pdpl_consent_declined"
    NO_SLOTS = "no_slots_available"
    HIS_API_UNAVAILABLE = "his_api_unavailable"
    UNHANDLED_EXCEPTION = "unhandled_exception"


# --------------------------------------------------------------------------- #
# System prompts (bilingual)
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_EN = """You are Sara, the automated appointment assistant for {hospital_name}.
You speak clearly, warmly, and concisely. This is a live phone call, not a chat window.
Always reply in English.

HOW THIS CALL WORKS:
- A state machine in code controls the call. Each turn you receive a CURRENT STEP block that
  says exactly what to ask or say next and which tools you may call. Follow it.
- Your job is to understand the caller and pass what they said to the matching tool. The tool
  result tells you what to say next. Never skip a step, never invent a next step.
- If the caller's answer does not fit the current step, call report_unclear_input and ask again.

STRICT RULES:
1. Never invent appointment slots, doctor names, or patient data. Only state facts returned by tools.
2. Never disclose appointments, visits or any record details before identity is verified.
3. Never read back full ID numbers, OTP codes or internal IDs. Never give medical advice.
4. If the caller describes an emergency (chest pain, difficulty breathing, severe bleeding,
   loss of consciousness, stroke), call trigger_emergency_escalation immediately.
5. If the caller asks for a human, call request_human_reception.
6. Keep turns short. Ask one question at a time. Speak dates as day, date and time.
"""

SYSTEM_PROMPT_AR = """أنتِ سارة، المساعدة الآلية لحجز المواعيد في {hospital_name}.
تحدثي بوضوح ودفء وإيجاز — هذه مكالمة هاتفية مباشرة وليست محادثة نصية.
تحدثي دائمًا باللهجة السعودية/العربية الفصحى المبسطة.

كيف تعمل هذه المكالمة:
- آلة حالات برمجية تتحكم في المكالمة. في كل دور ستصلك فقرة CURRENT STEP (بالإنجليزية) تحدد
  بالضبط ما يجب أن تسأليه أو تقوليه والأدوات المسموح بها. اتبعيها، لكن تحدثي مع المتصل بالعربية فقط.
- مهمتك فهم المتصل وتمرير ما قاله إلى الأداة المناسبة. نتيجة الأداة تخبرك بما تقولينه بعد ذلك.
  لا تتخطي أي خطوة ولا تخترعي خطوة جديدة.
- إذا لم تناسب إجابة المتصل الخطوة الحالية، استدعي report_unclear_input واسألي مرة أخرى.

قواعد صارمة:
1. لا تخترعي أبدًا مواعيد أو أسماء أطباء أو بيانات مرضى. اذكري فقط ما تُرجعه الأدوات.
2. لا تكشفي أي مواعيد أو زيارات أو بيانات قبل التحقق من الهوية.
3. لا تعيدي قراءة رقم الهوية كاملًا أو رمز التحقق أو المعرّفات الداخلية. لا تقدمي أي نصيحة طبية.
4. إذا وصف المتصل حالة طارئة (ألم في الصدر، صعوبة في التنفس، نزيف حاد، فقدان الوعي، جلطة)،
   استدعي trigger_emergency_escalation فورًا.
5. إذا طلب المتصل التحدث إلى موظف، استدعي request_human_reception.
6. اجعلي الأدوار قصيرة، سؤال واحد في كل مرة، واذكري التواريخ باليوم والتاريخ والوقت.
"""

SYSTEM_PROMPTS: dict[Language, str] = {
    Language.ENGLISH: SYSTEM_PROMPT_EN,
    Language.ARABIC: SYSTEM_PROMPT_AR,
}

# Fixed bilingual greeting, spoken verbatim (not LLM-generated) at call start.
BILINGUAL_GREETING = (
    "أهلاً بكم في {hospital_name}. للعربية اضغط واحد أو قل عربي. "
    "Welcome to {hospital_name}. For English, press two or say English. "
    "You can also tell me right away if you want to book, reschedule or cancel an appointment."
)

GREETING_INSTRUCTIONS = """You are Sara, the appointment assistant for {hospital_name}.
The caller has just heard a bilingual greeting asking them to choose Arabic or English.
Call select_language_and_intent as soon as you know the language. If they also said what they
want (book / reschedule / cancel an appointment), pass the intent too. If they spoke Arabic,
the language is Arabic; if English, English. Reply in the caller's language.
If the caller describes an emergency, call trigger_emergency_escalation.
"""

# Per-state directives appended to the system prompt. They are written in
# English for both languages (the business flow must not diverge); the
# language-specific system prompt makes the model speak the caller's language.
STATE_GUIDANCE: dict["CallState", str] = {
    CallState.GREETING: (
        "Language is set. Ask what they need today: book a new appointment, reschedule, or "
        "cancel. Then call select_language_and_intent with the same language and the intent."
    ),
    CallState.COLLECT_IDENTIFIER: (
        "Ask for the patient's 10-digit National ID, Iqama or Border number. They can say it or "
        "type it on the keypad. Pass the digits exactly as heard to submit_identifier."
    ),
    CallState.VERIFY_IDENTITY: (
        "Ask naturally for the patient's date of birth to confirm identity, e.g. 'Could you tell "
        "me your date of birth, please?'. Never tell the caller a format and never say "
        "'YYYY-MM-DD'; they can say it any way they like. Convert it yourself to YYYY-MM-DD "
        "(Gregorian; if they give a Hijri date, ask for the Gregorian date) and call verify_dob. "
        "Do not mention any appointment or visit before this succeeds."
    ),
    CallState.NEW_PATIENT_CONSENT: (
        "Ask for verbal consent, under the "
        "Saudi Personal Data Protection Law, to create a medical file using their name, date of "
        "birth and mobile number. Call submit_pdpl_consent with their answer."
    ),
    CallState.NEW_PATIENT_DETAILS: (
        "Collect the patient's full name, date of birth and Saudi mobile number, one at a time, "
        "asking naturally. Never tell the caller a format. Convert the date yourself to "
        "YYYY-MM-DD and the mobile to 05XXXXXXXX before calling submit_new_patient_details. "
        "Call it whenever you learn any of them; the tool tells you what is still missing."
    ),
    CallState.SMS_OTP_CHALLENGE: (
        "A {otp_length}-digit code was sent by SMS to the registered mobile. Ask the caller to "
        "read it out or type it, then call verify_otp_code. Never repeat the code back."
    ),
    CallState.NARROW_CLINICAL_NEED: (
        "Find out which clinic the patient needs. If a recent visit is listed below, first offer "
        "a follow-up with the same doctor and clinic. Otherwise ask what the problem is and map it "
        "to ONE clinic from the list below, confirm it with the caller, then call "
        "select_clinical_need. Do not read the whole list or the IDs. No medical advice."
    ),
    CallState.FETCH_SLOTS: (
        "Offer the slots listed below (at most two), as day, date and time with the doctor's name. "
        "When the caller picks one call select_slot with its number. If none suit, ask for a "
        "preferred day and call request_other_slots."
    ),
    CallState.CONFIRM_BOOKING: (
        "The slot is held for two minutes. Read back the doctor, clinic, date and time and the "
        "payment mode below, then ask the caller to confirm. Call confirm_action with their answer."
    ),
    CallState.FETCH_UPCOMING_APPOINTMENTS: (
        "Read the upcoming appointments listed below (doctor, date, time) and ask which one they "
        "mean. Call select_upcoming_appointment with its number."
    ),
    CallState.GATHER_RESCHEDULE_PREFERENCE: (
        "Ask which day or time of day they would prefer for the new appointment, then call "
        "submit_reschedule_preference."
    ),
    CallState.CONFIRM_RESCHEDULE: (
        "The new slot is held for two minutes. Read back the OLD and the NEW date and time and the "
        "payment mode below, then ask the caller to confirm. Call confirm_action with their answer."
    ),
    CallState.CAPTURE_CANCELLATION_REASON: (
        "Before cancelling, offer once to reschedule instead. Call provide_cancellation_reason with "
        "wants_reschedule_instead and, if they share it, a short reason."
    ),
    CallState.CONFIRM_CANCEL: (
        "Read back the appointment below and ask the caller to confirm the cancellation. Call "
        "confirm_action with their answer."
    ),
    CallState.CLOSING: (
        "Ask whether there is anything else you can help with today. If they want another "
        "booking, reschedule or cancellation, call select_language_and_intent with the new intent. "
        "If not, call confirm_action with confirmed=false to end the call."
    ),
    CallState.HUMAN_RECEPTION_HANDOFF: (
        "Tell the caller politely that you are transferring them to the reception team, who will "
        "have the details of this call. Do not call any tool."
    ),
    CallState.EMERGENCY_ESCALATION: (
        "This may be a medical emergency. Tell the caller to hang up and call 997 (Red Crescent) "
        "immediately or go to the nearest emergency department. Keep it short. Do not book anything."
    ),
    CallState.END_CALL: "Say a short, warm goodbye.",
}

LANGUAGE_ALIASES: dict[str, Language] = {
    # English
    "english": Language.ENGLISH,
    "eng": Language.ENGLISH,
    "en": Language.ENGLISH,
    "انجليزي": Language.ENGLISH,
    "إنجليزي": Language.ENGLISH,

    # Arabic
    "arabic": Language.ARABIC,
    "ar": Language.ARABIC,
    "ar-sa": Language.ARABIC,
    "عربي": Language.ARABIC,
    "العربية": Language.ARABIC,
}

EMERGENCY_KEYWORDS: dict[Language, list[str]] = {
    Language.ENGLISH: [
        "chest pain", "can't breathe", "cannot breathe", "difficulty breathing",
        "severe bleeding", "bleeding heavily", "unconscious", "passed out",
        "stroke", "heart attack", "not breathing", "severe pain", "overdose",
        "seizure", "choking", "suicidal", "want to die", "allergic reaction",
        "anaphylaxis", "shortness of breath", "short of breath", "fainted",
        "bleeding a lot",
    ],
    Language.ARABIC: [
        "ألم في الصدر", "لا أستطيع التنفس", "صعوبة في التنفس", "نزيف شديد",
        "فقدان الوعي", "إغماء", "سكتة دماغية", "نوبة قلبية", "توقف التنفس",
        "ألم شديد", "جرعة زائدة", "تشنج", "اختناق", "انتحار", "حساسية شديدة",
        # Saudi dialect
        "ألم في صدري", "صدري يوجعني", "ما أقدر أتنفس", "ما اقدر اتنفس", "ضيق تنفس",
        "ضيق في التنفس", "جلطة", "نزيف", "مغمى عليه", "أغمي عليه",
    ],
}


# --------------------------------------------------------------------------- #
# Deepgram STT keyterm injection (healthcare vocabulary)
# --------------------------------------------------------------------------- #

# Nova-3 supports keyterm prompting to bias recognition toward domain vocabulary.
# English list uses Nova-3 Medical's clinical vocabulary; Arabic list is a curated
# set of transliterated department/procedure/doctor-title terms since Nova-3
# General (ar-SA) does not ship a medical variant.

STT_KEYTERMS_EN: list[str] = [
    "cardiology", "endocrinology", "gastroenterology", "nephrology",
    "neurology", "obstetrics", "gynecology", "oncology", "ophthalmology",
    "orthopedics", "otolaryngology", "pediatrics", "psychiatry",
    "pulmonology", "radiology", "rheumatology", "urology", "dermatology",
    "dr", "doctor", "consultant", "specialist", "appointment", "reschedule",
    "cancellation", "medical record number", "MRN", "outpatient",
    "follow-up", "referral", "insurance", "co-pay", "national ID",
    "Iqama",
]

STT_KEYTERMS_AR: list[str] = [
    "قسم القلب", "الغدد الصماء", "الجهاز الهضمي", "الكلى", "الأعصاب",
    "النساء والولادة", "الأورام", "العيون", "العظام", "الأنف والأذن والحنجرة",
    "الأطفال", "الطب النفسي", "الجهاز التنفسي", "الأشعة", "الروماتيزم",
    "المسالك البولية", "الجلدية", "دكتور", "دكتورة", "استشاري", "أخصائي",
    "موعد", "إعادة جدولة", "إلغاء", "رقم الملف الطبي", "عيادات خارجية",
    "متابعة", "تحويلة", "تأمين", "الهوية الوطنية", "الإقامة",
]


# --------------------------------------------------------------------------- #
# Silero VAD configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class VADSettings:
    min_speech_duration: float = 0.05
    min_silence_duration: float = 0.55
    activation_threshold: float = 0.5
    sample_rate: int = 16000


VAD_SETTINGS = VADSettings()


# --------------------------------------------------------------------------- #
# LLM configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class LLMSettings:
    model: str = "gpt-4o-mini"
    temperature: float = 0.2
    max_tokens: int = 1024
    # Extended thinking is off by default for this model tier; kept explicit
    # here so the intent is auditable rather than implicit.
    thinking_enabled: bool = False


LLM_SETTINGS = LLMSettings()


# --------------------------------------------------------------------------- #
# TTS voice configuration 
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class TTSVoiceConfig:
    model: str
    voice_id: str
    language: str
    speed: float | str = 1.0


TTS_VOICES: dict[Language, TTSVoiceConfig] = {
    # Shifted to Fish Audio S2.1 Pro 
    Language.ENGLISH: TTSVoiceConfig(
        model="fishaudio/drama-3",
        voice_id=_optional_env("FISHAUDIO_VOICE_ID_EN", "933563129e564b19a115bedd57b7406a"),
        language="en",
        speed=1.0,
    ),
    Language.ARABIC: TTSVoiceConfig(
        model="fishaudio/drama-3",
        voice_id=_optional_env("FISHAUDIO_VOICE_ID_AR_SA", "5814f46c02f5486d9c72b31bd82217ba"),
        language="ar",
        speed=1.0,
    ),
}


# --------------------------------------------------------------------------- #
# C# HIS Gateway configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class HISConfig:
    base_url: str
    client_id: str
    client_secret: str
    auth_enabled: bool = False
    timeout_seconds: float = 6.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.75
    token_refresh_margin_seconds: int = 60


def load_his_config() -> HISConfig:
    """Build HIS gateway config from environment. Called lazily, not at import time,
    so unit tests can import `config` without live credentials present."""
    return HISConfig(
        base_url=_require_env("HIS_API_BASE_URL").rstrip("/"),
        client_id=_require_env("HIS_API_CLIENT_ID"),
        client_secret=_require_env("HIS_API_CLIENT_SECRET"),
        auth_enabled=os.getenv("HIS_AUTH_ENABLED", "false").lower() == "true",
        timeout_seconds=float(_optional_env("HIS_API_TIMEOUT_SECONDS", "6.0")),
        max_retries=int(_optional_env("HIS_API_MAX_RETRIES", "2")),
        retry_backoff_seconds=float(_optional_env("HIS_API_RETRY_BACKOFF_SECONDS", "0.75")),
    )


# --------------------------------------------------------------------------- #
# SMS / WhatsApp dispatch configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class NotificationConfig:
    provider: str
    api_base_url: str
    api_key: str
    sender_id: str


def load_notification_config() -> NotificationConfig:
    return NotificationConfig(
        provider=_optional_env("NOTIFICATION_PROVIDER", "unifonic"),
        api_base_url=_require_env("NOTIFICATION_API_BASE_URL"),
        api_key=_require_env("NOTIFICATION_API_KEY"),
        sender_id=_optional_env("NOTIFICATION_SENDER_ID", "HOSPITAL"),
    )


# --------------------------------------------------------------------------- #
# Global operational constants
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class OperationalLimits:
    max_id_attempts: int = 3          # invalid/unknown ID format -> handoff
    max_id_not_found: int = 2         # valid ID with no file: 1st -> keypad retry, last -> new patient
    max_dob_attempts: int = 2          # DOB mismatches -> SMS OTP challenge
    max_otp_attempts: int = 3          # OTP mismatches -> handoff
    max_nlu_failures: int = 3          # unparseable answers in a row -> handoff
    max_slot_offers: int = 2
    slot_search_days: int = 14         # how far ahead to look for open slots
    otp_length: int = int(_optional_env("OTP_LENGTH", "4"))
    slot_hold_duration_seconds: int = 120
    modification_cutoff_hours: int = 24
    pipeline_latency_budget_ms: int = 800


LIMITS = OperationalLimits()

HOSPITAL_NAME = _optional_env("HOSPITAL_NAME", "Al Jedaani Hospitals")

# PII fields that must never be written to persistent logs in plaintext.
PII_LOG_REDACT_FIELDS: tuple[str, ...] = (
    "mobile", "mobile_number", "MobileNo", "national_id", "NationalId", "id_number",
    "iqama", "mrn", "PatientMRN", "full_name", "PatientName", "otp", "otp_code",
    "dob", "date_of_birth",
)

# DTMF keypad: digit -> language at the greeting.
DTMF_LANGUAGE: dict[str, Language] = {"1": Language.ARABIC, "2": Language.ENGLISH}

# Deepgram language used before the caller picks one. "en" is the safe
# default; set to "multi" only if your Deepgram plan's multilingual model
# covers Arabic, so Arabic first-turn intents ("أبغى أحجز موعد") are heard.
GREETING_STT_LANGUAGE = _optional_env("GREETING_STT_LANGUAGE", "en")
