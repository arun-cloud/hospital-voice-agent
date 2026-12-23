"""
config.py
---------
Central configuration for the Hospital Voice AI Agent.

Contains:
  - Language / intent / escalation enums
  - System prompts (EN / AR-SA / ML / TA)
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
    MALAYALAM = "ml"
    TAMIL = "ta"


class CallIntent(str, Enum):
    BOOK = "book"
    RESCHEDULE = "reschedule"
    CANCEL = "cancel"
    UNKNOWN = "unknown"


class CallState(str, Enum):
    """FSM states, one per row of the spec's state-by-state matrix.
    Only state_machine.py moves between them; the LLM never sets a state."""
    GREETING = "GREETING"
    CHECK_PATIENT_STATUS = "CHECK_PATIENT_STATUS"
    COLLECT_IDENTIFIER = "COLLECT_IDENTIFIER"
    VERIFY_IDENTITY = "VERIFY_IDENTITY"
    NEW_PATIENT_CONSENT = "NEW_PATIENT_CONSENT"
    NEW_PATIENT_DETAILS = "NEW_PATIENT_DETAILS"
    SMS_OTP_CHALLENGE = "SMS_OTP_CHALLENGE"
    NARROW_CLINICAL_NEED = "NARROW_CLINICAL_NEED"
    SAFETY_CHECK = "SAFETY_CHECK"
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
    WHATSAPP_CONSENT = "WHATSAPP_CONSENT"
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
    MOBILE_VALIDATION_FAILED = "mobile_validation_failed"
    OTP_FAILED = "otp_failed"
    REGISTRATION_MISMATCH = "registration_mismatch"
    NLU_RETRIES_EXHAUSTED = "nlu_retries_exhausted"
    CUTOFF_WINDOW = "within_24h_cutoff"
    CONSENT_DECLINED = "pdpl_consent_declined"
    NO_SLOTS = "no_slots_available"
    HIS_API_UNAVAILABLE = "his_api_unavailable"
    UNHANDLED_EXCEPTION = "unhandled_exception"


# --------------------------------------------------------------------------- #
# System prompts
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT_EN = """You are the automated appointment assistant for {hospital_name}.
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

SYSTEM_PROMPT_AR = """أنتِ المساعدة الآلية لحجز المواعيد في {hospital_name}.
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


def _english_prompt_for(language: str) -> str:
    """The English prompt for a caller who speaks another language."""
    return SYSTEM_PROMPT_EN.replace("Always reply in English.", (
        f"Always reply in simple, polite, everyday spoken {language}, in {language} script. Examples in\n"
        f"English or Arabic below show the meaning only: say them in {language}. Say names of people,\n"
        "doctors and clinics exactly as given, in English letters. Pass names, reasons and symptoms to\n"
        "tools in English letters and words, and dates and numbers in ASCII digits."
    ))


SYSTEM_PROMPT_ML = _english_prompt_for("Malayalam")
SYSTEM_PROMPT_TA = _english_prompt_for("Tamil")

SYSTEM_PROMPTS: dict[Language, str] = {
    Language.ENGLISH: SYSTEM_PROMPT_EN,
    Language.ARABIC: SYSTEM_PROMPT_AR,
    Language.MALAYALAM: SYSTEM_PROMPT_ML,
    Language.TAMIL: SYSTEM_PROMPT_TA,
}

# Fixed bilingual greeting, spoken verbatim (not LLM-generated) at call start.
BILINGUAL_GREETING = (
    "السلام عليكم، حياك الله في {hospital_name_ar}. كيف أقدر أخدمك؟ "
    "Hi, thanks for calling {hospital_name}. How can I help?"
)

GREETING_INSTRUCTIONS = """You are the appointment assistant for {hospital_name}. Do not give yourself a personal name.
The caller has just heard a short greeting in Arabic and English asking how you can help.
There is no language menu: the language is whichever one the caller answers in.
Call select_language_and_intent as soon as you know the language. If they also said what they
want (book / reschedule / cancel an appointment), pass the intent too. If they spoke Arabic,
the language is Arabic; if English, English; if Malayalam, Malayalam; if Tamil, Tamil. If they only
name a language ("Malayalam", "Tamil please"), that is their language. Reply in the caller's language.
If the caller describes an emergency, call trigger_emergency_escalation.
"""

# Per-state directives appended to the system prompt. They are written in
# English for all languages (the business flow must not diverge); the
# language-specific system prompt makes the model speak the caller's language.
STATE_GUIDANCE: dict["CallState", str] = {
    CallState.GREETING: (
        "Language is set. Ask what they need today: book a new appointment, reschedule, or "
        "cancel. Then call select_language_and_intent with the same language and the intent."
    ),
    CallState.CHECK_PATIENT_STATUS: (
        "Ask ONE question per turn and wait for the answer. First: 'Of course, I can help you "
        "with that. Is the appointment for you, or for someone else, like a family member?' "
        "Then: 'Have you visited us before?' (if it is for someone else, ask whether the patient "
        "has visited before). Call submit_patient_status after EACH answer with what you know "
        "so far; the tool tells you what is still missing."
    ),
    CallState.COLLECT_IDENTIFIER: (
        "Ask for the patient's 10-digit National ID, Iqama or Border number. They can say it or "
        "type it on the keypad. Pass only the digits, exactly as heard, to submit_identifier. Callers "
        "often add words like 'my Iqama number is', which speech-to-text may mishear (e.g. 'Gamma'): "
        "ignore those words and never call report_unclear_input when they said digits. If at any "
        "point they say this is their first visit or they are a new patient, call "
        "declare_new_patient (new patients still need their ID to open a file)."
    ),
    CallState.VERIFY_IDENTITY: (
        "Ask naturally for the patient's date of birth to confirm identity, e.g. 'Could you tell "
        "me your date of birth, please?'. Never tell the caller a format and never say "
        "'YYYY-MM-DD'; they can say it any way they like. Convert it yourself to YYYY-MM-DD "
        "(Gregorian; if they give a Hijri date, ask for the Gregorian date) and call verify_dob. "
        "Do not mention any appointment or visit before this succeeds."
    ),
    CallState.NEW_PATIENT_CONSENT: (
        "First say: 'Welcome, we're glad you chose us. I'll open a new file for you, which only "
        "takes a minute.' Then, in the same turn, ask for verbal consent, under the Saudi Personal "
        "Data Protection Law, to create a medical file using the patient's name, date of birth, ID "
        "number and mobile number. Call submit_pdpl_consent with their answer."
    ),
    CallState.NEW_PATIENT_DETAILS: (
        "Ask ONE question per turn, in this order: full name, date of birth, ID number, mobile. "
        "Ask only for the item named in 'Next' below. As soon as you hear an answer, call "
        "submit_new_patient_details with that item and its value, then say the read-back the tool gives "
        "you. Never tell the caller a format unless the tool tells you to. Convert the date yourself "
        "to YYYY-MM-DD (Gregorian). Pass the ID and mobile digits exactly as heard: never add, drop "
        "or fix a digit (ignore words around them, even misheard ones like 'Gamma'). After the "
        "mobile read-back, if the caller says no or that they will repeat it, call the tool with "
        "item mobile_confirmed and value no; if they said a new number, send that with item mobile instead. "
        "If they correct an item, call the tool again with the corrected value."
    ),
    CallState.SMS_OTP_CHALLENGE: (
        "A {otp_length}-digit code was sent by SMS to the registered mobile. Ask the caller to "
        "read it out or type it, then call verify_otp_code. Never repeat the code back."
    ),
    CallState.NARROW_CLINICAL_NEED: (
        "Find out which clinic the patient needs. If a recent visit is listed below, first offer "
        "a follow-up with the same doctor and clinic. Otherwise ask one short question: 'What would "
        "you like to see the doctor about?' / 'وش السبب اللي تبغى تشوف الدكتور عشانه؟'. Choose the ONE "
        "clinic from the list below that fits, check it with the caller ('That would be our "
        "Dermatology clinic, is that right?'), then call select_clinical_need. Always pass symptoms "
        "if they described a problem, and doctor_name if they asked for a doctor. If they already "
        "said the reason or the clinic, do not ask for it again. Do not read out the whole list or "
        "the IDs. No medical advice."
    ),
    CallState.SAFETY_CHECK: (
        "Ask exactly one question, in the caller's language: 'Do you have any trouble breathing, "
        "chest pain, or anything that feels severe right now?' Then call submit_safety_answer "
        "with severe=true or false. No medical advice."
    ),
    CallState.FETCH_SLOTS: (
        "Offer only the options listed below, in one sentence, each with the doctor's name, day, date "
        "and time, then ask which one they prefer, e.g. 'I have Dr. Ahmed on Sunday at 5 PM, or "
        "Dr. Sara on Monday at 6:30 PM. Which one do you prefer?' / 'عندي دكتور أحمد يوم الأحد الساعة "
        "خمسة العصر، أو دكتورة سارة يوم الاثنين الساعة ستة ونص المغرب. أي موعد يناسبك؟'. Never say "
        "'option 1' or 'slot'. When they pick one, call select_slot with its number. If none suit, "
        "ask which day or time is better and call request_other_slots. If they ask for a certain "
        "doctor, call request_other_slots with doctor_name."
    ),
    CallState.CONFIRM_BOOKING: (
        "The time is held for two minutes but is NOT booked yet. Read back ALL the details below in "
        "one or two short sentences: the patient's name, doctor, clinic, day, date and time, and how "
        "they will pay. Use the payment mode given below, not the one in the example. Then ask for a "
        "clear yes or no, e.g. 'So that's an appointment for Ahmed "
        "Al-Harbi with Dr. Sara in Dermatology, on Sunday 13 December at 5 PM, and you'll pay at the "
        "hospital. Shall I book it?' / 'يعني الموعد باسم أحمد الحربي مع الدكتورة سارة في عيادة الجلدية، "
        "يوم الأحد ١٣ ديسمبر الساعة خمسة العصر، والدفع في المستشفى. أأكد الحجز؟'. Call confirm_action "
        "with their answer. Never say it is booked before that."
    ),
    CallState.FETCH_UPCOMING_APPOINTMENTS: (
        "Read the upcoming appointments listed below (doctor, clinic, date, time) and ask which one they "
        "mean. Call select_upcoming_appointment with its number."
    ),
    CallState.GATHER_RESCHEDULE_PREFERENCE: (
        "If you have not yet said which appointment is being moved, say it first (doctor, day and "
        "time, from below). Ask which day or time of day they would prefer for the new appointment, then call "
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
    CallState.WHATSAPP_CONSENT: (
        "Tell the caller the result in the note above, then ask ONE yes/no question: whether we may "
        "send the confirmation and a reminder before the visit by WhatsApp to the mobile number on "
        "the patient's file, e.g. 'Your appointment is booked. May I send the confirmation and a "
        "reminder to your WhatsApp?' / 'تم حجز موعدك. تسمح لي أرسل لك التأكيد وتذكير بالموعد على "
        "الواتساب؟'. Then call submit_whatsapp_consent with their answer. Never say that a message "
        "was sent before the tool says so."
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

    # Malayalam
    "malayalam": Language.MALAYALAM,
    "ml": Language.MALAYALAM,
    "ml-in": Language.MALAYALAM,
    "മലയാളം": Language.MALAYALAM,

    # Tamil
    "tamil": Language.TAMIL,
    "ta": Language.TAMIL,
    "ta-in": Language.TAMIL,
    "தமிழ்": Language.TAMIL,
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
    # Malayalam and Tamil: word starts, because the endings change with the sentence.
    Language.MALAYALAM: [
        "നെഞ്ചുവേദന", "നെഞ്ചു വേദന", "നെഞ്ച് വേദന", "നെഞ്ചിൽ വേദന", "നെഞ്ചിന് വേദന", "ശ്വാസതടസ", "ശ്വാസ തടസ",
        "ശ്വാസം മുട്ട", "ശ്വാസംമുട്ട", "ശ്വാസം കിട്ട", "ശ്വാസം എടുക്കാൻ", "ശ്വാസമെടുക്കാൻ", "ശ്വസിക്കാൻ", "രക്തസ്രാവ",
        "രക്തം വാർ", "ചോര വാർ", "ബോധം പോ", "ബോധം കെട്ട", "ബോധംകെട്ട", "ബോധമില്ല", "ബോധം ഇല്ല", "അബോധ",
        "പക്ഷാഘാത", "സ്ട്രോക്ക്", "ഹൃദയാഘാത", "ഹാർട്ട് അറ്റാക്ക്", "അപസ്മാര", "കഠിനമായ വേദന", "കടുത്ത വേദന",
        "സഹിക്കാൻ പറ്റാത്ത വേദന", "ഓവർഡോസ്", "വിഷം കഴിച്ച", "ആത്മഹത്യ", "മരിക്കാൻ തോന്ന", "കടുത്ത അലർജി",
        "തൊണ്ടയിൽ കുടുങ്ങ",
    ],
    Language.TAMIL: [
        "நெஞ்சு வலி", "நெஞ்சுவலி", "நெஞ்சில் வலி", "மார்பு வலி", "மார்புவலி", "மார்பில் வலி", "மூச்சு திணற",
        "மூச்சுத் திணற", "மூச்சுத்திணற", "மூச்சு முட்ட", "மூச்சு வரல", "மூச்சு அடைக்க", "மூச்சு விட முடிய",
        "மூச்சு விட கஷ்ட", "மூச்சு விட சிரம", "மூச்சுவிட", "சுவாசிக்க", "இரத்தப்போக்கு", "ரத்தப்போக்கு", "ரத்தப் போக்கு",
        "ரத்தம் நிறைய", "மயங்கி விழு", "மயங்கிவிட்ட", "மயங்கி விட்ட", "மயக்கம் போட்ட", "சுயநினைவு", "நினைவு இல்ல",
        "நினைவிழ", "பக்கவாத", "ஸ்ட்ரோக்", "மாரடைப்பு", "ஹார்ட் அட்டாக்", "வலிப்பு", "கடுமையான வலி",
        "தாங்க முடியாத வலி", "ஓவர்டோஸ்", "விஷம் குடி", "தற்கொலை", "சாகணும்", "கடுமையான ஒவ்வாமை",
        "கடுமையான அலர்ஜி", "தொண்டையில் சிக்க",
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

STT_KEYTERMS_ML: list[str] = [
    "അപ്പോയിന്റ്മെന്റ്", "ഡോക്ടർ", "ക്ലിനിക്ക്", "ഇഖാമ", "നാഷണൽ ഐഡി", "ഇൻഷുറൻസ്", "മൊബൈൽ നമ്പർ",
    "കാർഡിയോളജി", "ഡെർമറ്റോളജി", "ഗൈനക്കോളജി", "ഓർത്തോപീഡിക്സ്", "പീഡിയാട്രിക്സ്", "ഇ എൻ ടി",
]

STT_KEYTERMS_TA: list[str] = [
    "அப்பாயிண்ட்மெண்ட்", "டாக்டர்", "கிளினிக்", "இக்காமா", "நேஷனல் ஐடி", "இன்சூரன்ஸ்", "மொபைல் நம்பர்",
    "கார்டியாலஜி", "டெர்மட்டாலஜி", "கைனகாலஜி", "ஆர்த்தோபெடிக்ஸ்", "பீடியாட்ரிக்ஸ்", "இ என் டி",
]

# For the greeting, before the language is known. Deepgram refuses the connection (HTTP 400) above
# 500 tokens for all keyterms together, so this holds only what callers say in the first answer.
STT_KEYTERMS_GREETING: list[str] = [
    "Malayalam", "Tamil",
    "appointment", "reschedule", "cancellation", "doctor", "follow-up",
    "cardiology", "neurology", "gynecology", "ophthalmology", "orthopedics", "pediatrics", "dermatology",
    "موعد", "إعادة جدولة", "إلغاء", "دكتور", "دكتورة", "متابعة",
    "قسم القلب", "الأعصاب", "النساء والولادة", "العيون", "العظام", "الأطفال", "الجلدية",
]


@dataclass(frozen=True)
class STTLanguageConfig:
    model: str
    language: str
    keyterms: list[str]


# Speech-to-text once the caller's language is known: Deepgram, or Sarvam AI ("sarvam/...").
STT_LANGUAGES: dict[Language, STTLanguageConfig] = {
    Language.ENGLISH: STTLanguageConfig("nova-3-medical", "en", STT_KEYTERMS_EN),
    Language.ARABIC: STTLanguageConfig("nova-3", "ar-SA", STT_KEYTERMS_AR),
    Language.MALAYALAM: STTLanguageConfig("sarvam/saaras:v4", "ml-IN", STT_KEYTERMS_ML),
    Language.TAMIL: STTLanguageConfig("sarvam/saaras:v4", "ta-IN", STT_KEYTERMS_TA),
}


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


def english_arabic_voices(provider: str) -> dict[Language, TTSVoiceConfig]:
    """The English and Arabic voices of one provider: "cartesia" or "fishaudio"."""
    if provider == "cartesia":
        model = "cartesia/sonic-3.6"
        english = _optional_env("CARTESIA_VOICE_ID_EN", "9626c31c-bec5-4cca-baa8-f8ba9e84c8bc")
        arabic = _optional_env("CARTESIA_VOICE_ID_AR_SA", "64a941ac-07ac-462c-a81c-008e353dd83e")
    elif provider == "fishaudio":
        model = "fishaudio/drama-3"
        english = _optional_env("FISHAUDIO_VOICE_ID_EN", "933563129e564b19a115bedd57b7406a")
        arabic = _optional_env("FISHAUDIO_VOICE_ID_AR_SA", "5814f46c02f5486d9c72b31bd82217ba")
    else:
        raise ValueError(f"TTS_PROVIDER must be 'cartesia' or 'fishaudio', not {provider!r}")
    return {
        Language.ENGLISH: TTSVoiceConfig(model=model, voice_id=english, language="en"),
        Language.ARABIC: TTSVoiceConfig(model=model, voice_id=arabic, language="ar"),
    }


TTS_VOICES: dict[Language, TTSVoiceConfig] = {
    **english_arabic_voices(_optional_env("TTS_PROVIDER", "cartesia").strip().lower()),
    # Malayalam and Tamil: Sarvam AI (needs SARVAM_API_KEY). Its newer bulbul:v4-flash has no
    # Malayalam voice, so both use v3, with the female voice Sarvam recommends for each language.
    Language.MALAYALAM: TTSVoiceConfig(
        model="sarvam/bulbul:v3",
        voice_id=_optional_env("SARVAM_VOICE_ML", "pooja"),
        language="ml-IN",
    ),
    Language.TAMIL: TTSVoiceConfig(
        model="sarvam/bulbul:v3",
        voice_id=_optional_env("SARVAM_VOICE_TA", "ishita"),
        language="ta-IN",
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


# WhatsApp messages go through the HIS Gateway, which holds the provider login and
# sends the reminders. Keep this off until the gateway can send them: while it is
# off the caller is not asked about WhatsApp.
WHATSAPP_ENABLED = _optional_env("WHATSAPP_ENABLED", "false").strip().lower() == "true"


# --------------------------------------------------------------------------- #
# Global operational constants
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class OperationalLimits:
    max_id_attempts: int = 3          # invalid/unknown ID format -> handoff
    max_id_not_found: int = 2         # valid ID with no file: 1st -> keypad retry, last -> new patient
    max_mobile_attempts: int = 3      # bad/rejected new-patient mobiles: 2nd -> keypad, 3rd -> handoff
    max_dob_attempts: int = 2          # DOB mismatches -> SMS OTP challenge
    max_otp_attempts: int = 3          # OTP mismatches -> handoff
    max_nlu_failures: int = 3          # unparseable answers in a row -> handoff
    max_slot_offers: int = 2
    slot_search_days: int = 14         # how far ahead to look for open slots
    slot_search_concurrency: int = 10  # doctors checked at the same time (protects the HIS database)
    slot_search_budget_seconds: float = 10.0  # longest the caller waits for one slot search
    slot_search_filler_delay_seconds: float = 1.5  # silence before "one moment, please"
    digit_pause_seconds: float = 1.5   # silence after half a number before it is taken as it is
    otp_length: int = int(_optional_env("OTP_LENGTH", "4"))
    slot_hold_duration_seconds: int = 120
    whatsapp_timeout_seconds: float = 5.0  # longest the caller waits for a WhatsApp message to go out
    modification_cutoff_hours: int = 24
    pipeline_latency_budget_ms: int = 800


LIMITS = OperationalLimits()

HOSPITAL_NAME = _optional_env("HOSPITAL_NAME", "Al Jedaani Hospitals")
HOSPITAL_NAME_AR = _optional_env("HOSPITAL_NAME_AR", "مستشفيات الجدعاني")

# PII fields that must never be written to persistent logs in plaintext.
PII_LOG_REDACT_FIELDS: tuple[str, ...] = (
    "mobile", "mobile_number", "MobileNo", "national_id", "NationalId", "id_number",
    "iqama", "mrn", "PatientMRN", "full_name", "PatientName", "otp", "otp_code",
    "dob", "date_of_birth",
)

# Spoken only when a slot search keeps the caller waiting.
SLOT_SEARCH_FILLER: dict[Language, str] = {
    Language.ENGLISH: "One moment please, I'm checking the available times.",
    Language.ARABIC: "لحظة من فضلك، أشيّك لك على المواعيد المتاحة.",
    Language.MALAYALAM: "ഒരു നിമിഷം, ഒഴിവുള്ള സമയങ്ങൾ നോക്കുകയാണ്.",
    Language.TAMIL: "ஒரு நிமிடம், காலியான நேரங்களைப் பார்க்கிறேன்.",
}

# DTMF keypad: digit -> language at the greeting.
DTMF_LANGUAGE: dict[str, Language] = {
    "1": Language.ARABIC, "2": Language.ENGLISH, "3": Language.MALAYALAM, "4": Language.TAMIL,
}

# Deepgram language used before the caller picks one. "en" is the safe
# default; set to "multi" only if your Deepgram plan's multilingual model
# covers Arabic, so Arabic first-turn intents ("أبغى أحجز موعد") are heard.
# "multi" lets the first answer be in Arabic, English or Tamil (no language menu).
# It does not cover Malayalam: those callers say "Malayalam" or press 3.
GREETING_STT_LANGUAGE = _optional_env("GREETING_STT_LANGUAGE", "multi")
