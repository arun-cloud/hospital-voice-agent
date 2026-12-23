import pytest

from config import LIMITS, CallIntent, CallState, Language, PaymentMode
from escalation import EscalationEngine
from phrases import phrase
from state_machine import HospitalFSM, match_doctors, new_call_context, speak_dob, speak_time, spoken_yes_no
from fakes import NOW, FakeGateway, at, make_valid_id

pytestmark = pytest.mark.asyncio

NID = make_valid_id("1")
MOBILE = "0551234567"


class RecordingEscalation(EscalationEngine):
    def __init__(self):
        super().__init__()
        self.events = []

    async def log_event(self, session_id, signal):
        self.events.append(signal.reason.value)


def build(whatsapp=False, **patient_overrides):
    gw = FakeGateway()
    patient = {
        "patient_id": "P1", "mrn": "MRN1", "full_name": "Test Patient",
        "mobile": MOBILE, "date_of_birth": "1990-04-12", "id_type": "national_id",
    }
    patient.update(patient_overrides)
    gw.patients[NID] = patient
    esc = RecordingEscalation()
    fsm = HospitalFSM(gw, esc, now_fn=lambda: NOW, whatsapp_enabled=whatsapp)
    return fsm, gw, esc


async def start(fsm, intent="book", caller=None):
    ctx = new_call_context("s1", caller_number=caller)
    r = await fsm.handle_turn(ctx, "select_language_and_intent", language="en", intent=intent)
    if intent == "book":
        assert r.ctx.state == CallState.CHECK_PATIENT_STATUS
        r = await fsm.handle_turn(r.ctx, "submit_patient_status", for_self=True, visited_before=True)
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER
    return r.ctx


async def submit_unknown_id(fsm, ctx, new_id):
    """An ID with no file: 1st miss asks for the keypad, 2nd (typed) miss moves on."""
    r = await fsm.handle_turn(ctx, "submit_identifier", id_number=new_id)
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and "keypad" in r.say
    return await fsm.handle_dtmf(r.ctx, new_id)


async def verified(fsm, intent="book", caller=None):
    ctx = await start(fsm, intent, caller)
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    return (await fsm.handle_turn(ctx, "verify_dob", date_of_birth="1990-04-12")).ctx


# --------------------------------------------------------------- greeting

async def test_language_only_then_intent():
    fsm, _, _ = build()
    ctx = new_call_context("s1")
    r = await fsm.handle_turn(ctx, "select_language_and_intent", language="ar")
    assert r.ctx.state == CallState.GREETING and r.ctx.language == Language.ARABIC
    r = await fsm.handle_turn(r.ctx, "select_language_and_intent", language="en", intent="cancel")
    # Language stays locked to Arabic.
    assert r.ctx.language == Language.ARABIC
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and r.ctx.intent == CallIntent.CANCEL


async def test_dtmf_language_selection():
    fsm, _, _ = build()
    r = await fsm.handle_dtmf(new_call_context("s1"), "1")
    assert r.ctx.language == Language.ARABIC


async def test_tools_are_gated_by_state():
    fsm, _, _ = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "select_slot", option=1)
    assert not r.accepted and r.ctx.state == CallState.COLLECT_IDENTIFIER


# --------------------------------------------------------------- identity

BAD_CHECKSUM = "2383823833"


async def test_invalid_id_length_three_times_hands_off():
    fsm, gw, esc = build()
    ctx = await start(fsm)
    for _ in range(LIMITS.max_id_attempts):
        ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number="12345")).ctx
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF
    assert esc.events == ["id_validation_failed"]
    assert not any(c[0] == "lookup" for c in gw.calls), "invalid IDs must never hit the HIS"


async def test_checksum_failure_asks_keypad_then_keypad_failure_hands_off():
    fsm, gw, esc = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "submit_identifier", id_number=BAD_CHECKSUM)
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and "keypad" in r.say
    assert "2 3 8" not in r.say, "a checksum failure must not invite a 'that's correct' read-back"
    r = await fsm.handle_dtmf(r.ctx, BAD_CHECKSUM)
    assert r.ctx.state == CallState.HUMAN_RECEPTION_HANDOFF and "receptionist" in r.say
    assert len(esc.events) == 1
    assert not any(c[0] == "lookup" for c in gw.calls)


async def test_checksum_failure_then_valid_keypad_id_verifies():
    fsm, _, esc = build()
    ctx = await start(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=BAD_CHECKSUM)).ctx
    ctx = (await fsm.handle_dtmf(ctx, NID)).ctx
    assert ctx.state == CallState.VERIFY_IDENTITY and not ctx.id_rejected
    assert esc.events == []


async def test_caller_insists_rejected_id_is_correct_never_loops():
    fsm, _, esc = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "submit_identifier", id_number=BAD_CHECKSUM)
    assert "confirm_rejected_id" in r.say
    r = await fsm.handle_turn(r.ctx, "confirm_rejected_id")
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and "keypad" in r.say and r.ctx.nlu_failures == 0
    r = await fsm.handle_turn(r.ctx, "confirm_rejected_id")
    assert r.ctx.state == CallState.HUMAN_RECEPTION_HANDOFF and len(esc.events) == 1


async def test_confirm_rejected_id_without_a_rejection_is_unclear():
    fsm, _, _ = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "confirm_rejected_id")
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and r.ctx.nlu_failures == 1


async def test_unclear_answer_with_id_digits_is_used_as_the_id():
    fsm, _, _ = build()
    ctx = await start(fsm)
    spoken = "My Gamma number is " + " ".join(NID)
    r = await fsm.handle_turn(ctx, "report_unclear_input", transcript=spoken)
    assert r.ctx.state == CallState.VERIFY_IDENTITY and r.ctx.nlu_failures == 0


async def test_unclear_answer_without_id_digits_still_counts():
    fsm, _, _ = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "report_unclear_input", transcript="my Gamma number is")
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and r.ctx.nlu_failures == 1


async def test_existing_patient_id_with_words_around_it():
    fsm, _, _ = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "submit_identifier", id_number=f"my ID number is {NID}")
    assert r.ctx.state == CallState.VERIFY_IDENTITY


async def test_dob_required_even_when_caller_id_matches():
    fsm, _, _ = build()
    ctx = await start(fsm, caller="+966551234567")
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    assert ctx.ani_matches_file is True
    assert ctx.state == CallState.VERIFY_IDENTITY and not ctx.is_verified
    # No appointment data may be fetched before DOB.
    assert ctx.upcoming == ()


async def test_two_dob_failures_trigger_otp_then_three_otp_failures_hand_off():
    fsm, gw, esc = build()
    ctx = await start(fsm, intent="cancel")
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    ctx = (await fsm.handle_turn(ctx, "verify_dob", date_of_birth="1991-01-01")).ctx
    assert ctx.state == CallState.VERIFY_IDENTITY
    ctx = (await fsm.handle_turn(ctx, "verify_dob", date_of_birth="1991-01-02")).ctx
    assert ctx.state == CallState.SMS_OTP_CHALLENGE
    assert ("send_otp", MOBILE) in gw.calls
    for _ in range(LIMITS.max_otp_attempts):
        ctx = (await fsm.handle_turn(ctx, "verify_otp_code", code="9999")).ctx
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF
    assert esc.events[-1] == "otp_failed"


async def test_otp_success_after_dob_failures_verifies():
    fsm, gw, _ = build()
    gw.upcoming = [{"appointment_id": "55", "doctor_id": "7", "doctor_name": "Dr. Sami",
                    "department_id": "10", "department_name": "Cardiology", "start_time": at(72)}]
    ctx = await start(fsm, intent="cancel")
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    for d in ("1991-01-01", "1991-01-02"):
        ctx = (await fsm.handle_turn(ctx, "verify_dob", date_of_birth=d)).ctx
    ctx = (await fsm.handle_turn(ctx, "verify_otp_code", code="١٢٣٤")).ctx
    assert ctx.is_verified
    assert ctx.state == CallState.CAPTURE_CANCELLATION_REASON


# --------------------------------------------------------------- new patient

async def test_new_patient_onboarding():
    fsm, gw, _ = build()
    new_id = make_valid_id("2")
    ctx = await start(fsm)
    r = await submit_unknown_id(fsm, ctx, new_id)
    assert r.ctx.state == CallState.NEW_PATIENT_CONSENT and "no matching record" in r.say
    ctx = r.ctx
    ctx = (await fsm.handle_turn(ctx, "submit_pdpl_consent", consented=True)).ctx
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", full_name="Noura Ali")
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "date of birth" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", date_of_birth="1995-02-03")
    # ID is already known from the lookup, so it is not asked again.
    assert "Next: ask only for a Saudi mobile" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile="+966501112222")
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "0 5 0, 1 1 1, 2 2 2 2" in r.say
    ctx = (await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile_confirmed=True)).ctx
    assert ctx.state == CallState.SMS_OTP_CHALLENGE
    ctx = (await fsm.handle_turn(ctx, "verify_otp_code", code="1234")).ctx
    created = [c[1] for c in gw.calls if c[0] == "create_patient"][0]
    assert created["mobile"] == "0501112222" and created["pdpl_consent"] is True
    assert ctx.mrn == "MRN-NEW" and ctx.is_verified
    assert ctx.state == CallState.NARROW_CLINICAL_NEED


async def _at_status(fsm, **kw):
    ctx = new_call_context("s1")
    r = await fsm.handle_turn(ctx, "select_language_and_intent", language="en", intent="book", **kw)
    assert r.ctx.state == CallState.CHECK_PATIENT_STATUS
    return r.ctx


async def test_book_asks_for_whom_then_visited_before():
    fsm, _, _ = build()
    ctx = await _at_status(fsm)
    text = fsm.describe(ctx)
    assert "for you, or for someone else" in text and "visited us before" in text
    assert "submit_patient_status" in text and "submit_identifier" not in text
    r = await fsm.handle_turn(ctx, "submit_patient_status", for_self=True)
    assert r.ctx.state == CallState.CHECK_PATIENT_STATUS and "visited us before" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_patient_status", visited_before=True)
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and not r.ctx.declared_new_patient


async def test_status_answers_in_either_order():
    fsm, _, _ = build()
    ctx = await _at_status(fsm)
    r = await fsm.handle_turn(ctx, "submit_patient_status", visited_before=True)
    assert r.ctx.state == CallState.CHECK_PATIENT_STATUS and "someone else" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_patient_status", for_self=True)
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER


async def test_first_visit_marks_new_patient():
    fsm, _, _ = build()
    ctx = await _at_status(fsm)
    r = await fsm.handle_turn(ctx, "submit_patient_status", for_self=True, visited_before=False)
    # First visit goes straight to opening a file; the ID is asked later.
    assert r.ctx.state == CallState.NEW_PATIENT_CONSENT and r.ctx.declared_new_patient
    assert "Welcome, we're glad you chose us" in r.say


async def test_booking_for_someone_else_asks_for_patient_details():
    fsm, _, _ = build()
    ctx = await _at_status(fsm)
    r = await fsm.handle_turn(ctx, "submit_patient_status", for_self=False)
    assert "Has the patient visited" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_patient_status", visited_before=True)
    assert r.ctx.booking_for_self is False
    assert "SOMEONE ELSE" in fsm.describe(r.ctx)
    ctx = (await fsm.handle_turn(r.ctx, "submit_identifier", id_number=NID)).ctx
    assert ctx.state == CallState.VERIFY_IDENTITY and "SOMEONE ELSE" in fsm.describe(ctx)


async def test_empty_status_counts_as_unclear():
    fsm, _, _ = build()
    ctx = await _at_status(fsm)
    r = await fsm.handle_turn(ctx, "submit_patient_status")
    assert r.ctx.state == CallState.CHECK_PATIENT_STATUS and r.ctx.nlu_failures == 1


async def test_reschedule_and_cancel_skip_status_question():
    fsm, _, _ = build()
    for intent in ("reschedule", "cancel"):
        r = await fsm.handle_turn(new_call_context("s1"), "select_language_and_intent", language="en", intent=intent)
        assert r.ctx.state == CallState.COLLECT_IDENTIFIER


async def test_declared_new_patient_skips_keypad_recheck():
    fsm, _, _ = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "declare_new_patient")
    # Booking: "I'm a new patient" at the ID step switches to the new-file path.
    assert r.ctx.state == CallState.NEW_PATIENT_CONSENT and r.ctx.declared_new_patient


async def test_declared_new_patient_on_cancel_skips_keypad_recheck():
    fsm, _, _ = build()
    ctx = await start(fsm, intent="cancel")
    r = await fsm.handle_turn(ctx, "declare_new_patient")
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER and r.ctx.declared_new_patient
    assert "NEW patient" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_identifier", id_number=make_valid_id("2"))
    assert r.ctx.state == CallState.CLOSING and "keypad" not in r.say


async def test_new_patient_flag_at_greeting():
    fsm, _, _ = build()
    ctx = new_call_context("s1")
    ctx = (await fsm.handle_turn(
        ctx, "select_language_and_intent", language="en", intent="book", new_patient=True
    )).ctx
    # Already said first visit: only "for whom?" is still asked.
    assert ctx.state == CallState.CHECK_PATIENT_STATUS and ctx.declared_new_patient
    assert "do not ask again whether they visited before" in fsm.describe(ctx)
    ctx = (await fsm.handle_turn(ctx, "submit_patient_status", for_self=True)).ctx
    assert ctx.state == CallState.NEW_PATIENT_CONSENT


async def test_declared_new_patient_with_existing_file_verifies_normally():
    fsm, _, _ = build()
    ctx = await start(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "declare_new_patient")).ctx
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    assert ctx.state == CallState.VERIFY_IDENTITY and not ctx.declared_new_patient


# --------------------------------------------------------------- new patient: name, DOB, ID, mobile

async def _new_patient_details(fsm, for_self=True):
    ctx = await _at_status(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_patient_status", for_self=for_self, visited_before=False)).ctx
    r = await fsm.handle_turn(ctx, "submit_pdpl_consent", consented=True)
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS
    assert "Next: ask only for the patient's full name" in r.say
    return r.ctx


async def test_new_patient_asks_name_dob_id_mobile_in_order():
    fsm, gw, _ = build()
    new_id = make_valid_id("2")
    ctx = await _new_patient_details(fsm)
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", full_name="  John   Doe ")
    assert "Read the name back" in r.say and "John Doe" in r.say and "spell" in r.say
    assert "Next: ask only for the patient's date of birth" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", date_of_birth="1984-01-01")
    assert "the first of January, nineteen eighty-four" in r.say and "1984-01-01" not in r.say
    assert "Next: ask only for the patient's 10-digit" in r.say
    assert fsm.expected_dtmf_length(r.ctx) == 10
    r = await fsm.handle_dtmf(r.ctx, new_id)  # typed on the keypad
    assert r.ctx.id_number == new_id and r.ctx.patient_found is False
    assert "Next: ask only for a Saudi mobile" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile="0501112222")
    assert "Ask if it is correct" in r.say
    assert not any(c[0] == "send_otp" for c in gw.calls)  # no SMS before the read-back
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile_confirmed=True)
    assert r.ctx.state == CallState.SMS_OTP_CHALLENGE and ("send_otp", "0501112222") in gw.calls
    ctx = (await fsm.handle_turn(r.ctx, "verify_otp_code", code="1234")).ctx
    created = [c[1] for c in gw.calls if c[0] == "create_patient"][0]
    assert created == {
        "full_name": "John Doe", "date_of_birth": "1984-01-01", "mobile": "0501112222",
        "national_id": new_id, "id_type": ctx.id_type, "pdpl_consent": True,
    }
    assert ctx.is_verified and ctx.state == CallState.NARROW_CLINICAL_NEED


async def test_new_patient_mobile_must_be_read_back_before_sms():
    fsm, gw, _ = build()
    ctx = await _new_patient_details(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", full_name="John Doe")).ctx
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", date_of_birth="1984-01-01")).ctx
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", id_number=make_valid_id("2"))).ctx
    # A confirmation sent together with a new number does not count: it was not read back yet.
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="0501112222", mobile_confirmed=True)
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "mobile_confirmed" not in r.ctx.new_patient
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile_confirmed=False)
    assert "say the mobile number again" in r.say and "mobile" not in r.ctx.new_patient
    assert not any(c[0] == "send_otp" for c in gw.calls)


# --------------------------------------------------------------- new patient: mobile step (live call 2c087038)

NEW_ID = make_valid_id("2")
# What the model resent on every mobile turn in the live call.
RESENT = {"full_name": "John Doe", "date_of_birth": "1984-01-01", "id_number": NEW_ID}


async def _at_mobile(fsm):
    ctx = await _new_patient_details(fsm)
    for field, value in RESENT.items():
        ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", **{field: value})).ctx
    assert fsm._next_new_patient_field(ctx) == "mobile"
    return ctx


async def test_mobile_is_taken_from_the_transcript_not_the_model():
    fsm, gw, _ = build()
    ctx = await _at_mobile(fsm)
    lookups = sum(c[0] == "lookup" for c in gw.calls)
    # 11 digits were spoken; the model silently dropped one and claimed a confirmation.
    r = await fsm.handle_turn(
        ctx, "submit_new_patient_details", **RESENT, mobile="0547681436", mobile_confirmed=True,
        transcript="Zero five four seven six eight one four three six four.",
    )
    assert "a Saudi mobile is 10 digits starting with 05" in r.say and "heard 11 digits" in r.say
    assert "mobile" not in r.ctx.new_patient and r.ctx.mobile_attempts == 1 and r.ctx.nlu_failures == 0
    assert sum(c[0] == "lookup" for c in gw.calls) == lookups  # resent ID is not looked up again
    # The model then rewrote 10 spoken digits as 11; the transcript wins.
    r = await fsm.handle_turn(
        r.ctx, "submit_new_patient_details", **RESENT, mobile="05768414364", mobile_confirmed=True,
        transcript="Zero five. Seven six eight. One four three six four.",
    )
    assert r.ctx.new_patient["mobile"] == "0576814364" and "mobile_confirmed" not in r.ctx.new_patient
    assert "0 5 7, 6 8 1, 4 3 6 4" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile_confirmed=True, transcript="Yes.")
    assert r.ctx.state == CallState.SMS_OTP_CHALLENGE and ("send_otp", "0576814364") in gw.calls


async def test_no_ill_repeat_at_read_back_is_a_correction_not_unclear():
    fsm, _, _ = build()
    ctx = await _at_mobile(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="0547681436")).ctx
    r = await fsm.handle_turn(ctx, "report_unclear_input", transcript="No. Sorry. I will repeat the number again.")
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "mobile" not in r.ctx.new_patient
    assert r.ctx.nlu_failures == 0 and r.ctx.mobile_attempts == 1 and "say the mobile number again" in r.say


async def test_ill_repeat_before_any_number_is_not_unclear():
    fsm, _, _ = build()
    ctx = await _at_mobile(fsm)
    r = await fsm.handle_turn(ctx, "report_unclear_input", transcript="Sorry, I will repeat it.")
    assert r.ctx.nlu_failures == 0 and r.ctx.mobile_attempts == 0 and "go ahead" in r.say


async def test_unclear_answer_with_mobile_digits_is_used_as_the_mobile():
    fsm, _, _ = build()
    ctx = await _at_mobile(fsm)
    r = await fsm.handle_turn(ctx, "report_unclear_input", transcript="it is zero five zero one one one two two two two")
    assert r.ctx.new_patient["mobile"] == "0501112222" and r.ctx.nlu_failures == 0


async def test_spoken_no_overrides_a_model_yes():
    fsm, gw, _ = build()
    ctx = await _at_mobile(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="0501112222")).ctx
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", mobile_confirmed=True, transcript="No, that's wrong.")
    assert "mobile" not in r.ctx.new_patient and not any(c[0] == "send_otp" for c in gw.calls)


async def test_new_number_at_read_back_is_read_back_again():
    fsm, _, _ = build()
    ctx = await _at_mobile(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="0501112222")).ctx
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", mobile_confirmed=False, mobile="0503334444",
                              transcript="No, it is 0503334444")
    assert r.ctx.new_patient["mobile"] == "0503334444" and "mobile_confirmed" not in r.ctx.new_patient
    assert r.ctx.mobile_attempts == 1 and "Read the mobile number back" in r.say


async def test_mobile_offers_keypad_after_two_failures_then_reception():
    fsm, _, esc = build()
    ctx = (await _at_mobile(fsm)).evolve(nlu_failures=2)  # mobile tries must not use the NLU budget
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="0547", transcript="zero five four seven")
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "keypad" not in r.say and r.ctx.nlu_failures == 0
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile="12345", transcript="one two three four five")
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "keypad" in r.say and r.ctx.mobile_keypad_offered
    assert fsm.expected_dtmf_length(r.ctx) == 10
    r = await fsm.handle_dtmf(r.ctx, "0501112222")
    assert r.ctx.new_patient["mobile"] == "0501112222" and "Read the mobile number back" in r.say
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile_confirmed=False)
    assert r.ctx.state == CallState.HUMAN_RECEPTION_HANDOFF and esc.events[-1] == "mobile_validation_failed"


async def _new_patient_at_id(fsm):
    ctx = await _new_patient_details(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", full_name="John Doe")).ctx
    return (await fsm.handle_turn(ctx, "submit_new_patient_details", date_of_birth="1984-01-01")).ctx


async def test_new_patient_checksum_failure_asks_keypad_and_keeps_details():
    fsm, _, _ = build()
    ctx = await _new_patient_at_id(fsm)
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", id_number=BAD_CHECKSUM)
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "keypad" in r.say
    assert r.ctx.id_attempts == 1 and r.ctx.new_patient["full_name"] == "John Doe"
    assert fsm.expected_dtmf_length(r.ctx) == 10
    r = await fsm.handle_dtmf(r.ctx, make_valid_id("2"))
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "Next: ask only for a Saudi mobile" in r.say


async def test_new_patient_keypad_checksum_failure_hands_off():
    fsm, _, esc = build()
    ctx = await _new_patient_at_id(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", id_number=BAD_CHECKSUM)).ctx
    r = await fsm.handle_dtmf(ctx, BAD_CHECKSUM)
    assert r.ctx.state == CallState.HUMAN_RECEPTION_HANDOFF and len(esc.events) == 1


async def test_new_patient_thats_correct_after_rejected_id():
    fsm, _, _ = build()
    ctx = await _new_patient_at_id(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", id_number=BAD_CHECKSUM)).ctx
    r = await fsm.handle_turn(ctx, "confirm_rejected_id")
    assert r.ctx.state == CallState.NEW_PATIENT_DETAILS and "keypad" in r.say


async def test_new_patient_misheard_iqama_words_still_take_the_digits():
    fsm, _, _ = build()
    ctx = await _new_patient_at_id(fsm)
    new_id = make_valid_id("2")
    r = await fsm.handle_turn(ctx, "report_unclear_input", transcript=f"My Gamma number {new_id}")
    assert r.ctx.id_number == new_id and r.ctx.nlu_failures == 0


async def test_new_patient_id_with_file_and_matching_dob_uses_that_file():
    fsm, gw, _ = build()
    ctx = await _new_patient_details(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", full_name="Test Patient")).ctx
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", date_of_birth="1990-04-12")).ctx
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", id_number=NID)
    assert r.ctx.is_verified and r.ctx.mrn == "MRN1" and "do not open a new one" in r.say
    assert r.ctx.state == CallState.NARROW_CLINICAL_NEED
    assert not any(c[0] in ("create_patient", "send_otp") for c in gw.calls)


async def test_new_patient_id_with_file_and_wrong_dob_sends_code_to_file_mobile():
    fsm, gw, _ = build()
    ctx = await _new_patient_details(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", full_name="Test Patient")).ctx
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", date_of_birth="1991-01-01")).ctx
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", id_number=NID)
    assert r.ctx.state == CallState.SMS_OTP_CHALLENGE and not r.ctx.is_verified
    assert ("send_otp", MOBILE) in gw.calls
    ctx = (await fsm.handle_turn(r.ctx, "verify_otp_code", code="1234")).ctx
    assert ctx.is_verified and ctx.mrn == "MRN1"
    assert not any(c[0] == "create_patient" for c in gw.calls)


async def test_registration_with_other_details_goes_to_reception_not_outage():
    from his_client import DuplicatePatientError

    fsm, gw, esc = build()

    async def refuse(_):
        raise DuplicatePatientError("other details")

    gw.create_patient = refuse
    ctx = await _new_patient_details(fsm)
    for details in ({"full_name": "John Doe"}, {"date_of_birth": "1984-01-01"},
                    {"id_number": make_valid_id("2")}, {"mobile": "0501112222"}, {"mobile_confirmed": True}):
        ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", **details)).ctx
    r = await fsm.handle_turn(ctx, "verify_otp_code", code="1234")
    assert r.ctx.state == CallState.HUMAN_RECEPTION_HANDOFF
    assert not r.ctx.is_verified and r.ctx.patient_id is None
    assert esc.events[-1] == "registration_mismatch"
    assert "do not say that this ID is already registered" in r.say


async def test_new_patient_for_someone_else_asks_patient_details():
    fsm, _, _ = build()
    ctx = await _new_patient_details(fsm, for_self=False)
    assert "SOMEONE ELSE" in fsm.describe(ctx)


async def test_speak_dob_in_words():
    from state_machine import speak_dob
    assert speak_dob("1984-01-01") == "the first of January, nineteen eighty-four"
    assert speak_dob("2005-11-23") == "the twenty-third of November, two thousand and five"
    assert speak_dob("2012-03-31") == "the thirty-first of March, twenty twelve"
    assert speak_dob("1900-07-02") == "the second of July, nineteen hundred"
    assert speak_dob("1984-01-01", "ar") == "الأول من يناير عام 1984"


async def test_invalid_id_reads_back_digits_and_last_try_asks_slowly():
    fsm, _, _ = build()
    ctx = await start(fsm)
    r = await fsm.handle_turn(ctx, "submit_identifier", id_number="5383823833")  # bad prefix
    assert "5 3 8, 3 8 2, 3 8 3 3" in r.say and "last try" not in r.say
    r = await fsm.handle_turn(r.ctx, "submit_identifier", id_number="5383823833")
    assert "last try" in r.say and "three digits at a time" in r.say
    assert r.ctx.state == CallState.COLLECT_IDENTIFIER


async def test_declined_consent_hands_off():
    fsm, _, _ = build()
    ctx = await start(fsm)
    ctx = (await submit_unknown_id(fsm, ctx, make_valid_id("2"))).ctx
    ctx = (await fsm.handle_turn(ctx, "submit_pdpl_consent", consented=False)).ctx
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF


async def test_unknown_id_on_cancel_offers_booking():
    fsm, _, _ = build()
    ctx = await start(fsm, intent="cancel")
    r = await submit_unknown_id(fsm, ctx, make_valid_id("2"))
    assert r.ctx.state == CallState.CLOSING and "no matching record" in r.say
    ctx = (await fsm.handle_turn(r.ctx, "select_language_and_intent", language="en", intent="book")).ctx
    assert ctx.state == CallState.NEW_PATIENT_CONSENT


async def test_unknown_id_then_correct_id_on_keypad_verifies_normally():
    fsm, _, esc = build()
    ctx = await start(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=make_valid_id("2"))).ctx
    assert ctx.state == CallState.COLLECT_IDENTIFIER and ctx.patient_found is None
    ctx = (await fsm.handle_dtmf(ctx, NID)).ctx
    assert ctx.state == CallState.VERIFY_IDENTITY and ctx.patient_found is True
    assert esc.events == []


async def test_unknown_id_never_hands_off_and_keeps_invalid_id_count_separate():
    fsm, _, esc = build()
    ctx = await start(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number="1234567890")).ctx  # bad checksum
    ctx = (await submit_unknown_id(fsm, ctx, make_valid_id("2"))).ctx
    assert ctx.state == CallState.CLOSING
    assert ctx.id_attempts == 1 and ctx.id_not_found == 2
    assert esc.events == []


# --------------------------------------------------------------- booking

async def test_full_booking_flow_holds_then_commits():
    fsm, gw, _ = build()
    ctx = await verified(fsm)
    assert ctx.state == CallState.NARROW_CLINICAL_NEED
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    assert ctx.state == CallState.FETCH_SLOTS and len(ctx.offered_slots) == 2
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    assert ctx.state == CallState.CONFIRM_BOOKING
    assert gw.holds[ctx.hold_id]["ttl"] == 120
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=True)).ctx
    assert ctx.state == CallState.CLOSING and ctx.last_outcome == "booked"
    assert ("commit", "101") in gw.calls and gw.sms == ["booking_confirmed"]
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=False)).ctx
    assert ctx.state == CallState.END_CALL

async def test_symptoms_trigger_safety_check():
    fsm, _, _ = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10", symptoms="knee pain")).ctx
    assert ctx.state == CallState.SAFETY_CHECK
    no = (await fsm.handle_turn(ctx, "submit_safety_answer", severe=False)).ctx
    assert no.state == CallState.FETCH_SLOTS
    yes = await fsm.handle_turn(ctx, "submit_safety_answer", severe=True)
    assert yes.ctx.state == CallState.EMERGENCY_ESCALATION and "997" in yes.say
    
async def test_stage2_nphies_not_covered_falls_back_to_cash():
    fsm, gw, _ = build()
    gw.coverage = {"inforce": True}
    gw.site_eligibility = "out-network"
    ctx = await verified(fsm)
    assert ctx.payment_mode == PaymentMode.INSURANCE
    r = await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")
    assert r.ctx.payment_mode == PaymentMode.CASH and r.ctx.self_pay_notice
    assert "Self-pay" in r.say
    assert gw.calls[-1][0] == "slots" and gw.calls[-1][1][1] == "CASH"


async def test_stage2_nphies_eligible_keeps_insurance():
    fsm, gw, _ = build()
    gw.coverage = {"inforce": True}
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="Cardiology")).ctx
    assert ctx.payment_mode == PaymentMode.INSURANCE and ctx.eligibility_ref == "ELIG-1"


async def test_slot_conflict_offers_next_slot():
    fsm, gw, _ = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    first = ctx.offered_slots[0]["slot_id"]
    gw.taken_slot_ids.add(first)
    r = await fsm.handle_turn(ctx, "select_slot", option=1)
    assert r.ctx.state == CallState.FETCH_SLOTS
    assert first not in [s["slot_id"] for s in r.ctx.offered_slots]
    assert "taken" in r.say


async def test_declining_confirmation_releases_hold():
    fsm, gw, _ = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    hold = ctx.hold_id
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=False)).ctx
    assert hold in gw.released and ctx.hold_id is None
    assert ctx.state == CallState.FETCH_SLOTS


async def test_emergency_in_transcript_overrides_and_releases_hold():
    fsm, gw, esc = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    r = await fsm.check_transcript(ctx, "عندي ألم في صدري الحين")
    assert r.ctx.state == CallState.EMERGENCY_ESCALATION
    assert gw.released and "997" in r.say
    assert esc.events[-1] == "emergency_detected"


async def test_cleanup_holds_on_disconnect():
    fsm, gw, _ = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=2)).ctx
    ctx = await fsm.cleanup_holds(ctx)
    assert gw.released == ["101"] and ctx.hold_id is None


async def test_three_unclear_answers_hand_off():
    fsm, _, _ = build()
    ctx = await verified(fsm)
    for _ in range(LIMITS.max_nlu_failures):
        ctx = (await fsm.handle_turn(ctx, "report_unclear_input")).ctx
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF


# --------------------------------------------------------------- reschedule / cancel

def _appointment(hours):
    return {"appointment_id": "55", "doctor_id": "7", "doctor_name": "Dr. Sami",
            "department_id": "10", "department_name": "Cardiology", "start_time": at(hours)}


async def test_24h_cutoff_hands_off():
    fsm, gw, esc = build()
    gw.upcoming = [_appointment(23)]
    ctx = await verified(fsm, intent="reschedule")
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF
    assert esc.events[-1] == "within_24h_cutoff"


async def test_outside_cutoff_allows_reschedule_and_swaps_atomically():
    fsm, gw, _ = build()
    gw.upcoming = [_appointment(25), {**_appointment(100), "appointment_id": "56"}]
    ctx = await verified(fsm, intent="reschedule")
    assert ctx.state == CallState.FETCH_UPCOMING_APPOINTMENTS
    ctx = (await fsm.handle_turn(ctx, "select_upcoming_appointment", option=1)).ctx
    assert ctx.state == CallState.GATHER_RESCHEDULE_PREFERENCE
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference", time_of_day="morning")).ctx
    assert ctx.state == CallState.FETCH_SLOTS
    assert all(s["doctor_id"] == "7" for s in ctx.offered_slots), "must stay with the same doctor"
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    assert ctx.state == CallState.CONFIRM_RESCHEDULE
    assert gw.holds[ctx.hold_id]["rescheduled_from"] == "55"
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=True)).ctx
    assert ("reschedule", ("55", "101")) in gw.calls
    assert ctx.state == CallState.CLOSING and gw.sms == ["appointment_rescheduled"]


async def test_failed_reschedule_never_cancels_old_appointment():
    fsm, gw, _ = build()
    gw.upcoming = [_appointment(48)]
    gw.reschedule_fails = True
    ctx = await verified(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    held = ctx.hold_id
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=True)).ctx
    assert "55" not in gw.cancelled
    assert held in gw.released
    assert ctx.state == CallState.FETCH_SLOTS


async def test_reschedule_rechecks_nphies_for_new_date():
    fsm, gw, _ = build()
    gw.coverage = {"inforce": True}
    gw.site_eligibility = "limit-exhausted"
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    assert ctx.payment_mode == PaymentMode.CASH and ctx.self_pay_notice
    assert gw.calls[-1] == ("nphies", ("10", at(26)[:10]))


async def test_reschedule_rechecks_nphies_when_appointment_has_no_clinic():
    """An appointment without a clinic must not skip the insurance check."""
    fsm, gw, _ = build()
    gw.coverage = {"inforce": True}
    gw.site_eligibility = "out-network"
    gw.upcoming = [{**_appointment(48), "doctor_name": "", "department_id": "", "department_name": ""}]
    ctx = await verified(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference")).ctx
    r = await fsm.handle_turn(ctx, "select_slot", option=1)
    assert ("nphies", ("10", at(26)[:10])) in gw.calls
    assert r.ctx.payment_mode == PaymentMode.CASH and "Self-pay" in r.say


async def test_reschedule_offers_other_times_when_asked_time_is_full():
    fsm, gw, esc = build()
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="reschedule")
    r = await fsm.handle_turn(ctx, "submit_reschedule_preference", time_of_day="evening")
    assert r.ctx.state == CallState.FETCH_SLOTS and not esc.events
    assert "Nothing is open in the evening" in r.say
    assert {s["doctor_id"] for s in r.ctx.offered_slots} == {"7"}, "must stay with the same doctor"


async def test_reschedule_offers_earlier_times_when_nothing_from_asked_day():
    fsm, gw, esc = build()
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="reschedule")
    r = await fsm.handle_turn(ctx, "submit_reschedule_preference", preferred_date="2027-01-20", time_of_day="morning")
    assert r.ctx.state == CallState.FETCH_SLOTS and not esc.events
    assert "earlier times" in r.say and "Nothing is open in the morning" not in r.say


async def test_reschedule_with_no_open_times_at_all_goes_to_reception():
    fsm, gw, esc = build()
    gw.upcoming = [_appointment(48)]
    gw.slots = []
    ctx = await verified(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference", time_of_day="morning")).ctx
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF and esc.events


async def test_reschedule_never_offers_the_current_time():
    fsm, gw, _ = build()
    gw.upcoming = [_appointment(26)]
    ctx = await verified(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference")).ctx
    assert [s["start_time"] for s in ctx.offered_slots] == [at(27)]


async def test_reschedule_names_the_appointment():
    fsm, gw, _ = build()
    gw.upcoming = [_appointment(48), {**_appointment(100), "appointment_id": "56", "doctor_name": "Dr. Lina"}]
    ctx = await start(fsm, "reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    r = await fsm.handle_turn(ctx, "verify_dob", date_of_birth="1990-04-12")
    assert "Dr. Sami, Cardiology" in r.say and "Dr. Lina, Cardiology" in r.say
    r = await fsm.handle_turn(r.ctx, "select_upcoming_appointment", option=2)
    assert "Appointment being moved: Dr. Lina, Cardiology" in r.say


@pytest.mark.parametrize("sms_works", [True, False])
@pytest.mark.parametrize("intent", ["book", "reschedule", "cancel"])
async def test_sms_is_only_mentioned_when_it_was_sent(intent, sms_works):
    fsm, gw, _ = build()
    gw.sms_works = sms_works
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent=intent)
    if intent == "cancel":
        ctx = (await fsm.handle_turn(ctx, "provide_cancellation_reason", wants_reschedule_instead=False)).ctx
    else:
        action, args = (("select_clinical_need", {"specialty_id": "10"}) if intent == "book"
                        else ("submit_reschedule_preference", {}))
        ctx = (await fsm.handle_turn(ctx, action, **args)).ctx
        ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    r = await fsm.handle_turn(ctx, "confirm_action", confirmed=True)
    assert r.ctx.state == CallState.CLOSING
    assert ("An SMS was sent" in r.say) is sms_works
    assert ("No SMS was sent" in r.say) is not sms_works


async def test_cancel_offers_pivot_then_cancels():
    fsm, gw, _ = build()
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="cancel")
    assert ctx.state == CallState.CAPTURE_CANCELLATION_REASON
    ctx = (await fsm.handle_turn(ctx, "provide_cancellation_reason", wants_reschedule_instead=False, reason="travel")).ctx
    assert ctx.state == CallState.CONFIRM_CANCEL
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=True)).ctx
    assert ("cancel", ("55", "travel")) in gw.calls
    assert ctx.state == CallState.CLOSING and gw.sms == ["appointment_cancelled"]


async def test_cancel_pivot_to_reschedule():
    fsm, gw, _ = build()
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="cancel")
    ctx = (await fsm.handle_turn(ctx, "provide_cancellation_reason", wants_reschedule_instead=True)).ctx
    assert ctx.intent == CallIntent.RESCHEDULE
    assert ctx.state == CallState.GATHER_RESCHEDULE_PREFERENCE
    assert gw.cancelled == []


async def test_gateway_outage_hands_off_instead_of_crashing():
    from his_client import HISUnavailableError

    fsm, gw, esc = build()

    async def boom(_):
        raise HISUnavailableError("down")

    gw.lookup_patient_and_eligibility = boom
    ctx = await start(fsm)
    ctx = (await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)).ctx
    assert ctx.state == CallState.HUMAN_RECEPTION_HANDOFF
    assert esc.events[-1] == "his_api_unavailable"


async def test_terminal_state_rejects_tools():
    fsm, _, _ = build()
    ctx = await start(fsm)
    ctx = (await fsm.handle_turn(ctx, "request_human_reception")).ctx
    r = await fsm.handle_turn(ctx, "submit_identifier", id_number=NID)
    assert not r.accepted and r.ctx.state == CallState.HUMAN_RECEPTION_HANDOFF


# --- Voice wording (Staging feedback 2026-12-07) ---------------------------- #

async def test_speak_time_is_natural_in_english_and_arabic():
    from state_machine import speak_time
    from his_client import riyadh_now
    year = riyadh_now().year
    assert speak_time(f"{year}-12-09T14:30", "en").endswith(", 9 December at 2:30 PM")
    assert speak_time(f"{year}-12-09T09:00", "en").endswith("9 December at 9 AM")
    ar = speak_time(f"{year}-12-09T14:30", "ar-SA")
    assert "ديسمبر" in ar and "2:30" in ar and "مساءً" in ar
    assert "YYYY" not in ar and str(year) not in ar
    assert str(year + 1) in speak_time(f"{year + 1}-01-05T10:00", "en")


async def test_verify_dob_prompt_never_asks_for_a_format():
    from config import STATE_GUIDANCE, CallState
    text = STATE_GUIDANCE[CallState.VERIFY_IDENTITY]
    assert "Never tell the caller a format" in text


async def test_verified_note_greets_by_first_name():
    from state_machine import HospitalFSM, CallContext
    note = HospitalFSM._verified_note(CallContext(session_id="s", patient_name="AHMED MOHAMMED ALI"))
    assert "Ahmed" in note
    assert "Thank the caller briefly" in HospitalFSM._verified_note(CallContext(session_id="s"))


# --------------------------------------------------------------- confirm read-back / doctor by name

@pytest.mark.parametrize("language", [Language.ENGLISH, Language.ARABIC])
async def test_confirm_read_back_has_patient_name_and_all_details(language):
    fsm, _, _ = build()
    ctx = (await verified(fsm)).evolve(language=language, patient_name="Ahmed Al-Harbi")
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    r = await fsm.handle_turn(ctx, "select_slot", option=1)
    assert r.ctx.state == CallState.CONFIRM_BOOKING
    assert "Patient: Ahmed Al-Harbi" in r.say
    assert "Doctor: Dr. Sami; Clinic: Cardiology" in r.say and "Payment mode:" in r.say


async def test_named_doctor_limits_the_search_also_after_the_safety_check():
    fsm, _, _ = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10", symptoms="rash", doctor_name="Linah")).ctx
    assert ctx.state == CallState.SAFETY_CHECK
    ctx = (await fsm.handle_turn(ctx, "submit_safety_answer", severe=False)).ctx
    assert ctx.state == CallState.FETCH_SLOTS and {s["doctor_id"] for s in ctx.offered_slots} == {"8"}
    # "Any doctor is fine" lifts the limit.
    ctx = (await fsm.handle_turn(ctx, "request_other_slots", doctor_name="any")).ctx
    assert {s["doctor_id"] for s in ctx.offered_slots} == {"7"}


async def test_named_doctor_without_open_times_offers_the_clinic_and_says_so():
    fsm, _, esc = build()
    ctx = await verified(fsm)
    r = await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10", doctor_name="Omar")
    assert r.ctx.state == CallState.FETCH_SLOTS and len(r.ctx.offered_slots) == 2
    assert "Omar has no other open times" in r.say and esc.events == []


async def test_unknown_doctor_is_never_invented():
    fsm, _, _ = build()
    ctx = await verified(fsm)
    r = await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10", doctor_name="Zubaida")
    assert r.ctx.state == CallState.FETCH_SLOTS and "No doctor called 'Zubaida'" in r.say
    r2 = await fsm.handle_turn(r.ctx, "request_other_slots", doctor_name="Zubaida")
    assert r2.ctx.offered_slots == r.ctx.offered_slots and "No doctor called" in r2.say


async def test_asking_for_a_doctor_keeps_that_doctors_offered_time():
    fsm, _, _ = build()
    ctx = await verified(fsm)
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    first = ctx.offered_slots[0]
    ctx = (await fsm.handle_turn(ctx, "request_other_slots", doctor_name="Sami")).ctx
    assert ctx.offered_slots[0] == first and {s["doctor_id"] for s in ctx.offered_slots} == {"7"}


async def test_match_doctors_handles_spelling_titles_and_shared_names():
    doctors = [{"doctor_id": str(i), "doctor_name": n} for i, n in enumerate(
        ["DR. MOHAMED AL-HARBI", "Dr. Ahmed Salem", "Dr. Ahmed Nasser", "Dr. Hamed Zaki", "دكتورة سارة علي"])]

    def ids(name):
        return [d["doctor_id"] for d in match_doctors(name, doctors)]

    assert ids("Dr Mohammed Alharbi") == ["0"]
    assert ids("Ahmed") == ["1", "2"] and ids("Ahmed Nasser") == ["2"]
    assert ids("الدكتورة سارة") == ["4"]
    assert ids("Doctor") == [] and ids("Faisal") == [] and ids("Ahmed Faisal") == []


# --------------------------------------------------------------- WhatsApp

async def book_first_slot(fsm, ctx):
    ctx = (await fsm.handle_turn(ctx, "select_clinical_need", specialty_id="10")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    return await fsm.handle_turn(ctx, "confirm_action", confirmed=True)


async def test_whatsapp_is_asked_after_the_booking_and_sent_on_yes():
    fsm, gw, _ = build(whatsapp=True)
    r = await book_first_slot(fsm, await verified(fsm))
    assert r.ctx.state == CallState.WHATSAPP_CONSENT and r.ctx.last_outcome == "booked"
    assert "The appointment is booked" in r.say and "was sent; mention it" not in r.say
    assert gw.whatsapp == [] and gw.sms == []
    r = await fsm.handle_turn(r.ctx, "submit_whatsapp_consent", agreed=True)
    assert r.ctx.state == CallState.CLOSING and "A WhatsApp message was sent" in r.say
    assert gw.whatsapp == [("booking_confirmed", "101", True)] and gw.sms == []


async def test_whatsapp_no_is_recorded_and_falls_back_to_sms():
    fsm, gw, _ = build(whatsapp=True)
    r = await book_first_slot(fsm, await verified(fsm))
    r = await fsm.handle_turn(r.ctx, "submit_whatsapp_consent", agreed=False)
    assert r.ctx.state == CallState.CLOSING and "An SMS was sent" in r.say
    assert gw.whatsapp == [("booking_confirmed", "101", False)] and gw.sms == ["booking_confirmed"]


async def test_nothing_sent_is_never_announced():
    fsm, gw, _ = build(whatsapp=True)
    gw.whatsapp_works = gw.sms_works = False
    r = await book_first_slot(fsm, await verified(fsm))
    r = await fsm.handle_turn(r.ctx, "submit_whatsapp_consent", agreed=True)
    assert r.ctx.state == CallState.CLOSING and "No SMS was sent and no WhatsApp message" in r.say


async def test_whatsapp_is_asked_once_per_call():
    fsm, gw, _ = build(whatsapp=True)
    r = await book_first_slot(fsm, await verified(fsm))
    r = await fsm.handle_turn(r.ctx, "submit_whatsapp_consent", agreed=True)
    r = await fsm.handle_turn(r.ctx, "select_language_and_intent", language="en", intent="book")
    r = await book_first_slot(fsm, r.ctx)
    assert r.ctx.state == CallState.CLOSING and "A WhatsApp message was sent" in r.say
    assert len(gw.whatsapp) == 2


async def test_reschedule_also_asks_for_whatsapp():
    fsm, gw, _ = build(whatsapp=True)
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="reschedule")
    ctx = (await fsm.handle_turn(ctx, "submit_reschedule_preference")).ctx
    ctx = (await fsm.handle_turn(ctx, "select_slot", option=1)).ctx
    r = await fsm.handle_turn(ctx, "confirm_action", confirmed=True)
    assert r.ctx.state == CallState.WHATSAPP_CONSENT
    r = await fsm.handle_turn(r.ctx, "submit_whatsapp_consent", agreed=True)
    assert gw.whatsapp == [("appointment_rescheduled", "101", True)]


async def test_cancel_does_not_ask_but_uses_an_earlier_yes():
    fsm, gw, _ = build(whatsapp=True)
    gw.upcoming = [_appointment(48)]
    ctx = await verified(fsm, intent="cancel")
    ctx = (await fsm.handle_turn(ctx, "provide_cancellation_reason", wants_reschedule_instead=False)).ctx
    r = await fsm.handle_turn(ctx, "confirm_action", confirmed=True)
    assert r.ctx.state == CallState.CLOSING
    assert gw.whatsapp == [("appointment_cancelled", "55", None)]


async def test_whatsapp_switched_off_never_asks():
    fsm, gw, _ = build()
    r = await book_first_slot(fsm, await verified(fsm))
    assert r.ctx.state == CallState.CLOSING and gw.whatsapp == []


async def test_mixed_whatsapp_answer_is_asked_again_not_saved():
    fsm, gw, _ = build(whatsapp=True)
    r = await book_first_slot(fsm, await verified(fsm))
    r = await fsm.handle_turn(r.ctx, "submit_whatsapp_consent", agreed=False, transcript="No. Okay. Send it.")
    assert r.ctx.state == CallState.WHATSAPP_CONSENT and gw.whatsapp == [] and gw.sms == []
    assert r.speech.startswith("Sorry, I want to be sure. Please say yes or no.") and "WhatsApp?" in r.speech


# --------------------------------------------------------------- fixed lines (TurnResult.speech)

async def _turns(fsm, language, *steps):
    """Run the steps from the start of a call; the last result."""
    ctx, r = new_call_context("s1"), None
    for action, args in (("select_language_and_intent", {"language": language, "intent": "book"}), *steps):
        r = await fsm.handle_turn(ctx, action, **args)
        ctx = r.ctx
    return r


BOOK_EXISTING = (
    ("submit_patient_status", {"for_self": True, "visited_before": True}),
    ("submit_identifier", {"id_number": NID}),
    ("verify_dob", {"date_of_birth": "1990-04-12"}),
    ("select_clinical_need", {"specialty_id": "10"}),
    ("select_slot", {"option": 1}),
)


async def test_booking_read_back_says_every_detail_and_the_payment():
    fsm, _, _ = build(full_name="AHMED ALI")
    r = await _turns(fsm, "en", *BOOK_EXISTING)
    assert r.ctx.state == CallState.CONFIRM_BOOKING
    assert r.speech == (
        "Let me confirm. The appointment is for Ahmed Ali, with Dr. Sami in the Cardiology clinic, on Monday, "
        "7 December at 11 AM. You'll pay for the visit yourself, at the hospital. Shall I book it?"
    )
    r = await fsm.handle_turn(r.ctx, "confirm_action", confirmed=True)
    assert r.speech == ("Your appointment is booked. I've sent you the details by SMS. "
                        "Is there anything else I can help you with today?")
    r = await fsm.handle_turn(r.ctx, "confirm_action", confirmed=False)
    assert r.ctx.state == CallState.END_CALL and r.speech == "Thank you for calling, Ahmed. Take care. Goodbye!"


async def test_a_message_that_was_not_sent_is_not_in_the_line():
    fsm, gw, _ = build()
    gw.sms_works = False
    r = await _turns(fsm, "en", *BOOK_EXISTING, ("confirm_action", {"confirmed": True}))
    assert r.speech == "Your appointment is booked. Is there anything else I can help you with today?"


async def test_insurance_that_does_not_cover_the_clinic_is_said_before_booking():
    fsm, gw, _ = build()
    gw.coverage, gw.site_eligibility = {"inforce": True}, "not_eligible"
    r = await _turns(fsm, "en", *BOOK_EXISTING)
    assert "Your insurance does not cover this clinic" in r.speech


async def test_arabic_line_with_an_english_name_is_left_to_the_llm():
    fsm, _, _ = build()
    r = await _turns(fsm, "ar", *BOOK_EXISTING[:2])
    assert r.speech == "ممكن تعطيني تاريخ ميلادك؟"
    r = await _turns(fsm, "ar", *BOOK_EXISTING)
    assert r.ctx.state == CallState.CONFIRM_BOOKING and r.speech is None and "Dr. Sami" in r.say
    r = await fsm.handle_turn(r.ctx, "confirm_action", confirmed=True)
    assert r.speech.startswith("تم حجز موعدك.")


async def test_steps_that_need_judgement_have_no_fixed_line():
    fsm, _, _ = build()
    r = await _turns(fsm, "en", *BOOK_EXISTING[:3])
    assert r.ctx.state == CallState.NARROW_CLINICAL_NEED and r.speech is None
    r = await fsm.handle_turn(r.ctx, "select_clinical_need", specialty_id="10", doctor_name="Zubaida")
    assert "No doctor called" in r.say and r.speech is None
    r = await fsm.handle_turn(r.ctx, "verify_dob", date_of_birth="1990-04-12")
    assert not r.accepted and r.speech is None


async def test_someone_elses_file_never_names_the_caller():
    fsm, _, _ = build()
    r = await _turns(fsm, "en", ("submit_patient_status", {"for_self": False}))
    assert r.speech == "Has the patient visited us before?"
    r = await fsm.handle_turn(r.ctx, "submit_patient_status", visited_before=True)
    for action, args in (*BOOK_EXISTING[1:], ("confirm_action", {"confirmed": True}),
                         ("confirm_action", {"confirmed": False})):
        r = await fsm.handle_turn(r.ctx, action, **args)
    assert r.speech == "Thank you for calling. Take care. Goodbye!"


async def test_emergency_line_is_in_both_languages_until_one_is_chosen():
    fsm, _, _ = build()
    r = await fsm.check_transcript(new_call_context("s1"), "I have chest pain")
    assert "9 9 7" in r.speech and "medical emergency" in r.speech and "طوارئ" in r.speech
    r = await fsm.check_transcript((await _turns(fsm, "en")).ctx, "I have chest pain")
    assert "9 9 7" in r.speech and "طوارئ" not in r.speech


@pytest.mark.parametrize("language", ["en", "ar"])
async def test_new_patient_read_backs(language):
    fsm, _, _ = build()
    r = await _turns(
        fsm, language, ("submit_patient_status", {"for_self": True, "visited_before": False}),
        ("submit_pdpl_consent", {"consented": True}), ("submit_new_patient_details", {"full_name": "John Doe"}))
    assert (r.speech is None) == (language == "ar")
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", date_of_birth="1984-01-01")
    assert ("nineteen eighty-four" if language == "en" else "1984") in r.speech
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", id_number=make_valid_id("2"))
    r = await fsm.handle_turn(r.ctx, "submit_new_patient_details", mobile="0501112222")
    assert "0 5 0, 1 1 1, 2 2 2 2" in r.speech and r.speech.endswith(("?", "؟"))


# --------------------------------------------------------------- answers read in code

async def _read(fsm, ctx, *turns, heard=True):
    answer = fsm.read_answer(ctx, turns, question_heard=heard)
    return answer and (answer.action, answer.args, answer.complete)


async def test_id_is_read_in_code():
    fsm, _, _ = build()
    ctx = await start(fsm)
    spoken = " ".join(NID)
    done = ("submit_identifier", {"id_number": NID}, True)
    assert await _read(fsm, ctx, f"My gamma number is {spoken}.", heard=False) == done
    assert await _read(fsm, ctx, spoken[:9], spoken[9:]) == done
    assert await _read(fsm, ctx, "1 2 3, 4 5") == ("submit_identifier", {"id_number": "12345"}, False)
    for text in ("double " + spoken, spoken + " 7", "1 2", "I was there 105 days ago", f"Is it {spoken}?", "yes"):
        assert await _read(fsm, ctx, text) is None, text


async def test_mobile_read_back_answer_is_read_in_code():
    fsm, _, _ = build()
    ctx = await _at_mobile(fsm)
    assert await _read(fsm, ctx, "4 3", "0 5 0 1 1 1 2 2 2 2") == (
        "submit_new_patient_details", {"mobile": "0501112222"}, True)
    ctx = (await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="0501112222")).ctx
    assert await _read(fsm, ctx, "Yes, correct.") == ("submit_new_patient_details", {"mobile_confirmed": True}, True)
    assert await _read(fsm, ctx, "No.") == ("submit_new_patient_details", {"mobile_confirmed": False}, True)
    assert await _read(fsm, ctx, "No, I will repeat it") is None


async def test_late_part_of_a_failed_mobile_try_is_not_joined_to_the_next_one():
    fsm, _, _ = build()
    ctx = await _at_mobile(fsm)
    r = await fsm.handle_turn(ctx, "submit_new_patient_details", mobile="640501112222",
                              transcript="3 6 4\n0 5 0 1 1 1 2 2 2 2")
    assert r.ctx.new_patient["mobile"] == "0501112222"


async def test_yes_or_no_needs_a_clear_answer_to_a_question_that_was_heard():
    fsm, _, _ = build()
    ctx = (await _turns(fsm, "en", *BOOK_EXISTING)).ctx
    assert await _read(fsm, ctx, "Yes, please book it.") == ("confirm_action", {"confirmed": True}, True)
    assert await _read(fsm, ctx, "No.") == ("confirm_action", {"confirmed": False}, True)
    assert await _read(fsm, ctx, "Yes", heard=False) is None
    assert await _read(fsm, ctx, "Yes, but on Tuesday") is None
    ctx = (await fsm.handle_turn(ctx, "confirm_action", confirmed=True)).ctx
    assert ctx.state == CallState.CLOSING
    assert await _read(fsm, ctx, "No, thank you.") == ("confirm_action", {"confirmed": False}, True)
    assert await _read(fsm, ctx, "Yes") is None, "the LLM must hear what else they want"


# --------------------------------------------------------------- Malayalam and Tamil

INDIC = pytest.mark.parametrize("language", [Language.MALAYALAM, Language.TAMIL])


@pytest.mark.parametrize("key,language", [
    ("1", Language.ARABIC), ("2", Language.ENGLISH), ("3", Language.MALAYALAM), ("4", Language.TAMIL)])
async def test_language_keys(key, language):
    fsm, _, _ = build()
    r = await fsm.handle_dtmf(new_call_context("s1"), key)
    assert r.ctx.language == language and r.speech == phrase("ask_intent", language)


@pytest.mark.parametrize("said,language", [
    ("Malayalam", Language.MALAYALAM), ("ml", Language.MALAYALAM), ("മലയാളം", Language.MALAYALAM),
    ("Tamil", Language.TAMIL), ("ta", Language.TAMIL), ("தமிழ்", Language.TAMIL)])
async def test_language_names(said, language):
    fsm, _, _ = build()
    r = await fsm.handle_turn(new_call_context("s1"), "select_language_and_intent", language=said, intent="book")
    assert r.ctx.language == language and r.ctx.state == CallState.CHECK_PATIENT_STATUS


@INDIC
async def test_whole_booking_is_spoken_in_the_callers_language(language):
    fsm, _, _ = build()
    r = await _turns(fsm, language.value, *BOOK_EXISTING)
    assert r.ctx.state == CallState.CONFIRM_BOOKING
    # Every detail is in the read-back, with the names as the hospital system has them.
    assert "Dr. Sami" in r.speech and "Cardiology" in r.speech and r.speech.endswith("?")
    assert phrase("pay_self", language) in r.speech or phrase("pay_insurance", language) in r.speech
    yes = {Language.MALAYALAM: "അതെ, ബുക്ക് ചെയ്തോളൂ", Language.TAMIL: "ஆமாம், புக் பண்ணுங்க"}[language]
    answer = fsm.read_answer(r.ctx, [yes], question_heard=True)
    assert (answer.action, answer.args) == ("confirm_action", {"confirmed": True})
    r = await fsm.handle_turn(r.ctx, answer.action, **answer.args)
    assert r.speech.startswith(phrase("booked", language))


@pytest.mark.parametrize("language,time,half_past,dob", [
    ("ml", "തിങ്കളാഴ്ച, ഡിസംബർ 7, 2099, രാവിലെ 11 മണിക്ക്", "ഉച്ചയ്ക്ക് 2 മണി 30 മിനിറ്റിന്", "1984 ജനുവരി 1"),
    ("ta", "திங்கட்கிழமை, டிசம்பர் 7, 2099, காலை 11 மணிக்கு", "மதியம் 2 மணி 30 நிமிடத்துக்கு", "1984 ஜனவரி 1"),
])
async def test_dates_and_times_in_malayalam_and_tamil(language, time, half_past, dob):
    assert speak_time("2099-12-07T11:00", language) == time
    assert speak_time("2099-12-07T14:30", language).endswith(half_past)
    assert speak_dob("1984-01-01", language) == dob


@pytest.mark.parametrize("language,text", [
    (Language.MALAYALAM, "എനിക്ക് നെഞ്ചുവേദനയുണ്ട്"), (Language.MALAYALAM, "ശ്വാസം മുട്ടുന്നു"),
    (Language.TAMIL, "எனக்கு நெஞ்சு வலிக்குது"), (Language.TAMIL, "மூச்சுத் திணறல் இருக்கு"), (None, "நெஞ்சுவலி")])
async def test_emergency_words_in_malayalam_and_tamil(language, text):
    fsm, _, _ = build()
    r = await fsm.check_transcript(new_call_context("s1").evolve(language=language), text)
    assert r.ctx.state == CallState.EMERGENCY_ESCALATION and "9 9 7" in r.speech


@INDIC
async def test_ordinary_answers_are_not_emergencies(language):
    fsm, _, _ = build()
    ctx = new_call_context("s1").evolve(language=language)
    for text in ("എനിക്ക് പനിയുണ്ട്, ഡോക്ടറെ കാണണം", "ഇല്ല", "எனக்கு காய்ச்சல், டாக்டரைப் பார்க்கணும்", "இல்லை"):
        assert await fsm.check_transcript(ctx, text) is None


@pytest.mark.parametrize("text,expected", [
    ("അതെ ശരിയാണ്", True), ("ശരിയല്ല", False), ("ഇല്ല, തെറ്റാണ്", False), ("ஆமாம் சரி", True),
    ("சரியில்லை", False), ("மறுபடியும் சொல்றேன்", False), ("1234", None)])
async def test_read_back_answers_in_malayalam_and_tamil(text, expected):
    assert spoken_yes_no(text) is expected
