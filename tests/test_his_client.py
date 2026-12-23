import asyncio
import json
import logging
import time
from dataclasses import replace

import httpx
import pytest

import his_client
from config import LIMITS, HISConfig
from his_client import DuplicatePatientError, HISClient, HISUnavailableError, SlotUnavailableError
from fakes import make_valid_id

pytestmark = pytest.mark.asyncio


def client_with(handler):
    config = HISConfig(base_url="http://his.test", client_id="x", client_secret="y",
                       max_retries=0, retry_backoff_seconds=0)
    return HISClient(config, transport=httpx.MockTransport(handler))


def record(routes):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body, dict(request.headers), dict(request.url.params)))
        key = (request.method, request.url.path)
        if key not in routes:
            return httpx.Response(404)  # unmapped route, like ASP.NET
        status, payload = routes[key]
        return httpx.Response(status, json=payload)

    return handler, seen


async def test_cancel_uses_snake_case_and_idempotency_key():
    handler, seen = record({("POST", "/api/v1/appointments/cancel"): (200, {"appointment_id": 55})})
    async with client_with(handler) as his:
        result = await his.cancel_appointment("55", "travel", idempotency_key="k1")
    assert result["cancelled"]
    _, _, body, headers, _ = seen[0]
    assert body == {"appointment_id": 55, "reason": "travel"}
    assert headers["idempotency-key"] == "k1"


async def test_verify_otp_sends_otp_code_field():
    handler, seen = record({
        ("POST", "/api/v1/auth/send-otp"): (200, {"sent": True}),
        ("POST", "/api/v1/auth/verify-otp"): (400, {"code": "INVALID_OTP", "message": "bad"}),
    })
    async with client_with(handler) as his:
        challenge = await his.send_otp("0551234567")
        assert await his.verify_otp(challenge, "1234") is False
    assert seen[1][2]["otp_code"] == "1234" and seen[1][2]["mobile"] == "0551234567"


async def test_upcoming_parses_bare_list_and_filters():
    rows = [
        {"bookingId": 1, "patientId": "P1", "doctorId": "7", "appointmentDate": "2099-01-05T00:00:00",
         "slotStartTime": "10:30:00", "bookingStatus": "confirmed"},
        {"bookingId": 2, "patientId": "P1", "doctorId": "7", "appointmentDate": "2099-01-04T00:00:00",
         "slotStartTime": "09:00:00", "bookingStatus": "cancelled"},
        {"bookingId": 3, "patientId": "P1", "doctorId": "7", "appointmentDate": "2001-01-04T00:00:00",
         "slotStartTime": "09:00:00", "bookingStatus": "confirmed"},
        {"bookingId": 4, "patientId": "P1", "doctorId": "7", "appointmentDate": "2099-01-03T00:00:00",
         "slotStartTime": "09:00:00", "bookingStatus": "pending"},
    ]
    handler, seen = record({("GET", "/api/v1/appointments/upcoming"): (200, rows)})
    async with client_with(handler) as his:
        appts = await his.get_upcoming_appointments("P1")
    assert [a["appointment_id"] for a in appts] == ["1"], "no cancelled, past or unfinished (pending) bookings"
    assert appts[0]["start_time"] == "2099-01-05T10:30"
    assert seen[0][4]["patient_id"] == "P1"


async def test_upcoming_reads_doctor_and_clinic_names():
    rows = [{"bookingId": 1, "patientId": "P1", "doctorId": "7", "doctorName": "Dr. Sami", "departmentId": "10",
             "departmentName": "Cardiology", "appointmentDate": "2099-01-05T00:00:00",
             "slotStartTime": "10:30:00", "bookingStatus": "confirmed"}]
    handler, _ = record({("GET", "/api/v1/appointments/upcoming"): (200, rows)})
    async with client_with(handler) as his:
        appt = (await his.get_upcoming_appointments("P1"))[0]
    assert (appt["doctor_name"], appt["department_id"], appt["department_name"]) == ("Dr. Sami", "10", "Cardiology")


SLOT = {"slot_id": "7|2099-01-05T10:30", "doctor_id": "7", "doctor_name": "Dr", "department_id": "10",
        "start_time": "2099-01-05T10:30", "end_time": "10:45"}
PATIENT = {"patient_id": "P1", "mrn": "M1", "full_name": "Name", "mobile": "0551234567", "id_number": "1"}


async def test_hold_maps_to_pending_booking_payload():
    handler, seen = record({("POST", "/api/v1/appointments/book"): (200, {
        "success": True, "errorCode": "OK", "bookingId": 901, "bookingReference": "VA-1",
        "reservationExpiresAt": "2099-01-01T10:02:00"})})
    async with client_with(handler) as his:
        hold = await his.hold_slot(SLOT, PATIENT, ttl_seconds=120, rescheduled_from="55")
    assert hold["hold_id"] == "901"
    body = seen[0][2]
    assert body["doctorCode"] == 7 and body["departmentCode"] == 10
    assert body["appointmentDate"] == "2099-01-05" and body["slotStartTime"] == "10:30:00"
    assert body["slotEndTime"] == "10:45:00" and body["reservationMinutes"] == 2
    assert body["rescheduled_from"] == 55 and body["bookingRequestId"]


async def test_hold_conflict_raises_slot_unavailable():
    handler, _ = record({("POST", "/api/v1/appointments/book"): (200, {
        "success": False, "errorCode": "SLOT_NOT_AVAILABLE", "message": "taken"})})
    async with client_with(handler) as his:
        with pytest.raises(SlotUnavailableError):
            await his.hold_slot(SLOT, PATIENT)


async def test_create_patient_conflict_is_not_an_outage():
    path = ("POST", "/api/v1/patients/register")
    handler, _ = record({path: (201, {"patient_id": "REG-7", "mrn": None})})
    async with client_with(handler) as his:
        assert (await his.create_patient({}))["patient_id"] == "REG-7"
    handler, _ = record({path: (409, {"code": "DUPLICATE_PATIENT"})})
    async with client_with(handler) as his:
        with pytest.raises(DuplicatePatientError):
            await his.create_patient({})


async def test_lookup_not_found_vs_endpoint_missing():
    handler, _ = record({("POST", "/api/v1/patients/lookup"): (404, {"code": "PATIENT_NOT_FOUND"})})
    async with client_with(handler) as his:
        assert (await his.lookup_patient_and_eligibility(make_valid_id("1")))["found"] is False
    handler, _ = record({})
    async with client_with(handler) as his:
        with pytest.raises(HISUnavailableError):
            await his.lookup_patient_and_eligibility(make_valid_id("1"))


async def test_lookup_returns_dob_and_coverage():
    handler, _ = record({("POST", "/api/v1/patients/lookup"): (200, {
        "patient_id": "P1", "mrn": "M1", "full_name": "N", "mobile": "0551234567",
        "date_of_birth": "1990-04-12", "id_type": "national_id",
        "coverage": {"inforce": True, "payer": "Bupa"}})})
    async with client_with(handler) as his:
        result = await his.lookup_patient_and_eligibility(make_valid_id("1"))
    assert result["patient"]["date_of_birth"] == "1990-04-12"
    assert result["coverage"]["inforce"] is True


async def test_nphies_missing_endpoint_is_unknown():
    handler, _ = record({})
    async with client_with(handler) as his:
        result = await his.nphies_site_eligibility("1", "10", "2099-01-01")
    assert result["siteEligibility"] == "unknown"


async def test_reschedule_fallback_confirms_new_before_cancelling_old():
    handler, seen = record({
        ("POST", "/api/v1/appointments/confirm"): (200, {"appointment_id": 901, "booking_reference": "VA-2"}),
        ("POST", "/api/v1/appointments/cancel"): (200, {"appointment_id": 55}),
    })
    async with client_with(handler) as his:
        result = await his.reschedule_appointment("55", "901", "P1")
    paths = [s[1] for s in seen]
    assert paths == ["/api/v1/appointments/reschedule", "/api/v1/appointments/confirm", "/api/v1/appointments/cancel"]
    assert result["appointment_id"] == "901" and not result["reconciliation_needed"]


async def test_reschedule_fallback_never_cancels_when_confirm_fails():
    handler, seen = record({
        ("POST", "/api/v1/appointments/confirm"): (409, {"code": "HOLD_EXPIRED"}),
        ("POST", "/api/v1/appointments/cancel"): (200, {}),
    })
    async with client_with(handler) as his:
        with pytest.raises(SlotUnavailableError):
            await his.reschedule_appointment("55", "901", "P1")
    assert "/api/v1/appointments/cancel" not in [s[1] for s in seen]


async def test_ids_are_masked_in_logs(caplog):
    nid = make_valid_id("1")
    handler, _ = record({("POST", "/api/v1/patients/lookup"): (404, {"code": "PATIENT_NOT_FOUND"})})
    caplog.set_level(logging.DEBUG)
    async with client_with(handler) as his:
        await his.lookup_patient_and_eligibility(nid)
    assert nid not in caplog.text
    assert nid[:3] + "*****" + nid[-2:] in caplog.text


async def test_available_slots_search_by_department_and_skip_booked():
    day_slots = [
        {"doctorId": "7", "date": "2099-01-05T00:00:00", "startTime": "09:00:00", "endTime": "09:15:00", "isAvailable": False},
        {"doctorId": "7", "date": "2099-01-05T00:00:00", "startTime": "09:15:00", "endTime": "09:30:00", "isAvailable": True},
        {"doctorId": "7", "date": "2099-01-05T00:00:00", "startTime": "13:00:00", "endTime": "13:15:00", "isAvailable": True},
    ]
    handler, seen = record({
        ("GET", "/api/v1/doctors"): (200, [{"doctor_id": "7", "doctor_name": "Dr. Sami", "department_id": "10"}]),
        ("GET", "/api/v1/slots/search"): (200, day_slots),
    })
    async with client_with(handler) as his:
        slots = await his.get_available_slots("10", "CASH", preferred_date="2099-01-05", time_of_day="afternoon")
    assert [s["start_time"] for s in slots] == ["2099-01-05T13:00"]
    assert slots[0]["doctor_name"] == "Dr. Sami" and slots[0]["end_time"] == "13:15"


async def test_reschedule_search_resolves_doctor_department():
    def handler(request: httpx.Request) -> httpx.Response:
        path, params = request.url.path, request.url.params
        if path == "/api/v1/departments":
            return httpx.Response(200, json=[{"department_id": "1", "department_name": "Cardio"},
                                             {"department_id": "2", "department_name": "Derm"}])
        if path == "/api/v1/doctors":
            docs = {"1": [{"doctor_id": "101", "doctor_name": "A", "department_id": "1"}],
                    "2": [{"doctor_id": "103", "doctor_name": "B", "department_id": "2"}]}
            return httpx.Response(200, json=docs[params["department_id"]])
        if path == "/api/v1/slots/search":
            return httpx.Response(200, json=[{"doctorId": params["doctor_id"], "date": "2099-01-05T00:00:00",
                                              "startTime": "09:00:00", "endTime": "09:15:00", "isAvailable": True}])
        return httpx.Response(404)

    async with client_with(handler) as his:
        slots = await his.get_available_slots("", "CASH", doctor_id="103", preferred_date="2099-01-05")
    assert slots[0]["department_id"] == "2" and slots[0]["doctor_name"] == "B"


def clinic(n, slots_for):
    """A clinic with doctors 1..n. `slots_for(doctor, day)` -> start times, or an int HTTP status."""
    stats = {"searched": [], "active": 0, "peak": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        if request.url.path == "/api/v1/doctors":
            return httpx.Response(200, json=[
                {"doctor_id": str(i), "doctor_name": f"Dr. {i}", "department_id": "10"} for i in range(1, n + 1)])
        doctor, day = int(params["doctor_id"]), params["appointmentDate"]
        stats["searched"].append((doctor, day))
        stats["active"] += 1
        stats["peak"] = max(stats["peak"], stats["active"])
        try:
            await asyncio.sleep(0.002)
            found = slots_for(doctor, day)
            if asyncio.iscoroutine(found):
                found = await found
        finally:
            stats["active"] -= 1
        if isinstance(found, int):
            return httpx.Response(found)
        return httpx.Response(200, json=[
            {"date": f"{day}T00:00:00", "startTime": f"{t}:00", "endTime": None, "isAvailable": True} for t in found])

    return handler, stats


async def test_slot_search_checks_every_doctor_in_the_clinic():
    handler, stats = clinic(25, lambda doc, day: ["09:00"] if doc == 23 else [])
    async with client_with(handler) as his:
        slots = await his.get_available_slots("10", "CASH", preferred_date="2099-01-05")
    assert [s["doctor_id"] for s in slots] == ["23"]
    assert sorted(d for d, _ in stats["searched"]) == list(range(1, 26))
    assert stats["peak"] <= LIMITS.slot_search_concurrency


async def test_slot_search_offers_only_the_earliest_of_many():
    handler, _ = clinic(25, lambda doc, day: [f"{8 + doc // 5:02d}:00"])
    async with client_with(handler) as his:
        slots = await his.get_available_slots("10", "CASH", preferred_date="2099-01-05")
    assert [s["start_time"][11:] for s in slots] == ["08:00", "09:00"]


async def test_slot_search_for_named_doctors_checks_only_them():
    handler, stats = clinic(25, lambda doc, day: ["09:00"])
    async with client_with(handler) as his:
        slots = await his.get_available_slots("10", "CASH", preferred_date="2099-01-05", doctor_ids=("12",))
    assert [s["doctor_id"] for s in slots] == ["12"] and stats["searched"] == [(12, "2099-01-05")]


async def test_one_failing_doctor_does_not_lose_the_others():
    handler, _ = clinic(12, lambda doc, day: 500 if doc == 3 else (["09:00"] if doc == 11 else []))
    async with client_with(handler) as his:
        slots = await his.get_available_slots("10", "CASH", preferred_date="2099-01-05")
    assert [s["doctor_id"] for s in slots] == ["11"]


async def test_never_says_no_slots_when_a_doctor_could_not_be_checked():
    handler, _ = clinic(12, lambda doc, day: 500 if doc == 3 else [])
    async with client_with(handler) as his:
        with pytest.raises(HISUnavailableError):
            await his.get_available_slots("10", "CASH", preferred_date="2099-01-05")


async def test_slot_search_stops_at_the_time_budget(monkeypatch):
    monkeypatch.setattr(his_client, "LIMITS", replace(LIMITS, slot_search_budget_seconds=0.3))

    async def slow():
        await asyncio.sleep(30)
        return []

    handler, _ = clinic(12, lambda doc, day: slow() if doc == 1 else ["09:00"])
    started = time.monotonic()
    async with client_with(handler) as his:
        slots = await his.get_available_slots("10", "CASH", preferred_date="2099-01-05")
    assert slots and time.monotonic() - started < 3  # offers what the others answered

    handler, _ = clinic(2, lambda doc, day: slow())
    async with client_with(handler) as his:
        with pytest.raises(HISUnavailableError):
            await his.get_available_slots("10", "CASH", preferred_date="2099-01-05")


# --------------------------------------------------------------- WhatsApp

WHATSAPP = ("POST", "/api/v1/notifications/appointment")
APPOINTMENT = {"appointment_id": "901", "reference": "VA-1", "doctor_name": "Dr. Sami", "start_time": "2026-12-26T17:00"}
PATIENT = {"patient_id": "P1", "full_name": "N", "mobile": "0551234567"}


async def test_whatsapp_sends_the_booking_and_the_consent():
    handler, seen = record({WHATSAPP: (200, {"sent": True, "reason": "SENT"})})
    async with client_with(handler) as his:
        assert await his.send_whatsapp_notification(
            "booking_confirmed", APPOINTMENT, PATIENT, consent=True, language="ar-SA") is True
    body = seen[0][2]
    assert body["appointment_id"] == 901 and body["patient_id"] == "P1" and body["mobile"] == "0551234567"
    assert body["consent"] is True and body["language"] == "ar" and body["start_time"] == "2026-12-26T17:00"


@pytest.mark.parametrize("routes", [
    {WHATSAPP: (200, {"sent": False, "reason": "NOT_CONFIGURED"})},
    {WHATSAPP: (500, {})},
    {},  # endpoint not deployed
])
async def test_whatsapp_failure_is_reported_as_not_sent(routes):
    handler, _ = record(routes)
    async with client_with(handler) as his:
        assert await his.send_whatsapp_notification("booking_confirmed", APPOINTMENT, PATIENT, consent=True) is False


async def test_whatsapp_does_not_keep_the_caller_waiting(monkeypatch):
    monkeypatch.setattr(his_client, "LIMITS", replace(LIMITS, whatsapp_timeout_seconds=0.05))

    async def slow(request):
        await asyncio.sleep(5)
        return httpx.Response(200, json={"sent": True})

    async with client_with(slow) as his:
        started = time.monotonic()
        assert await his.send_whatsapp_notification("booking_confirmed", APPOINTMENT, PATIENT, consent=True) is False
        assert time.monotonic() - started < 2
