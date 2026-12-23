"""In-memory HIS gateway used by the FSM tests."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Optional

from his_client import RIYADH_TZ, SlotUnavailableError, _matches_time_of_day


def make_valid_id(prefix: str) -> str:
    """Build a 10-digit ID with a valid NIC Mod-10 (Luhn) check digit."""
    body = (prefix + "12345678")[:9]
    for check in range(10):
        candidate = body + str(check)
        total = 0
        for i, ch in enumerate(reversed(candidate)):
            d = int(ch)
            if i % 2 == 1:
                d *= 2
                if d > 9:
                    d -= 9
            total += d
        if total % 10 == 0:
            return candidate
    raise AssertionError("unreachable")


NOW = datetime(2026, 12, 6, 9, 0, tzinfo=RIYADH_TZ)


def at(hours: float) -> str:
    return (NOW + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M")


class FakeGateway:
    def __init__(self) -> None:
        self.patients: dict[str, dict[str, Any]] = {}
        self.coverage: dict[str, Any] = {"inforce": False}
        self.site_eligibility = "eligible"
        self.departments = [
            {"department_id": "10", "department_name": "Cardiology"},
            {"department_id": "20", "department_name": "Dermatology"},
        ]
        self.doctors = [
            {"doctor_id": "7", "doctor_name": "Dr. Sami", "department_id": "10"},
            {"doctor_id": "8", "doctor_name": "Dr. Lina", "department_id": "10"},
            {"doctor_id": "9", "doctor_name": "Dr. Omar", "department_id": "10"},
        ]
        self.slots = [
            {"slot_id": "7|" + at(26), "doctor_id": "7", "doctor_name": "Dr. Sami", "department_id": "10", "start_time": at(26), "end_time": None},
            {"slot_id": "7|" + at(27), "doctor_id": "7", "doctor_name": "Dr. Sami", "department_id": "10", "start_time": at(27), "end_time": None},
            {"slot_id": "8|" + at(28), "doctor_id": "8", "doctor_name": "Dr. Lina", "department_id": "10", "start_time": at(28), "end_time": None},
        ]
        self.upcoming: list[dict[str, Any]] = []
        self.correct_otp = "1234"
        self.taken_slot_ids: set[str] = set()
        self.commit_fails = False
        self.reschedule_fails = False
        self.sms_works = True
        self.calls: list[tuple[str, Any]] = []
        self.holds: dict[str, dict[str, Any]] = {}
        self.released: list[str] = []
        self.cancelled: list[str] = []
        self.sms: list[str] = []
        self.whatsapp_works = True
        self.whatsapp: list[tuple[str, Any, Any]] = []
        self._next_id = 100

    # --- identity
    async def lookup_patient_and_eligibility(self, id_number: str) -> dict[str, Any]:
        self.calls.append(("lookup", id_number))
        patient = self.patients.get(id_number)
        if not patient:
            return {"found": False, "patient": None, "coverage": {"inforce": None}, "recent_visit": None}
        return {"found": True, "patient": patient, "coverage": self.coverage, "recent_visit": patient.get("recent_visit")}

    async def nphies_site_eligibility(self, id_number: str, specialty_id: str, service_date: str) -> dict[str, Any]:
        self.calls.append(("nphies", (specialty_id, service_date)))
        return {"siteEligibility": self.site_eligibility, "eligibility_ref": "ELIG-1"}

    async def send_otp(self, mobile: str) -> str:
        self.calls.append(("send_otp", mobile))
        return "challenge-1"

    async def verify_otp(self, challenge_id: str, code: str) -> bool:
        return code == self.correct_otp

    async def create_patient(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("create_patient", payload))
        return {"patient_id": "P-NEW", "mrn": "MRN-NEW"}

    # --- booking
    async def list_departments(self) -> list[dict[str, str]]:
        return list(self.departments)

    async def list_doctors(self, department_id: str) -> list[dict[str, str]]:
        return self.doctors

    async def get_available_slots(self, specialty_id, payer_type, doctor_id=None, preferred_date=None, *,
                                  doctor_ids=(), time_of_day=None, limit=2, exclude_slot_ids=frozenset()):
        self.calls.append(("slots", (specialty_id, payer_type, doctor_id, preferred_date)))
        out = [s for s in self.slots if s["slot_id"] not in exclude_slot_ids
               and (doctor_id is None or s["doctor_id"] == doctor_id)
               and (not doctor_ids or s["doctor_id"] in doctor_ids)
               and (not preferred_date or s["start_time"][:10] >= preferred_date)
               and _matches_time_of_day(s["start_time"], time_of_day)]
        return out[:limit]

    async def hold_slot(self, slot, patient, *, ttl_seconds=120, session_id="", language="en",
                        rescheduled_from=None, visit_type="new"):
        if slot["slot_id"] in self.taken_slot_ids:
            raise SlotUnavailableError("SLOT_NOT_AVAILABLE")
        self._next_id += 1
        hold_id = str(self._next_id)
        self.holds[hold_id] = {"slot": slot, "ttl": ttl_seconds, "rescheduled_from": rescheduled_from}
        self.calls.append(("hold", hold_id))
        return {"hold_id": hold_id}

    async def release_hold(self, hold_id: str) -> None:
        self.released.append(hold_id)

    async def commit_booking(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.commit_fails:
            raise SlotUnavailableError("HOLD_EXPIRED")
        self.calls.append(("commit", payload["hold_id"]))
        return {"appointment_id": payload["hold_id"], "reference": "VA-1"}

    async def reschedule_appointment(self, old_id: str, new_hold_id: str, mrn: str) -> dict[str, Any]:
        if self.reschedule_fails:
            raise SlotUnavailableError("HOLD_EXPIRED")
        self.calls.append(("reschedule", (old_id, new_hold_id)))
        self.cancelled.append(old_id)
        return {"appointment_id": new_hold_id, "reference": "VA-2"}

    async def cancel_appointment(self, appointment_id: str, reason: str, *, idempotency_key: Optional[str] = None):
        self.cancelled.append(appointment_id)
        self.calls.append(("cancel", (appointment_id, reason)))
        return {"cancelled": True}

    async def get_upcoming_appointments(self, mrn: str) -> list[dict[str, Any]]:
        return list(self.upcoming)

    async def send_sms_notification(self, mobile: str, template: str, data: dict[str, Any]) -> bool:
        if self.sms_works:
            self.sms.append(template)
        return self.sms_works

    async def send_whatsapp_notification(self, event, appointment, patient, *, consent, language="en") -> bool:
        self.whatsapp.append((event, appointment["appointment_id"], consent))
        return self.whatsapp_works and consent is True
