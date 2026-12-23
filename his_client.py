"""
his_client.py
-------------
Async client for the hospital's C# HIS Gateway ("HisGateway") and the
NPHIES eligibility endpoints it fronts. All calls go through
`httpx.AsyncClient`.

It implements the gateway contract from the implementation spec
(`lookup_patient_and_eligibility`, `nphies_site_eligibility`, OTP, patient
creation, slots, hold / commit / reschedule / cancel, SMS) on top of the
gateway endpoints that exist today, and says plainly where it depends on an
endpoint that is not deployed yet.

Error model:
  - Transport failures, 5xx after retries, and endpoints that are not
    deployed raise `HISUnavailableError`. The FSM turns that into a
    HUMAN_RECEPTION_HANDOFF instead of crashing the call.
  - A slot that is taken between offer and hold raises `SlotUnavailableError`
    (the spec's "409 Conflict"), so the FSM can offer the next slot.
  - Registering an ID that is on file with other details raises
    `DuplicatePatientError`; the FSM sends the caller to reception.
  - Expected business outcomes (patient not found, wrong OTP, ...) are
    returned as values.

PII: request/response bodies are redacted before logging, IDs are masked
with `identifiers.mask_id`, and OTP codes are never logged.

Gateway mapping (HisGateway, /api/v1):
  lookup_patient_and_eligibility -> POST /patients/lookup        (NEW, see backend notes)
  nphies_site_eligibility        -> POST /nphies/site-eligibility (NEW; falls back to "unknown")
  send_otp / verify_otp          -> POST /auth/send-otp, /auth/verify-otp
  create_patient                 -> POST /patients/register      (same caller again -> same pending registration)
  get_upcoming_appointments      -> GET  /appointments/upcoming
  get_available_slots            -> GET  /doctors + GET /slots/search (per doctor, per day)
  hold_slot                      -> POST /appointments/book (creates a 'pending' booking whose
                                    reservation expires: the gateway's own hold mechanism)
  release_hold                   -> POST /appointments/cancel (reason "hold_released")
  commit_booking                 -> POST /appointments/confirm   (NEW)
  reschedule_appointment         -> POST /appointments/reschedule (NEW; client-side fallback)
  cancel_appointment             -> POST /appointments/cancel
  send_whatsapp_notification     -> POST /notifications/appointment (mock sender, Development only)
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any, Optional
from zoneinfo import ZoneInfo

import httpx

from config import HISConfig, LIMITS, PII_LOG_REDACT_FIELDS, load_his_config, load_notification_config
from identifiers import mask_id

RIYADH_TZ = ZoneInfo("Asia/Riyadh")

logger = logging.getLogger("his_client")


# --------------------------------------------------------------------------- #
# Errors & result envelope
# --------------------------------------------------------------------------- #

class HISUnavailableError(Exception):
    """The gateway is unreachable, erroring after retries, or the endpoint a
    step needs is not deployed. The FSM routes this to human reception."""


class SlotUnavailableError(Exception):
    """The slot was taken (or is being booked) by someone else."""

    def __init__(self, code: str, message: str = ""):
        super().__init__(message or code)
        self.code = code


class DuplicatePatientError(Exception):
    """The ID already belongs to a file or pending registration that does not
    match what the caller gave (409 DUPLICATE_PATIENT). Not an outage."""


SLOT_CONFLICT_CODES = frozenset({"SLOT_NOT_AVAILABLE", "SLOT_BUSY", "SLOT_UNAVAILABLE"})


@dataclass
class HISResult:
    ok: bool
    data: Any = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    status_code: int = 200

    @staticmethod
    def success(data: Any, status_code: int = 200) -> "HISResult":
        return HISResult(ok=True, data=data, status_code=status_code)

    @staticmethod
    def failure(error_code: str, error_message: str, status_code: int = 400) -> "HISResult":
        return HISResult(
            ok=False, error_code=error_code, error_message=error_message, status_code=status_code
        )

    @property
    def endpoint_missing(self) -> bool:
        """ASP.NET returns a bare 404/405 (no JSON error code) for routes that
        are not mapped, e.g. endpoints still commented out in Program.cs."""
        return (not self.ok) and self.status_code in (404, 405) and self.error_code == str(self.status_code)


def _redact(payload: Any) -> Any:
    """Copy of `payload` with PII fields masked, for safe logging."""
    if isinstance(payload, list):
        return [_redact(item) for item in payload]
    if not isinstance(payload, dict):
        return payload
    redacted = {}
    for key, value in payload.items():
        if key in PII_LOG_REDACT_FIELDS and value is not None:
            redacted[key] = "***REDACTED***"
        else:
            redacted[key] = _redact(value)
    return redacted


def _get(raw: dict[str, Any], *names: str, default: Any = None) -> Any:
    """Read a field that the gateway may serialize in snake_case, camelCase
    or PascalCase."""
    for name in names:
        if name in raw and raw[name] is not None:
            return raw[name]
    lowered = {k.lower(): v for k, v in raw.items()}
    for name in names:
        value = lowered.get(name.lower().replace("_", ""))
        if value is None:
            value = lowered.get(name.lower())
        if value is not None:
            return value
    return default


def _combine_date_time(day: Any, time_of_day: Any) -> Optional[str]:
    """Gateway sends {date: '2026-11-30T00:00:00', startTime: '09:15:00'}.
    Returns 'YYYY-MM-DDTHH:MM' (Riyadh local time)."""
    if not day:
        return None
    day_str = str(day)[:10]
    if time_of_day is None:
        text = str(day)
        return text[:16] if "T" in text and text[11:16] != "00:00" else None
    return f"{day_str}T{str(time_of_day)[:5]}"


def parse_local(iso_local: str) -> datetime:
    """'YYYY-MM-DDTHH:MM' Riyadh local time -> aware datetime."""
    return datetime.fromisoformat(iso_local[:16]).replace(tzinfo=RIYADH_TZ)


def riyadh_now() -> datetime:
    return datetime.now(RIYADH_TZ)


# --------------------------------------------------------------------------- #
# HIS Client
# --------------------------------------------------------------------------- #

class HISClient:
    """Async wrapper around the hospital's C# HIS Gateway REST API."""

    def __init__(self, config: Optional[HISConfig] = None, *, transport: Optional[httpx.AsyncBaseTransport] = None):
        self._config = config or load_his_config()
        self._http = httpx.AsyncClient(
            base_url=self._config.base_url,
            timeout=self._config.timeout_seconds,
            transport=transport,
        )
        self._access_token: Optional[str] = None
        self._token_expires_at: float = 0.0
        self._token_lock = asyncio.Lock()
        # challenge_id -> mobile (the gateway's OTP API is keyed by mobile).
        self._otp_challenges: dict[str, str] = {}
        # Doctors per department, cached for the life of the call.
        self._doctor_cache: dict[str, list[dict[str, str]]] = {}

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "HISClient":
        return self

    async def __aexit__(self, *exc_info) -> None:
        await self.aclose()

    # ------------------------------------------------------------------- #
    # Auth
    # ------------------------------------------------------------------- #

    async def _ensure_token(self) -> str:
        async with self._token_lock:
            now = time.monotonic()
            if self._access_token and now < (
                self._token_expires_at - self._config.token_refresh_margin_seconds
            ):
                return self._access_token

            try:
                resp = await self._http.post(
                    "/oauth/token",
                    data={
                        "grant_type": "client_credentials",
                        "client_id": self._config.client_id,
                        "client_secret": self._config.client_secret,
                    },
                )
                resp.raise_for_status()
                payload = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                raise HISUnavailableError(f"HIS auth failed: {type(exc).__name__}") from exc

            token = payload.get("access_token")
            expires_in = payload.get("expires_in", 3600)
            if not token:
                raise HISUnavailableError("HIS auth response missing access_token")

            self._access_token = token
            self._token_expires_at = time.monotonic() + float(expires_in)
            return token

    async def _auth_headers(self) -> dict[str, str]:
        if not self._config.auth_enabled:
            return {}
        token = await self._ensure_token()
        return {"Authorization": f"Bearer {token}"}

    # ------------------------------------------------------------------- #
    # Core request wrapper: retries transient failures, never retries 4xx.
    # ------------------------------------------------------------------- #

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> HISResult:
        last_exc: Optional[Exception] = None

        for attempt in range(self._config.max_retries + 1):
            try:
                headers = await self._auth_headers()
                if idempotency_key:
                    headers["Idempotency-Key"] = idempotency_key

                resp = await self._http.request(
                    method, path, json=json_body, params=params, headers=headers
                )

                if resp.status_code == 401 and attempt == 0 and self._config.auth_enabled:
                    self._access_token = None
                    continue

                if 400 <= resp.status_code < 500:
                    try:
                        body = resp.json()
                    except ValueError:
                        body = {}
                    if not isinstance(body, dict):
                        body = {}
                    code = str(body.get("code") or resp.status_code)
                    logger.warning(
                        "HIS API rejected %s %s [%s] code=%s",
                        method, path, resp.status_code, code,
                    )
                    return HISResult.failure(
                        error_code=code,
                        error_message=str(body.get("message") or "Request rejected by HIS API"),
                        status_code=resp.status_code,
                    )

                resp.raise_for_status()
                try:
                    data = resp.json() if resp.content else None
                except ValueError as exc:
                    raise HISUnavailableError(f"HIS API returned non-JSON for {method} {path}") from exc
                return HISResult.success(data, status_code=resp.status_code)

            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                logger.warning(
                    "HIS API transient error on attempt %d/%d for %s %s: %s",
                    attempt + 1, self._config.max_retries + 1, method, path, type(exc).__name__,
                )
                if attempt < self._config.max_retries:
                    await asyncio.sleep(self._config.retry_backoff_seconds * (attempt + 1))
                    continue

        raise HISUnavailableError(
            f"HIS API unavailable after {self._config.max_retries + 1} attempts "
            f"for {method} {path}: {type(last_exc).__name__ if last_exc else 'unknown'}"
        )

    @staticmethod
    def _require_endpoint(result: HISResult, what: str) -> None:
        if result.endpoint_missing:
            raise HISUnavailableError(f"Gateway endpoint for {what} is not deployed")

    # ------------------------------------------------------------------- #
    # Identity (Stage-1 NPHIES included)
    # ------------------------------------------------------------------- #

    async def lookup_patient_and_eligibility(self, id_number: str) -> dict[str, Any]:
        """Combined HIS lookup + Stage-1 NPHIES discovery by ID number.

        Returns {"found": bool, "patient": {...} | None,
                 "coverage": {"inforce": bool | None, "payer": str | None},
                 "recent_visit": {...} | None}
        """
        logger.info("HIS patient lookup for id=%s", mask_id(id_number))
        result = await self._request(
            "POST", "/api/v1/patients/lookup", json_body={"id_number": id_number}
        )
        if not result.ok:
            if result.error_code == "PATIENT_NOT_FOUND":
                return {"found": False, "patient": None, "coverage": {"inforce": None}, "recent_visit": None}
            self._require_endpoint(result, "patient lookup")
            raise HISUnavailableError(f"Patient lookup rejected: {result.error_code}")

        raw = result.data or {}
        patient_raw = _get(raw, "patient", default=raw) or {}
        dob = _get(patient_raw, "date_of_birth", "dateOfBirth")
        patient = {
            "patient_id": str(_get(patient_raw, "patient_id", "id", default="")),
            "mrn": str(_get(patient_raw, "mrn", default="") or ""),
            "full_name": str(_get(patient_raw, "full_name", "fullName", default="") or ""),
            "mobile": str(_get(patient_raw, "mobile", default="") or ""),
            "date_of_birth": str(dob)[:10] if dob else None,
            "id_type": _get(patient_raw, "id_type", "idType"),
        }
        coverage_raw = _get(raw, "coverage", default={}) or {}
        coverage = {
            "inforce": _get(coverage_raw, "inforce"),
            "payer": _get(coverage_raw, "payer", "payer_name"),
            "policy_expiry": _get(coverage_raw, "policy_expiry", "policyExpiry"),
        }
        recent_raw = _get(raw, "recent_visit", "recentVisit")
        recent_visit = None
        if isinstance(recent_raw, dict):
            recent_visit = {
                "doctor_id": str(_get(recent_raw, "doctor_id", "doctorId", default="")),
                "doctor_name": str(_get(recent_raw, "doctor_name", "doctorName", default="")),
                "department_id": str(_get(recent_raw, "department_id", "departmentId", default="")),
                "department_name": str(_get(recent_raw, "department_name", "departmentName", default="")),
                "visit_date": str(_get(recent_raw, "visit_date", "visitDate", default=""))[:10],
            }
        return {"found": True, "patient": patient, "coverage": coverage, "recent_visit": recent_visit}

    async def nphies_site_eligibility(
        self, id_number: str, specialty_id: str, service_date: str
    ) -> dict[str, Any]:
        """Stage-2 NPHIES check. Never raises: when NPHIES cannot answer, the
        result is siteEligibility='unknown', which the FSM treats as CASH."""
        try:
            result = await self._request(
                "POST",
                "/api/v1/nphies/site-eligibility",
                json_body={"id_number": id_number, "specialty_id": specialty_id, "service_date": service_date},
            )
        except HISUnavailableError as exc:
            logger.warning("NPHIES site eligibility unavailable: %s", exc)
            return {"siteEligibility": "unknown", "eligibility_ref": None}
        if not result.ok:
            if result.endpoint_missing:
                logger.warning("NPHIES site-eligibility endpoint not deployed; defaulting to CASH")
            return {"siteEligibility": "unknown", "eligibility_ref": None}
        raw = result.data or {}
        return {
            "siteEligibility": str(_get(raw, "siteEligibility", "site_eligibility", default="unknown")),
            "eligibility_ref": _get(raw, "eligibility_ref", "eligibilityRef"),
        }

    # ------------------------------------------------------------------- #
    # OTP
    # ------------------------------------------------------------------- #

    async def send_otp(self, mobile: str) -> str:
        """Send an SMS OTP. Returns a challenge id for verify_otp."""
        result = await self._request("POST", "/api/v1/auth/send-otp", json_body={"mobile": mobile})
        if not result.ok:
            self._require_endpoint(result, "send OTP")
            raise HISUnavailableError(f"OTP send rejected: {result.error_code}")
        raw = result.data or {}
        challenge_id = str(_get(raw, "challenge_id", "challengeId", default="") or uuid.uuid4())
        self._otp_challenges[challenge_id] = mobile
        logger.info("OTP sent (challenge %s)", challenge_id[:8])
        return challenge_id

    async def verify_otp(self, challenge_id: str, code: str) -> bool:
        mobile = self._otp_challenges.get(challenge_id)
        if mobile is None:
            raise HISUnavailableError("Unknown OTP challenge")
        result = await self._request(
            "POST",
            "/api/v1/auth/verify-otp",
            json_body={"mobile": mobile, "otp_code": code, "challenge_id": challenge_id},
        )
        if result.ok:
            return bool(_get(result.data or {}, "verified", default=True))
        if result.error_code in ("INVALID_OTP", "OTP_EXPIRED"):
            return False
        self._require_endpoint(result, "verify OTP")
        raise HISUnavailableError(f"OTP verify rejected: {result.error_code}")

    # ------------------------------------------------------------------- #
    # New patient
    # ------------------------------------------------------------------- #

    async def create_patient(self, payload: dict[str, Any]) -> dict[str, Any]:
        """payload: full_name, date_of_birth (YYYY-MM-DD), mobile, national_id,
        id_type, pdpl_consent (bool). Returns {"patient_id", "mrn"}. Raises
        DuplicatePatientError when the ID is on file with other details."""
        result = await self._request("POST", "/api/v1/patients/register", json_body=payload)
        if not result.ok:
            self._require_endpoint(result, "create patient")
            if result.error_code == "DUPLICATE_PATIENT":
                raise DuplicatePatientError("ID is already on file with other details")
            raise HISUnavailableError(f"Create patient rejected: {result.error_code}")
        raw = result.data or {}
        return {
            "patient_id": str(_get(raw, "patient_id", "id", default="")),
            "mrn": str(_get(raw, "mrn", default="")),
        }

    # ------------------------------------------------------------------- #
    # Departments / doctors / slots
    # ------------------------------------------------------------------- #

    async def list_departments(self) -> list[dict[str, str]]:
        result = await self._request("GET", "/api/v1/departments")
        if not result.ok:
            self._require_endpoint(result, "departments")
            raise HISUnavailableError(f"Department list rejected: {result.error_code}")
        raw = result.data or []
        items = raw.get("departments", []) if isinstance(raw, dict) else raw
        departments = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            dept_id = _get(item, "department_id", "departmentId")
            name = _get(item, "department_name", "departmentName", "name")
            if dept_id and name:
                departments.append({"department_id": str(dept_id), "department_name": str(name)})
        return departments

    async def list_doctors(self, department_id: str) -> list[dict[str, str]]:
        if department_id in self._doctor_cache:
            return self._doctor_cache[department_id]
        result = await self._request("GET", "/api/v1/doctors", params={"department_id": department_id})
        if not result.ok:
            self._require_endpoint(result, "doctors")
            raise HISUnavailableError(f"Doctor list rejected: {result.error_code}")
        raw = result.data or []
        items = raw.get("doctors", []) if isinstance(raw, dict) else raw
        doctors = []
        for item in items if isinstance(items, list) else []:
            if isinstance(item, dict) and _get(item, "doctor_id", "doctorId"):
                doctors.append({
                    "doctor_id": str(_get(item, "doctor_id", "doctorId")),
                    "doctor_name": str(_get(item, "doctor_name", "doctorName", default="")),
                    "department_id": str(_get(item, "department_id", "departmentId", default=department_id)),
                })
        self._doctor_cache[department_id] = doctors
        return doctors

    async def find_doctor(self, doctor_id: str, department_id: Optional[str] = None) -> Optional[dict[str, str]]:
        """Resolve a doctor (name + department) by id. Upcoming appointments
        from the gateway carry only the doctor code, so reschedule needs this
        to search and book with the same doctor."""
        if department_id:
            match = next((d for d in await self.list_doctors(department_id) if d["doctor_id"] == doctor_id), None)
            if match:
                return match
        for dept in await self.list_departments():
            match = next(
                (d for d in await self.list_doctors(dept["department_id"]) if d["doctor_id"] == doctor_id), None
            )
            if match:
                return match
        return None

    async def _search_doctor_day(self, doctor: dict[str, str], day: date) -> list[dict[str, Any]]:
        result = await self._request(
            "GET",
            "/api/v1/slots/search",
            params={"doctor_id": doctor["doctor_id"], "appointmentDate": day.isoformat()},
        )
        if not result.ok:
            # 400 here means the gateway rejected this doctor id; skip the doctor.
            self._require_endpoint(result, "slot search")
            return []
        raw = result.data or []
        items = raw.get("slots", []) if isinstance(raw, dict) else raw
        slots = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            if _get(item, "isAvailable", "is_available", default=True) is False:
                continue
            start = _combine_date_time(_get(item, "date", default=day.isoformat()), _get(item, "startTime", "start_time"))
            if not start:
                continue
            end = _get(item, "endTime", "end_time")
            slots.append({
                "slot_id": f"{doctor['doctor_id']}|{start}",
                "doctor_id": doctor["doctor_id"],
                "doctor_name": doctor.get("doctor_name", ""),
                "department_id": doctor.get("department_id", ""),
                "start_time": start,
                "end_time": str(end)[:5] if end else None,
            })
        return slots

    async def _search_clinic_day(
        self, doctors: list[dict[str, str]], day: date, deadline: float
    ) -> tuple[list[dict[str, Any]], int]:
        """Open slots of all `doctors` on `day`, a few doctors at a time.
        Returns (slots, doctors that could not be checked). One slow or
        failing doctor must not lose the others; raises only if none answered."""
        gate = asyncio.Semaphore(LIMITS.slot_search_concurrency)

        async def search(doctor: dict[str, str]) -> list[dict[str, Any]]:
            async with gate:
                return await self._search_doctor_day(doctor, day)

        tasks = [asyncio.create_task(search(d)) for d in doctors]
        try:
            await asyncio.wait(tasks, timeout=max(0.0, deadline - time.monotonic()))
        finally:
            for task in tasks:
                task.cancel()  # no effect on finished searches
            results = await asyncio.gather(*tasks, return_exceptions=True)

        slots: list[dict[str, Any]] = []
        unchecked = 0
        for result in results:
            if isinstance(result, (HISUnavailableError, asyncio.CancelledError)):
                unchecked += 1
            elif isinstance(result, BaseException):
                raise result
            else:
                slots.extend(result)
        if unchecked:
            logger.warning("Slot search %s: %d of %d doctors could not be checked", day, unchecked, len(doctors))
        if unchecked == len(doctors):
            raise HISUnavailableError("Slot search failed for every doctor")
        return slots, unchecked

    async def get_available_slots(
        self,
        specialty_id: str,
        payer_type: str,
        doctor_id: Optional[str] = None,
        preferred_date: Optional[str] = None,
        *,
        doctor_ids: tuple[str, ...] = (),
        time_of_day: Optional[str] = None,
        limit: int = LIMITS.max_slot_offers,
        exclude_slot_ids: frozenset[str] = frozenset(),
    ) -> list[dict[str, Any]]:
        """Earliest open slots from `preferred_date` (default today), looking
        up to LIMITS.slot_search_days ahead. Checks every doctor in the clinic,
        or only `doctor_ids` / `doctor_id` when given. The gateway has no payer
        filter yet, so `payer_type` is accepted but not applied.

        An empty list means every doctor was checked and nothing is open; if
        some could not be checked in time it raises HISUnavailableError."""
        if doctor_ids:
            doctors = [d for d in await self.list_doctors(specialty_id) if d["doctor_id"] in doctor_ids]
        elif doctor_id:
            doctor = await self.find_doctor(doctor_id, specialty_id)
            if doctor is None:
                # Booking needs the doctor's department code; without it we cannot hold a slot.
                raise HISUnavailableError("Doctor not found in any department")
            doctors = [doctor]
        else:
            doctors = await self.list_doctors(specialty_id)
        if not doctors:
            return []

        today = riyadh_now().date()
        start_day = today
        if preferred_date:
            try:
                start_day = max(today, date.fromisoformat(preferred_date[:10]))
            except ValueError:
                start_day = today

        now = riyadh_now()
        deadline = time.monotonic() + LIMITS.slot_search_budget_seconds
        unchecked = 0
        for offset in range(LIMITS.slot_search_days):
            day = start_day + timedelta(days=offset)
            slots, missed = await self._search_clinic_day(doctors, day, deadline)
            unchecked += missed
            candidates = [
                s for s in slots
                if s["slot_id"] not in exclude_slot_ids
                and parse_local(s["start_time"]) > now
                and _matches_time_of_day(s["start_time"], time_of_day)
            ]
            if candidates:
                candidates.sort(key=lambda s: s["start_time"])
                return _spread_by_doctor(candidates, limit)
        if unchecked:
            raise HISUnavailableError("No open slot found, but some doctors could not be checked")
        return []

    # ------------------------------------------------------------------- #
    # Hold / commit / reschedule / cancel
    # ------------------------------------------------------------------- #

    async def hold_slot(
        self,
        slot: dict[str, Any],
        patient: dict[str, Any],
        *,
        ttl_seconds: int = LIMITS.slot_hold_duration_seconds,
        session_id: str = "",
        language: str = "en",
        rescheduled_from: Optional[str] = None,
        visit_type: str = "new",
    ) -> dict[str, Any]:
        """Soft-lock a slot. The gateway's hold is a 'pending' booking whose
        reservation expires after `ReservationMinutes`; commit_booking turns
        it into a confirmed booking and release_hold cancels it."""
        start = parse_local(slot["start_time"])
        end_time = slot.get("end_time") or (start + timedelta(minutes=15)).strftime("%H:%M")
        body: dict[str, Any] = {
            "bookingRequestId": str(uuid.uuid4()),
            "patientId": patient.get("patient_id") or None,
            "patientMRN": patient.get("mrn") or None,
            "patientName": patient.get("full_name") or "",
            "mobileNo": patient.get("mobile") or "",
            "nationalId": patient.get("id_number") or None,
            "departmentCode": int(slot["department_id"]),
            "doctorCode": int(slot["doctor_id"]),
            "appointmentDate": start.strftime("%Y-%m-%d"),
            "slotStartTime": start.strftime("%H:%M:00"),
            "slotEndTime": f"{end_time[:5]}:00",
            "visit_Type": visit_type,
            "language": "ar" if language.startswith("ar") else "en",
            "callSessionId": session_id or None,
            "reservationMinutes": max(1, math.ceil(ttl_seconds / 60)),
        }
        if rescheduled_from:
            body["rescheduled_from"] = int(rescheduled_from)

        result = await self._request("POST", "/api/v1/appointments/book", json_body=body)
        if not result.ok:
            if result.status_code == 409 or (result.error_code or "") in SLOT_CONFLICT_CODES:
                raise SlotUnavailableError(result.error_code or "SLOT_NOT_AVAILABLE", result.error_message or "")
            self._require_endpoint(result, "slot hold")
            raise HISUnavailableError(f"Slot hold rejected: {result.error_code}")

        raw = result.data or {}
        if _get(raw, "success", default=True) is False:
            code = str(_get(raw, "errorCode", "error_code", default="ERROR"))
            if code in SLOT_CONFLICT_CODES or code == "DUPLICATE_BOOKING":
                raise SlotUnavailableError(code, str(_get(raw, "message", default="")))
            raise HISUnavailableError(f"Slot hold failed: {code}")

        hold_id = _get(raw, "bookingId", "booking_id", "hold_id")
        if hold_id is None:
            raise HISUnavailableError("Gateway did not return a booking id for the hold")
        logger.info("Slot held (hold %s, ttl %ss)", hold_id, ttl_seconds)
        return {
            "hold_id": str(hold_id),
            "reference": _get(raw, "bookingReference", "booking_reference"),
            "expires_at": _get(raw, "reservationExpiresAt", "reservation_expires_at"),
        }

    async def release_hold(self, hold_id: str) -> None:
        """Best effort; the reservation also lapses server-side."""
        try:
            result = await self._request(
                "POST",
                "/api/v1/appointments/cancel",
                json_body={"appointment_id": int(hold_id), "reason": "hold_released"},
                idempotency_key=f"release-{hold_id}",
            )
            if not result.ok:
                logger.warning("Release of hold %s rejected: %s", hold_id, result.error_code)
        except (HISUnavailableError, ValueError) as exc:
            logger.warning("Release of hold %s failed: %s", hold_id, exc)

    async def commit_booking(self, payload: dict[str, Any]) -> dict[str, Any]:
        """payload: {"hold_id", "idempotency_key"}. Confirms the held booking."""
        hold_id = payload["hold_id"]
        result = await self._request(
            "POST",
            "/api/v1/appointments/confirm",
            json_body={"appointment_id": int(hold_id)},
            idempotency_key=payload.get("idempotency_key") or f"confirm-{hold_id}",
        )
        if not result.ok:
            if (result.error_code or "") in ("HOLD_EXPIRED", "SLOT_NOT_AVAILABLE", "BOOKING_NOT_PENDING"):
                raise SlotUnavailableError(result.error_code or "HOLD_EXPIRED", result.error_message or "")
            self._require_endpoint(result, "booking confirmation")
            raise HISUnavailableError(f"Booking confirmation rejected: {result.error_code}")
        raw = result.data or {}
        return {
            "appointment_id": str(_get(raw, "appointment_id", "bookingId", default=hold_id)),
            "reference": _get(raw, "booking_reference", "bookingReference", "reference"),
        }

    async def reschedule_appointment(
        self, old_appointment_id: str, new_hold_id: str, mrn: str
    ) -> dict[str, Any]:
        """Atomic swap: the old appointment is cancelled only after the new
        one is confirmed. Uses the gateway's /appointments/reschedule when it
        exists (one DB transaction); otherwise confirm-new-then-cancel-old."""
        idem = f"reschedule-{old_appointment_id}-{new_hold_id}"
        result = await self._request(
            "POST",
            "/api/v1/appointments/reschedule",
            json_body={
                "old_appointment_id": int(old_appointment_id),
                "new_hold_id": int(new_hold_id),
                "patient_id": mrn,
            },
            idempotency_key=idem,
        )
        if result.ok:
            raw = result.data or {}
            return {
                "appointment_id": str(_get(raw, "appointment_id", "new_appointment_id", default=new_hold_id)),
                "reference": _get(raw, "booking_reference", "bookingReference"),
                "reconciliation_needed": False,
            }
        if not result.endpoint_missing:
            if (result.error_code or "") in ("HOLD_EXPIRED", "SLOT_NOT_AVAILABLE"):
                raise SlotUnavailableError(result.error_code or "HOLD_EXPIRED", result.error_message or "")
            raise HISUnavailableError(f"Reschedule rejected: {result.error_code}")

        # Fallback: confirm the new booking first; never touch the old one
        # unless that succeeded.
        logger.info("Reschedule endpoint not deployed; using confirm-then-cancel fallback")
        new_booking = await self.commit_booking({"hold_id": new_hold_id, "idempotency_key": f"{idem}-new"})
        cancel = await self.cancel_appointment(old_appointment_id, "rescheduled", idempotency_key=f"{idem}-old")
        if not cancel.get("cancelled"):
            logger.error(
                "Reschedule reconciliation needed: new appointment %s confirmed but old %s not cancelled",
                new_booking["appointment_id"], old_appointment_id,
            )
        return {**new_booking, "reconciliation_needed": not cancel.get("cancelled")}

    async def cancel_appointment(
        self, appointment_id: str, reason: str, *, idempotency_key: Optional[str] = None
    ) -> dict[str, Any]:
        result = await self._request(
            "POST",
            "/api/v1/appointments/cancel",
            json_body={"appointment_id": int(appointment_id), "reason": reason or "patient_requested"},
            idempotency_key=idempotency_key or f"cancel-{appointment_id}",
        )
        if not result.ok:
            if result.error_code == "APPOINTMENT_NOT_FOUND":
                return {"cancelled": False, "error": result.error_code}
            self._require_endpoint(result, "cancel")
            raise HISUnavailableError(f"Cancel rejected: {result.error_code}")
        return {"cancelled": True, "appointment_id": str(appointment_id)}

    async def get_upcoming_appointments(self, mrn: str) -> list[dict[str, Any]]:
        """Upcoming (future, confirmed) appointments, nearest first.
        `mrn` is the gateway's patient id (the key va_Appointments uses)."""
        result = await self._request(
            "GET", "/api/v1/appointments/upcoming", params={"patient_id": mrn, "limit": 5}
        )
        if not result.ok:
            self._require_endpoint(result, "upcoming appointments")
            raise HISUnavailableError(f"Upcoming appointments rejected: {result.error_code}")
        raw = result.data or []
        items = raw.get("appointments", []) if isinstance(raw, dict) else raw
        now = riyadh_now()
        appointments = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            status = str(_get(item, "bookingStatus", "booking_status", "status", default="")).lower()
            # "pending" is an unfinished slot hold, not an appointment.
            if status in ("pending", "cancelled", "canceled", "no_show", "completed", "expired"):
                continue
            start = _combine_date_time(
                _get(item, "appointmentDate", "appointment_date"),
                _get(item, "slotStartTime", "slot_start_time"),
            )
            if not start or parse_local(start) <= now:
                continue
            appointments.append({
                "appointment_id": str(_get(item, "bookingId", "booking_id", "appointment_id")),
                "doctor_id": str(_get(item, "doctorId", "doctorCode", "doctor_id", default="")),
                "doctor_name": str(_get(item, "doctorName", "doctor_name", default="")),
                "department_id": str(_get(item, "departmentCode", "departmentId", "department_id", default="")),
                "department_name": str(_get(item, "departmentName", "department_name", default="")),
                "start_time": start,
                "status": status,
            })
        appointments.sort(key=lambda a: a["start_time"])
        return appointments

    # ------------------------------------------------------------------- #
    # WhatsApp (sent by the gateway)
    # ------------------------------------------------------------------- #

    async def send_whatsapp_notification(
        self, event: str, appointment: dict[str, Any], patient: dict[str, Any], *,
        consent: Optional[bool], language: str = "en",
    ) -> bool:
        """True only if the message was sent. `consent` is the caller's answer on this
        call, or None if they were not asked. Best effort: a failure here must never
        undo a committed booking."""
        body = {
            "event": event,
            "appointment_id": int(appointment["appointment_id"]),
            "patient_id": patient.get("patient_id") or patient.get("mrn") or "",
            "patient_name": patient.get("full_name"),
            "mobile": patient.get("mobile") or "",
            "consent": consent,
            "language": "ar" if language.startswith("ar") else "en",
            "booking_reference": appointment.get("reference"),
            "doctor_name": appointment.get("doctor_name"),
            "start_time": appointment.get("start_time"),
        }
        try:
            result = await asyncio.wait_for(
                self._request("POST", "/api/v1/notifications/appointment", json_body=body),
                timeout=LIMITS.whatsapp_timeout_seconds,
            )
        except (HISUnavailableError, asyncio.TimeoutError) as exc:
            logger.warning("WhatsApp '%s' not sent: %s", event, type(exc).__name__)
            return False
        data = result.data if result.ok and isinstance(result.data, dict) else {}
        if data.get("sent") is not True:
            logger.info("WhatsApp '%s' not sent: %s", event, data.get("reason") or result.error_code)
            return False
        return True

    # ------------------------------------------------------------------- #
    # SMS
    # ------------------------------------------------------------------- #

    async def send_sms_notification(self, mobile: str, template: str, data: dict[str, Any]) -> bool:
        """Best effort. A failed SMS must never undo a committed booking."""
        if not mobile:
            return False
        try:
            cfg = load_notification_config()
        except RuntimeError:
            logger.error("Notification config missing; SMS '%s' not sent (transaction still valid)", template)
            return False
        body = render_sms(template, data)
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.post(
                    f"{cfg.api_base_url}/messages",
                    headers={"Authorization": f"Bearer {cfg.api_key}"},
                    json={"to": mobile, "from": cfg.sender_id, "body": body},
                )
                resp.raise_for_status()
            return True
        except httpx.HTTPError as exc:
            logger.warning("SMS '%s' dispatch failed: %s", template, type(exc).__name__)
            return False


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _matches_time_of_day(start_iso: str, time_of_day: Optional[str]) -> bool:
    if not time_of_day or time_of_day == "any":
        return True
    hour = int(start_iso[11:13])
    if time_of_day == "morning":
        return hour < 12
    if time_of_day == "afternoon":
        return 12 <= hour < 17
    if time_of_day == "evening":
        return hour >= 17
    return True


def _spread_by_doctor(sorted_slots: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Earliest slots, preferring different start times so the two offers are
    meaningfully different choices."""
    picked: list[dict[str, Any]] = []
    seen_times: set[str] = set()
    for slot in sorted_slots:
        if slot["start_time"] in seen_times:
            continue
        picked.append(slot)
        seen_times.add(slot["start_time"])
        if len(picked) >= limit:
            break
    return picked


_SMS_TEMPLATES: dict[str, dict[str, str]] = {
    "booking_confirmed": {
        "en": "Your appointment with {doctor} on {when} is confirmed. Ref: {reference}.",
        "ar": "تم تأكيد موعدك مع {doctor} بتاريخ {when}. رقم المرجع: {reference}.",
    },
    "appointment_rescheduled": {
        "en": "Your appointment has been moved to {when} with {doctor}. Ref: {reference}.",
        "ar": "تم تغيير موعدك إلى {when} مع {doctor}. رقم المرجع: {reference}.",
    },
    "appointment_cancelled": {
        "en": "Your appointment on {when} has been cancelled.",
        "ar": "تم إلغاء موعدك بتاريخ {when}.",
    },
}


def render_sms(template: str, data: dict[str, Any]) -> str:
    lang = "ar" if str(data.get("language", "en")).startswith("ar") else "en"
    text = _SMS_TEMPLATES.get(template, {}).get(lang, "")
    values = {"doctor": "", "when": "", "reference": "", **{k: v or "" for k, v in data.items()}}
    return text.format(**values)
