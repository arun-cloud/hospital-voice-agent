# HIS Gateway work the voice agent still needs

The agent (`his_client.py`) implements the spec's gateway contract. This table shows what
each method calls today and what the C# gateway (`HisGateway`) still has to provide.
When an endpoint is missing the agent never guesses: it hands the caller to reception
(or, for NPHIES, treats the visit as self-pay).

| Agent method | Gateway route | Status |
|---|---|---|
| `lookup_patient_and_eligibility` | `POST /api/v1/patients/lookup` | **Added** (local branch). Returns DOB. Stage-1 `coverage` is `null` until NPHIES is wired. |
| `nphies_site_eligibility` | `POST /api/v1/nphies/site-eligibility` | **Missing.** Agent falls back to CASH. |
| `send_otp` / `verify_otp` | `POST /api/v1/auth/send-otp`, `/auth/verify-otp` | Exists as a **stub** (fixed code `123456`, accepted in every environment, no SMS sent). |
| `create_patient` | `POST /api/v1/patients/register` | Exists. A second call by the same person (same ID, birth date and mobile) gets the same pending registration back; needs the updated `va_RegisterPatient` (local branch; SP to deploy). |
| `get_upcoming_appointments` | `GET /api/v1/appointments/upcoming` | Exists. Returns confirmed bookings only, with doctor and clinic names (local branch; SP to deploy). |
| `get_available_slots` | `GET /api/v1/doctors` + `GET /api/v1/slots/search` | Exists. No payer filter. |
| `hold_slot` | `POST /api/v1/appointments/book` | Exists: a `pending` booking with a reservation **is** the hold. `reservationMinutes` added (agent sends 2). |
| `release_hold` | `POST /api/v1/appointments/cancel` (reason `hold_released`) | Exists. Check `va_CancelBooking` accepts `pending` bookings. |
| `commit_booking` | `POST /api/v1/appointments/confirm` | **Added** (local branch) + `va_ConfirmBooking` SP to review and deploy. |
| `reschedule_appointment` | `POST /api/v1/appointments/reschedule` | **Added.** Atomic swap (`va_RescheduleBooking`). A same-day move also needs the updated `va_CreateAppointment` (local branch; SP to deploy). |
| `cancel_appointment` | `POST /api/v1/appointments/cancel` | Exists. |
| `send_whatsapp_notification` | `POST /api/v1/notifications/appointment` | **Development only** (mock sender, in-memory). Staging answers `sent: false`. Needs a table, the Meta sender and its webhook. |
| `send_sms_notification` | SMS provider (`NOTIFICATION_*` env) | Agent-side. Needs provider credentials. |

## Proposed contracts for the missing endpoints

### `POST /api/v1/nphies/site-eligibility`
Request: `{ "id_number": "1xxxxxxxxx", "specialty_id": "1", "service_date": "2026-12-10" }`
Response 200: `{ "siteEligibility": "eligible" | "out-network" | "not-covered" | "limit-exhausted", "eligibility_ref": "..." }`
Stage 1 belongs in `/patients/lookup`: fill `coverage: { "inforce": true|false, "payer": "...", "policy_expiry": "YYYY-MM-DD" }`.

### `POST /api/v1/appointments/reschedule` (atomic swap)
Request: `{ "old_appointment_id": 55, "new_hold_id": 901, "patient_id": "PAT-001" }` + `Idempotency-Key` header.
In one transaction: confirm the pending booking `new_hold_id` (must be unexpired and have
`Rescheduled_from = old_appointment_id`), then cancel `old_appointment_id` with reason `rescheduled`.
Response 200: `{ "appointment_id": 901, "booking_reference": "VA-..." }`; 409 `HOLD_EXPIRED` leaves both untouched.

### `POST /api/v1/patients/register`
Request: `{ "full_name", "date_of_birth": "YYYY-MM-DD", "mobile": "05XXXXXXXX", "national_id", "id_type", "pdpl_consent": true }`.
Must reject when `pdpl_consent` is false, or with 409 `DUPLICATE_PATIENT` when a file already exists for
the ID or a pending registration for it has another birth date or mobile.
`gender` and `nationality` are required by the current commented-out contract but the spec does
not collect them on the call: make them optional or derive them later at reception.
Response 201: `{ "patient_id", "mrn" }`.

### OTP
`send-otp` should generate a random 4-digit code, store it hashed with a 5-minute expiry, send it by
SMS and return `{ "challenge_id" }`. `verify-otp` should take `{ challenge_id, mobile, otp_code }`,
allow 3 attempts, and only accept the stub code in Development.

### Recent visit (follow-up shortcut)
Fill `recent_visit: { doctor_id, doctor_name, department_id, department_name, visit_date }` in
`/patients/lookup` (e.g. from `va_GetPreviousDoctor`) so the agent can offer a follow-up.
