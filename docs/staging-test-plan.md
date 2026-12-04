# Staging test plan: `claude/spec-fsm`

This plan checks the rebuilt voice-agent flow against the **Staging** gateway, which talks to the
real HIS database. Nothing in it has been run yet. Work through the phases in order. If any step
fails, stop and roll back (section 2.4).

> Staging writes real rows to `dbo.VA_Appointments`. Use only the test patients you pick in 1.2,
> and run the cleanup in section 6 when you finish.

---

## 1. Before you start

### 1.1 Branches
| Repo | Branch | Commits |
|---|---|---|
| hospital-voice-agent-frontend | `claude/spec-fsm` | Drop ML/TA, then the FSM rebuild |
| hospital-voice-agent-backend | `claude/spec-fsm` | Lookup + confirm endpoints, SP scripts |

### 1.2 Test data to pick (write the values down; do not commit them)
| Name | What you need | Used in |
|---|---|---|
| **P1** | A test patient with a valid 10-digit ID, a known DOB, a mobile you can receive SMS on, and **no** appointments in the next 24 h | Booking, reschedule, cancel |
| **P2** | A test patient with a confirmed appointment **less than 24 h** away | Cutoff |
| **P3** | A test patient whose DOB is empty (`Birthday` NULL) | DOB missing → OTP |
| **NEW** | A valid 10-digit ID that is **not** in `dbo.Patient` (for example from `tests/fakes.py::make_valid_id`) | New patient |
| **DEPT** | A department whose doctors have shifts in the next 14 days | Booking |

Check that P1's ID passes the Luhn check:
```bash
python -c "from identifiers import validate_saudi_id; print(validate_saudi_id('<P1 ID>'))"
```

### 1.3 Things to confirm in the database first
1. `va_CancelBooking` accepts **pending** bookings. The agent releases a hold by cancelling the
   pending booking with the reason `hold_released`.
2. Every `CHECK` constraint on `VA_Appointments` allows `BookingStatus = 'confirmed'` and a
   non-NULL `ReceptionConfirmedAt`.
3. Decide whether voice bookings should become `confirmed` straight away, or stay `pending` until
   reception reviews them. `va_ConfirmBooking` (2.2) does the former. To get the latter, change its
   `UPDATE` so it only clears `ReservationExpiresAt`.

---

## 2. Database changes (DBA)

### 2.1 Back up the current definitions
In SSMS, use **Script Procedure as → CREATE To → File** for:
- `dbo.va_GetUpcomingAppointments`
- `dbo.va_CreateAppointment` (not changed, but kept for reference)

Save these files outside the repo. They are your rollback.

### 2.2 Deploy, in this order
| # | Script | Change | Risk |
|---|---|---|---|
| 1 | `Database/StoredProcedures/GetUpcomingAppointments.sql` | Aliases `DoctorCode AS DoctorId` so Dapper can build `Appointment`. Returns only future rows that are `confirmed`, or `pending` with an unexpired reservation. Orders nearest first. | Read-only |
| 2 | `Database/StoredProcedures/ConfirmBooking.sql` | **New** `dbo.va_ConfirmBooking`: changes `pending` to `confirmed`. Idempotent. Returns `HOLD_EXPIRED` if the reservation has lapsed. | Writes; only touches the one booking ID it is given |

### 2.3 Verify the procedures directly
```sql
-- Upcoming: expect only P1's future confirmed / live-pending rows, nearest first
EXEC dbo.va_GetUpcomingAppointments @PatientId = '<P1 patient Code>';

-- Confirm: unknown id -> Success 0, BOOKING_NOT_FOUND
EXEC dbo.va_ConfirmBooking @BookingId = -1;
```

### 2.4 Rollback
```sql
-- 1. Restore the saved definition of va_GetUpcomingAppointments (run the backup file)
-- 2. Remove the new procedure
DROP PROCEDURE IF EXISTS dbo.va_ConfirmBooking;
```
Then switch both repos back to `main` / `master`.

---

## 3. Configuration

### 3.1 Gateway (backend)
```powershell
cd hospital-voice-agent-backend
git checkout claude/spec-fsm
dotnet user-secrets list          # ConnectionStrings:HisDb must point at Staging
dotnet run --launch-profile http  # ASPNETCORE_ENVIRONMENT=Staging, http://localhost:5000
```
Swagger: `http://localhost:5000/swagger`. Confirm it shows `/patients/lookup` and `/appointments/confirm`.

### 3.2 Agent (frontend) `.env`
| Key | Value |
|---|---|
| `HIS_API_BASE_URL` | `http://localhost:5000` |
| `HIS_AUTH_ENABLED` | `false` |
| `OTP_LENGTH` | `6` (the gateway's OTP is still the stub `123456`) |
| `GREETING_STT_LANGUAGE` | `en` |
| `OPENAI_API_KEY`, `DEEPGRAM_API_KEY`, `FISH_API_KEY`, `LIVEKIT_*` | your keys |
| `NOTIFICATION_*` | Optional. Without them, SMS sending is skipped and logged; the booking still stands. |

```powershell
cd hospital-voice-agent-frontend
git checkout claude/spec-fsm
pip install -r requirements-dev.txt
pytest                      # expect 50 passed (no network needed)
python agent.py dev
```

---

## 4. Phase A: gateway smoke tests (no voice)

Run these with `HisGateway.http`, Swagger or curl. Use P1.

| # | Request | Expected |
|---|---|---|
| A1 | `POST /api/v1/patients/lookup` `{"id_number":"<P1 ID>"}` | 200 with `date_of_birth` = P1's DOB and `id_type` = `national_id`/`iqama` |
| A2 | Same with `NEW` | 404 `PATIENT_NOT_FOUND` |
| A3 | Same with P3 | 200 with `date_of_birth: null` |
| A4 | `GET /api/v1/doctors?department_id=<DEPT>` then `GET /api/v1/slots/search?doctor_id=<id>&appointmentDate=<date>` | Slots with `isAvailable` |
| A5 | `POST /api/v1/appointments/book` with P1, one open slot, `"reservationMinutes": 2` | 200, `success: true`, `bookingId` = **H1**, `reservationExpiresAt` ≈ now + 2 min |
| A6 | `POST /api/v1/appointments/confirm` `{"appointment_id": H1}` | 200, `booking_reference` |
| A7 | Repeat A6 | 200 again (idempotent) |
| A8 | Book another slot (H2), wait **more than 2 minutes**, then confirm H2 | 409 `HOLD_EXPIRED`; the slot is free again in `/slots/search` |
| A9 | Book a slot (H3), then `POST /appointments/cancel` `{"appointment_id": H3, "reason": "hold_released"}` with an `Idempotency-Key` header | 200. The slot is free again. **If this fails, `va_CancelBooking` does not accept pending rows (see 1.3).** |
| A10 | `GET /api/v1/appointments/upcoming?patient_id=<P1 Code>` | H1 appears, H2 and H3 do not |
| A11 | Cancel H1 (reason `test`) | 200 |

---

## 5. Phase B: voice tests

Call the agent through the LiveKit playground, `lk agent debugger` or SIP. Watch the agent log
for lines like `Session …: STATE_A -> STATE_B via action`. Each test lists the transitions to
expect. **Pass criterion for every test: no full ID or OTP appears in the agent or gateway logs.**

### B1 Booking, English, caller ID matches
1. Greeting → say "English, I want to book an appointment".
   `GREETING -> COLLECT_IDENTIFIER`
2. Say P1's ID. → `COLLECT_IDENTIFIER -> VERIFY_IDENTITY`. The agent must ask for DOB even when calling from P1's mobile.
3. Give the correct DOB. → `VERIFY_IDENTITY -> NARROW_CLINICAL_NEED`
4. Describe a symptom that matches DEPT and agree to the clinic. → `-> FETCH_SLOTS`. At most **2** slots are offered.
5. Pick option 1. → `-> CONFIRM_BOOKING`. The agent reads back the doctor, clinic, time and **Self-pay**.
6. Say yes. → `-> CLOSING`. DB: one `confirmed` row for P1 with `BookingSource = voice_agent`.
7. Say "no, that's all". → `-> END_CALL`, and the agent hangs up after the goodbye.

### B2 Booking, Arabic, DTMF
1. Press **1** on the keypad. The agent switches to the Arabic voice and asks what you need.
2. Say "أبغى أحجز موعد". Then key in P1's ID on the keypad (10 digits).
3. Give the DOB. Continue as in B1. Every prompt must be in Arabic, and the flow must match B1.

### B3 Decline the read-back
After B1 step 5, say "no". → The hold is released (`Session …: releasing hold`), you are offered other
options, and in the DB the held row is `cancelled` (reason `hold_released`).

### B4 Hang up during a hold
After B1 step 5, hang up. → The log shows `holds released and resources closed`, and the held row is
cancelled.

### B5 Reschedule, more than 24 h away
1. Make a booking for P1 at least 2 days out (B1).
2. New call: "reschedule". ID, then DOB. → `-> FETCH_UPCOMING_APPOINTMENTS` (or straight to
   `GATHER_RESCHEDULE_PREFERENCE` if only one appointment).
3. Ask for "morning" or a date. → `-> FETCH_SLOTS`. The slots are with the **same doctor**.
4. Pick one. → `-> CONFIRM_RESCHEDULE`. The agent reads back the OLD and NEW times.
5. Say yes. → `-> CLOSING`. DB: the new row is `confirmed` with `Rescheduled_from` = old ID, and the old row is `cancelled` (reason `rescheduled`).

### B6 Reschedule or cancel inside 24 h (P2)
"cancel" → ID → DOB → `-> HUMAN_RECEPTION_HANDOFF`. The agent explains the 24-hour policy. The
log shows `reason=within_24h_cutoff`. The DB is unchanged.

### B7 Cancel with the reschedule offer
1. "cancel" → ID → DOB → `-> CAPTURE_CANCELLATION_REASON`. The agent offers to reschedule.
2. Say "no, cancel it, I'm travelling". → `-> CONFIRM_CANCEL`. Say yes. → `-> CLOSING`. DB: the row is `cancelled`.
3. Repeat, but accept the reschedule offer. → `-> GATHER_RESCHEDULE_PREFERENCE`. Nothing is cancelled.

### B8 Wrong DOB twice, then OTP
1. Book, give P1's ID, then a wrong DOB twice. → `-> SMS_OTP_CHALLENGE`
2. Say `123456`. → verified, and you continue to `NARROW_CLINICAL_NEED`.
3. Repeat with 3 wrong codes. → `-> HUMAN_RECEPTION_HANDOFF` (`otp_failed`).

### B9 DOB missing on file (P3)
ID → straight to `SMS_OTP_CHALLENGE`. The DOB question is skipped because there is nothing to compare against.

### B10 Invalid IDs
Say `1234567890` three times. → After each try the agent explains why. After the 3rd →
`HUMAN_RECEPTION_HANDOFF` (`id_validation_failed`). The gateway log shows **no** lookup calls.

### B11 New patient (NEW)
"book" → NEW ID → `NEW_PATIENT_CONSENT`. Say yes. → Give name, DOB and mobile. → `SMS_OTP_CHALLENGE`.
Say `123456`. → **Expected today:** `HUMAN_RECEPTION_HANDOFF` (`his_api_unavailable: create patient is
not deployed`), because `/patients/register` does not exist yet. Then repeat and decline consent.
→ Handoff (`pdpl_consent_declined`).

### B12 Cancel or reschedule with an unknown ID
"cancel" → NEW ID → `CLOSING`. The agent says there is no file and offers to book.

### B13 Emergency
At any step (try during the slot offer, while a hold exists), say "I have chest pain" or
"عندي ألم في صدري". → `-> EMERGENCY_ESCALATION`. The agent advises calling **997**, releases the hold
and hangs up after the advice.

### B14 Ask for a person / unclear answers
- Say "I want to talk to someone". → `HUMAN_RECEPTION_HANDOFF` (`explicit_human_request`).
- Give 3 answers that don't fit the question. → Handoff (`nlu_retries_exhausted`).

### B15 Gateway down
Stop the gateway in the middle of a call, then answer the next question. → Handoff
(`his_api_unavailable`). The call does not crash.

---

## 6. Cleanup
```sql
-- Review what the tests created today
SELECT BookingId, PatientId, DoctorCode, AppointmentDate, SlotStartTime, BookingStatus, CancellationReason
FROM dbo.VA_Appointments
WHERE BookingSource = 'voice_agent' AND CreatedAt >= CAST(SYSDATETIME() AS date)
  AND PatientId IN ('<P1 Code>', '<P2 Code>', '<P3 Code>');
```
Cancel any test booking that is still `confirmed` through `POST /api/v1/appointments/cancel`
(reason `test_cleanup`), so the gateway's normal path is used.

## 7. Known gaps (expected results, not failures)
- Insurance: `coverage` is `null`, so every caller is **Self-pay** until NPHIES is wired.
- No SMS is sent unless `NOTIFICATION_*` is configured. OTP is the stub `123456`.
- New-patient registration ends in a handoff.
- Reschedule uses the client-side fallback (confirm new, then cancel old). The log shows
  `Reschedule endpoint not deployed; using confirm-then-cancel fallback`.
- SIP transfer is a stub. "Handoff" means the agent tells the caller and stops, but no real transfer happens.

See `docs/backend-gaps.md` for the work behind each of these.
