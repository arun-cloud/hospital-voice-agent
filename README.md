# Hospital Appointment Voice AI Agent

Production-grade LiveKit voice agent for automated hospital appointment workflows, in
English, Arabic, Malayalam and Tamil.

## Architecture
```
Caller audio -> Silero VAD + BVC -> Deepgram Nova-3 (ar-SA / en medical) -> gpt-4o-mini (function tools)
             -> Cartesia or Fish Audio TTS (Arabic / English voice, TTS_PROVIDER in .env)
             (Malayalam / Tamil: Sarvam AI for both speech-to-text and voice, once the language is known)
                                   |
                     agent.py: each tool = one FSM action; tools and instructions follow the state
                                   |
                     state_machine.py: deterministic FSM (spec states), global guards
                                   |
                     his_client.py: HIS Gateway + NPHIES client      escalation.py: emergency / handoff
```

The LLM never picks the next step. It extracts what the caller said and calls a tool; the FSM
validates it, calls the gateway and decides the next state. After every turn the agent exposes
only the tools the new state allows.

For speed, most turns need no LLM call or only one (`HospitalAgent.llm_node`): a plain answer (yes/no,
ID, mobile, OTP) is read in code, and a fixed reply is spoken as written in `phrases.py`. The LLM still
handles unclear answers, the choice of clinic, and Arabic replies that hold English names.

## Call flow (per the implementation spec)
GREETING (Arabic + English, DTMF 1 = Arabic, 2 = English, 3 = Malayalam, 4 = Tamil, intent shortcut) -> COLLECT_IDENTIFIER
(10-digit ID, Arabic digits normalised, Luhn for National ID / Iqama, combined HIS + Stage-1
NPHIES lookup) -> VERIFY_IDENTITY (DOB always, even when caller ID matches; 2 misses -> SMS OTP;
3 OTP misses -> reception) or NEW_PATIENT_CONSENT -> NEW_PATIENT_DETAILS -> SMS_OTP_CHALLENGE ->
create patient.

Booking: NARROW_CLINICAL_NEED (follow-up shortcut, Stage-2 NPHIES; not eligible -> self-pay) ->
FETCH_SLOTS (2 offers) -> 120 s hold -> CONFIRM_BOOKING -> commit ->
WHATSAPP_CONSENT (once per call, only with `WHATSAPP_ENABLED=true`) -> WhatsApp, or SMS if not sent -> CLOSING.

Reschedule / cancel: FETCH_UPCOMING_APPOINTMENTS -> 24 h cutoff (<= 24 h -> reception) ->
GATHER_RESCHEDULE_PREFERENCE -> FETCH_SLOTS (same doctor) -> hold -> CONFIRM_RESCHEDULE (NPHIES
re-check) -> atomic swap; or CAPTURE_CANCELLATION_REASON (one reschedule offer) -> CONFIRM_CANCEL.

Malayalam and Tamil follow the same steps. The greeting does not mention them: a Tamil caller can just
speak, a Malayalam caller must say "Malayalam" or press 3, because Deepgram's multilingual model does not
cover Malayalam. SMS and WhatsApp messages to these callers are in English.

Global guards in every state: emergency keywords (all four languages) on every final transcript ->
EMERGENCY_ESCALATION (997 advice, holds released); 3 unclear answers -> reception; holds released
on hang-up / room teardown; IDs and OTPs masked in logs.

## Files
| File | Responsibility |
|---|---|
| `config.py` | Enums (states, intents), prompts and per-state guidance, keyterms, limits, env config |
| `identifiers.py` | Arabic digit normalisation, Saudi ID / Luhn validation, mobile and DOB parsing, PII masking |
| `state_machine.py` | The FSM: `handle_turn`, `check_transcript`, `handle_dtmf`, `cleanup_holds` |
| `phrases.py` | The fixed lines the agent speaks, in all four languages |
| `answers.py` | Strict readers for plain spoken answers (yes/no, first visit, "for me") |
| `his_client.py` | Async HIS Gateway / NPHIES client implementing the spec's gateway contract |
| `escalation.py` | Emergency keyword detection, escalation logging, SIP transfer stub |
| `agent.py` | LiveKit entrypoint: pipeline, tools, language switching, DTMF, emergency hook |
| `tests/` | pytest suite (FSM flows with a fake gateway, gateway contract, agent tool gating) |

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env   # fill in real credentials
python agent.py dev    # or `start` for production worker mode

pip install -r requirements-dev.txt
pytest                 # no network or credentials needed
```

## Gateway endpoints the agent depends on
See `docs/backend-gaps.md` for what the HIS Gateway still needs (patient lookup by ID with DOB,
NPHIES eligibility, booking confirm, atomic reschedule, patient registration, real OTP / SMS).
Where an endpoint is missing, the agent hands the caller to reception instead of guessing.
