"""
identifiers.py
--------------
Pure helpers for Saudi identifiers and PII masking. No I/O, so they can be
used by the FSM, the HIS client and tests alike.

  - normalize_digits: Arabic-Indic / Persian digits -> ASCII, strip spaces,
    hyphens and other separators.
  - validate_saudi_id: 10-digit National ID (1...), Iqama (2...) with the
    NIC Mod-10 (Luhn) checksum, or Border Number (3.../4..., no checksum).
  - normalize_saudi_mobile: +9665XXXXXXXX / 9665... / 5XXXXXXXX -> 05XXXXXXXX.
  - mask_id / mask_digits: safe forms for logs and transcripts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
from typing import Optional

_DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_ID_TEN_DIGITS = re.compile(r"\b\d{10}\b")
_LONG_DIGIT_RUN = re.compile(r"\d{4,}")


class IdType(str, Enum):
    NATIONAL_ID = "national_id"
    IQAMA = "iqama"
    BORDER_NUMBER = "border_number"


@dataclass(frozen=True)
class IdValidation:
    ok: bool
    id_number: str = ""
    id_type: Optional[IdType] = None
    error: Optional[str] = None  # "length" | "prefix" | "checksum"


def normalize_digits(text: str) -> str:
    """Convert Arabic-Indic digits to ASCII and keep digits only."""
    return re.sub(r"\D", "", (text or "").translate(_DIGIT_MAP))


def to_ascii_digits(text: str) -> str:
    """Convert Arabic-Indic digits to ASCII, keeping everything else."""
    return (text or "").translate(_DIGIT_MAP)


def luhn_valid(number: str) -> bool:
    """NIC Mod-10 (Luhn) checksum used by Saudi National ID and Iqama."""
    if not number.isdigit():
        return False
    total = 0
    for index, ch in enumerate(reversed(number)):
        digit = int(ch)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def validate_saudi_id(raw: str) -> IdValidation:
    number = normalize_digits(raw)
    if len(number) != 10:
        return IdValidation(ok=False, id_number=number, error="length")
    first = number[0]
    if first == "1":
        id_type = IdType.NATIONAL_ID
    elif first == "2":
        id_type = IdType.IQAMA
    elif first in ("3", "4"):
        return IdValidation(ok=True, id_number=number, id_type=IdType.BORDER_NUMBER)
    else:
        return IdValidation(ok=False, id_number=number, error="prefix")
    if not luhn_valid(number):
        return IdValidation(ok=False, id_number=number, id_type=id_type, error="checksum")
    return IdValidation(ok=True, id_number=number, id_type=id_type)


def normalize_saudi_mobile(raw: str) -> Optional[str]:
    """Return 05XXXXXXXX, or None if this is not a Saudi mobile number."""
    digits = normalize_digits(raw)
    if digits.startswith("00966"):
        digits = digits[5:]
    elif digits.startswith("966"):
        digits = digits[3:]
    if digits.startswith("5") and len(digits) == 9:
        digits = "0" + digits
    if re.fullmatch(r"05\d{8}", digits):
        return digits
    return None


def parse_dob(raw: str) -> Optional[date]:
    """Parse a date of birth the LLM extracted (ISO YYYY-MM-DD preferred).
    Arabic digits are accepted. Future dates are rejected."""
    text = (raw or "").strip().translate(_DIGIT_MAP)
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            value = datetime.strptime(text, fmt).date()
        except ValueError:
            continue
        if value > date.today() or value.year < 1900:
            return None
        return value
    return None


def mask_id(number: Optional[str]) -> str:
    """105*****40 style masking for 10-digit identifiers."""
    if not number:
        return ""
    digits = normalize_digits(number)
    if len(digits) < 6:
        return "*" * len(digits)
    return f"{digits[:3]}{'*' * (len(digits) - 5)}{digits[-2:]}"


def mask_digits(text: str) -> str:
    """Mask every run of 4+ digits in free text (IDs, mobiles, OTPs)."""
    if not text:
        return text
    normalized = text.translate(_DIGIT_MAP)
    return _LONG_DIGIT_RUN.sub(lambda m: mask_id(m.group(0)) if len(m.group(0)) >= 6 else "****", normalized)
