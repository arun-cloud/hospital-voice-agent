"""
identifiers.py
--------------
Pure helpers for Saudi identifiers and PII masking. No I/O, so they can be
used by the FSM, the HIS client and tests alike.

  - normalize_digits: Arabic-Indic / Persian digits -> ASCII, strip spaces,
    hyphens and other separators.
  - extract_spoken_digits: all digits in a spoken answer (numerals or words).
  - newest_number: the number said over the last few turns.
  - extract_id_digits: the 10 ID digits from a spoken answer, ignoring words
    around them ("my Iqama number is ...") and digit words ("two one ...").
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
from typing import Optional, Sequence

_DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)

_LONG_DIGIT_RUN = re.compile(r"\d{4,}")


# Digit words that speech-to-text sometimes writes out instead of numerals.
_DIGIT_WORDS: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "صفر": "0", "واحد": "1", "اثنين": "2", "اثنان": "2", "اتنين": "2",
    "ثلاثة": "3", "ثلاث": "3", "تلاتة": "3", "أربعة": "4", "اربعة": "4", "أربع": "4", "اربع": "4",
    "خمسة": "5", "خمس": "5", "ستة": "6", "ست": "6", "سبعة": "7", "سبع": "7",
    "ثمانية": "8", "ثمان": "8", "تمانية": "8", "تسعة": "9", "تسع": "9",
}
_DIGIT_WORD_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _DIGIT_WORDS), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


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


def spoken_digits_to_ascii(text: str) -> str:
    """Arabic-Indic digits and digit words ("two", "خمسة") -> ASCII digits."""
    return _DIGIT_WORD_RE.sub(lambda m: _DIGIT_WORDS[m.group(0).lower()], to_ascii_digits(text))


def extract_spoken_digits(text: str) -> str:
    """Every digit in a spoken answer, in order, as ASCII; words are dropped
    ("zero five, seven six eight" -> "05768")."""
    return normalize_digits(spoken_digits_to_ascii(text))


def extract_id_digits(text: str) -> Optional[str]:
    """The ID digits from a spoken answer, or None unless there are exactly 10.
    Words around the number are ignored, even misheard ones ("my Gamma number
    is 2...")."""
    digits = extract_spoken_digits(text)
    return digits if len(digits) == 10 else None


def newest_number(turns: Sequence[str]) -> str:
    """The number the caller means after saying it over one or more turns.
    A complete number in the latest turn wins over leftovers of an earlier try;
    otherwise the turns are read as parts of one number."""
    for start in range(len(turns) - 1, 0, -1):
        digits = extract_spoken_digits(" ".join(turns[start:]))
        if len(digits) == 10 or normalize_saudi_mobile(digits):
            return digits
    return extract_spoken_digits(" ".join(turns))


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
    number = normalize_digits(spoken_digits_to_ascii(raw))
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
