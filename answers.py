"""
answers.py
----------
Reads short, clear spoken answers in code, so that a plain "yes" or a number
does not need an LLM call. No I/O and no state.

Every reader is strict: it answers only when the whole sentence is understood.
"Yes, but make it ten" or "No. Okay. Send it." returns None, and the LLM (or a
repeated question) deals with it.
"""

from __future__ import annotations

import re
from typing import Optional

from identifiers import spoken_digits_to_ascii

_YES = frozenset({
    "yes", "yeah", "yep", "yup", "ya", "sure", "ok", "okay", "correct", "right", "exactly",
    "absolutely", "definitely", "certainly", "agree", "agreed", "proceed", "confirm", "confirmed", "ahead", "course",
    "نعم", "ايوه", "ايوا", "ايه", "اي", "صح", "صحيح", "تمام", "اكيد", "بالضبط", "اوكي", "موافق", "موافقه",
    "طيب",
})
_NO = frozenset({"no", "nope", "nah", "لا"})
# Words that change nothing around a yes or a no.
_NEUTRAL = frozenset({
    "please", "thanks", "thank", "you", "sir", "madam", "that", "thats", "is", "it", "its", "the", "this",
    "i", "am", "im", "do", "go", "um", "uh", "of",
    "شكرا", "لو", "سمحت", "من", "فضلك", "يا", "اخي", "اختي", "هذا", "الله", "يعطيك", "العافيه",
})
_FIRST_VISIT_RE = re.compile(
    r"\b(?:(?:this|it) is |its |thats )?(?:my |the )?first (?:time|visit)\b|\b(?:هذي |هذه )?اول (?:مره|زياره)\b"
)
_FOR_SELF = frozenset({"me", "myself", "لي", "لنفسي", "انا"})
_FOR_SELF_NEUTRAL = _NEUTRAL | {"for", "appointment", "just", "الموعد", "بس"}

# "double five", "twenty three": the digit reader cannot read these.
_OTHER_NUMBER_WORDS = re.compile(
    r"\b(double|triple|ten|eleven|twelve|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|عشره|عشرين|ثلاثين|اربعين|خمسين|ستين|سبعين|ثمانين|تسعين|ميه|مئه|الف)\b"
)
_AROUND_A_NUMBER = _NEUTRAL | _YES | {
    "my", "id", "iqama", "gamma", "national", "border", "mobile", "phone", "number", "code", "and", "then",
    "رقم", "رقمي", "الهويه", "الاقامه", "الجوال", "الرمز", "هو", "و",
}


def _plain(text: str) -> str:
    """Lower case, no punctuation, no Arabic vowel marks, one spelling per letter."""
    text = re.sub(r"[\u064B-\u0652\u0640]", "", (text or "").lower())
    text = text.translate(str.maketrans("أإآٱىة", "اااايه"))
    return " ".join(re.sub(r"[^\w\s]|_", " ", re.sub(r"['’]", "", text)).split())


def clear_yes_no(text: str, extra_yes: frozenset[str] = frozenset()) -> Optional[bool]:
    """True or False only for a plain yes or no; None for anything else, and for
    an answer that holds both. `extra_yes` are words that mean yes at this step
    only ("book" after "Shall I book it?")."""
    words = _plain(text).split()
    if not all(w in _YES or w in _NO or w in _NEUTRAL or w in extra_yes for w in words):
        return None
    yes = any(w in _YES or w in extra_yes for w in words)
    no = any(w in _NO for w in words)
    return None if yes == no else yes


def says_both_yes_and_no(text: str) -> bool:
    words = set(_plain(text).split())
    return bool(words & _YES) and bool(words & _NO)


def visited_before(text: str) -> Optional[bool]:
    """Answer to "Have you visited us before?". "This is my first time" is a no."""
    plain = _plain(text)
    rest = _FIRST_VISIT_RE.sub(" ", plain)
    return clear_yes_no(rest if rest == plain else f"{rest} no")


def for_self(text: str) -> bool:
    """True only for a plain "for me"; anyone else is left to the LLM."""
    words = _plain(text).split()
    return any(w in _FOR_SELF for w in words) and all(
        w in _FOR_SELF or w in _FOR_SELF_NEUTRAL or w in _YES for w in words
    )


def has_unreadable_number(text: str) -> bool:
    return bool(_OTHER_NUMBER_WORDS.search(_plain(text)))


def is_only_a_number(text: str) -> bool:
    """The caller said digits and nothing else that matters ("my ID is 2 3 8")."""
    return all(w.isdigit() or w in _AROUND_A_NUMBER for w in _plain(spoken_digits_to_ascii(text)).split())
