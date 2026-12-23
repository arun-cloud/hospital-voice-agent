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

from identifiers import WORD_CHARS, WORD_END, WORD_START, normalize_script, spoken_digits_to_ascii

_YES = frozenset({
    "yes", "yeah", "yep", "yup", "ya", "sure", "ok", "okay", "correct", "right", "exactly",
    "absolutely", "definitely", "certainly", "agree", "agreed", "proceed", "confirm", "confirmed", "ahead", "course",
    "نعم", "ايوه", "ايوا", "ايه", "اي", "صح", "صحيح", "تمام", "اكيد", "بالضبط", "اوكي", "موافق", "موافقه",
    "طيب",
    "അതെ", "അതേ", "ശരി", "ശരിയാണ്", "ഓക്കെ", "ഓക്കേ", "ഓകെ", "യെസ്", "ഉവ്വ്", "ആ", "തീർച്ചയായും", "സമ്മതം", "സമ്മതമാണ്",
    "വേണം", "ഉണ്ട്", "വന്നിട്ടുണ്ട്", "ആയിക്കോട്ടെ", "ചെയ്തോളൂ", "ചെയ്യൂ",
    "ஆம்", "ஆமாம்", "ஆமா", "சரி", "சரிதான்", "ஓகே", "ஓக்கே", "எஸ்", "யெஸ்", "கண்டிப்பாக", "நிச்சயமாக", "சம்மதம்",
    "வேண்டும்", "வேணும்", "உண்டு", "இருக்கு", "இருக்கிறது", "வந்திருக்கேன்", "வந்திருக்கிறேன்", "செய்யுங்கள்", "பண்ணுங்க",
})
_NO = frozenset({
    "no", "nope", "nah", "لا",
    "ഇല്ല", "അല്ല", "വേണ്ട", "നോ", "വന്നിട്ടില്ല", "ശരിയല്ല",
    "இல்லை", "இல்ல", "வேண்டாம்", "வேணாம்", "நோ", "வந்ததில்லை", "சரியில்லை",
})
# Words that change nothing around a yes or a no.
_NEUTRAL = frozenset({
    "please", "thanks", "thank", "you", "sir", "madam", "that", "thats", "is", "it", "its", "the", "this",
    "i", "am", "im", "do", "go", "um", "uh", "of",
    "شكرا", "لو", "سمحت", "من", "فضلك", "يا", "اخي", "اختي", "هذا", "الله", "يعطيك", "العافيه",
    "നന്ദി", "താങ്ക്സ്", "പ്ലീസ്", "ദയവായി", "സർ", "മാഡം", "ചേട്ടാ", "ചേച്ചി", "അത്", "ഇത്", "ഞാൻ", "ആണ്", "ഒന്നും",
    "நன்றி", "தேங்க்ஸ்", "ப்ளீஸ்", "தயவுசெய்து", "சார்", "மேடம்", "அது", "இது", "நான்", "தான்", "எதுவும்", "ஒன்றும்",
})
_FIRST_VISIT_RE = re.compile(
    r"\b(?:(?:this|it) is |its |thats )?(?:my |the )?first (?:time|visit)\b|\b(?:هذي |هذه )?اول (?:مره|زياره)\b"
    rf"|{WORD_START}(?:ആദ്യമായാണ്|ആദ്യമായിട്ടാണ്|ആദ്യമായി|ആദ്യ തവണയാണ്|ആദ്യ തവണ|"
    rf"முதல் முறை|முதல் தடவை|முதல்முறை|முதன்முறை){WORD_END}"
)
_FOR_SELF = frozenset({
    "me", "myself", "لي", "لنفسي", "انا", "എനിക്ക്", "എനിക്കാണ്", "എനിക്കുവേണ്ടി", "எனக்கு", "எனக்குத்தான்", "எனக்காக",
})
_FOR_SELF_NEUTRAL = _NEUTRAL | {"for", "appointment", "just", "الموعد", "بس", "തന്നെ", "വേണ്ടി"}

# "double five", "twenty three": the digit reader cannot read these.
_OTHER_NUMBER_WORDS = re.compile(
    r"\b(double|triple|ten|eleven|twelve|\w+teen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|عشره|عشرين|ثلاثين|اربعين|خمسين|ستين|سبعين|ثمانين|تسعين|ميه|مئه|الف)\b"
    # Malayalam and Tamil: the start of the word is enough ("ഇരുപത്തിമൂന്ന്" is twenty-three).
    rf"|{WORD_START}(?:പത്ത|പതി|പന്ത്രണ്ട|ഇരുപ|മുപ്പ|നാല്പ|നാൽപ|അമ്പ|അൻപ|അറുപ|എഴുപ|എൺപ|എമ്പ|തൊണ്ണൂ|നൂറ|നൂറ്റ|ആയിര|"
    r"ഇരട്ട|ഡബിൾ|ട്രിപ്പിൾ|பத்த|பதி|பன்னி|இருப|முப்ப|நாற்ப|ஐம்ப|அறுப|எழுப|எண்ப|தொண்ணூ|நூற|ஆயிர|இரட்டை|டபுள்|டிரிபிள்)"
)
_AROUND_A_NUMBER = _NEUTRAL | _YES | {
    "my", "id", "iqama", "gamma", "national", "border", "mobile", "phone", "number", "code", "and", "then",
    "رقم", "رقمي", "الهويه", "الاقامه", "الجوال", "الرمز", "هو", "و",
    "എന്റെ", "നമ്പർ", "ഐഡി", "ഇഖാമ", "മൊബൈൽ", "ഫോൺ", "കോഡ്", "പിന്നെ",
    "என்", "என்னோட", "நம்பர்", "எண்", "ஐடி", "இக்காமா", "மொபைல்", "போன்", "கோட்", "பிறகு",
}


def _plain(text: str) -> str:
    """Lower case, no punctuation, no Arabic vowel marks, one spelling per letter."""
    text = re.sub(r"[\u064B-\u0652\u0640]", "", normalize_script(text).lower())
    text = text.translate(str.maketrans("أإآٱىة", "اااايه"))
    return " ".join(re.sub(rf"[^{WORD_CHARS}\s]|_", " ", re.sub(r"['’]", "", text)).split())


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
