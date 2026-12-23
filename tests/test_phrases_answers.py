"""Fixed lines (phrases.py) and the plain-answer readers (answers.py)."""

import re
from string import Formatter

import pytest

from answers import clear_yes_no, for_self, has_unreadable_number, is_only_a_number, says_both_yes_and_no, visited_before
from config import Language
from phrases import PHRASES


def _placeholders(text):
    return {name for _, name, _, _ in Formatter().parse(text) if name}


@pytest.mark.parametrize("key", PHRASES)
def test_every_line_has_both_languages_with_the_same_details(key):
    line = PHRASES[key]
    assert set(line) == set(Language)
    assert _placeholders(line[Language.ENGLISH]) == _placeholders(line[Language.ARABIC])
    # A Latin letter in an Arabic line would send that step back to the LLM.
    assert not re.search(r"[A-Za-z]", re.sub(r"\{\w+\}", "", line[Language.ARABIC]))


@pytest.mark.parametrize("text,expected", [
    ("Yes.", True), ("Yes, please.", True), ("Okay, go ahead.", True), ("نعم", True), ("إيه، صحيح.", True),
    ("No.", False), ("No, thank you.", False), ("لا شكراً", False),
    ("No. Okay. Send it.", None), ("Yes, but make it ten.", None), ("Maybe", None), ("", None), ("Please", None),
    ("I don't know", None), ("لا، غيّره", None),
])
def test_clear_yes_no_takes_only_a_plain_answer(text, expected):
    assert clear_yes_no(text) is expected


def test_extra_yes_words_count_only_where_the_step_allows_them():
    assert clear_yes_no("Book it") is None
    assert clear_yes_no("Book it", frozenset({"book"})) is True
    assert clear_yes_no("Don't book it", frozenset({"book"})) is None


def test_mixed_answer_is_detected():
    assert says_both_yes_and_no("No. Okay. Send it.")
    assert not says_both_yes_and_no("No, thanks") and not says_both_yes_and_no("Yes sure")


@pytest.mark.parametrize("text,expected", [
    ("Yes", True), ("No", False), ("This is my first time.", False), ("No, it's my first visit", False),
    ("هذي أول مرة", False), ("I came last year", None), ("Not me but my son", None),
])
def test_visited_before(text, expected):
    assert visited_before(text) is expected


def test_for_self_leaves_everyone_else_to_the_llm():
    assert for_self("For me.") and for_self("It's for myself, please") and for_self("لي")
    assert not for_self("For my son") and not for_self("For me and my wife") and not for_self("Yes")


def test_numbers_the_digit_reader_cannot_read():
    assert has_unreadable_number("zero five double seven") and has_unreadable_number("twenty three")
    assert not has_unreadable_number("two three eight")
    assert is_only_a_number("My ID number is 2 3 8.") and is_only_a_number("two three eight")
    assert not is_only_a_number("I have 2 questions about 105")
