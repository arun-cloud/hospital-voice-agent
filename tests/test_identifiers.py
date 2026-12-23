from identifiers import (
    IdType, extract_id_digits, extract_spoken_digits, luhn_valid, mask_digits, mask_id, newest_number, normalize_digits,
    normalize_script,
    normalize_saudi_mobile, parse_dob, validate_saudi_id,
)
from fakes import make_valid_id


def test_arabic_indic_digits_are_normalized():
    assert normalize_digits("١٠٥ ١٢٣-٤٥٦٧") == "1051234567"


def test_national_id_and_iqama_require_luhn():
    nid = make_valid_id("1")
    iqama = make_valid_id("2")
    assert validate_saudi_id(nid).id_type == IdType.NATIONAL_ID
    assert validate_saudi_id(iqama).id_type == IdType.IQAMA
    broken = nid[:-1] + str((int(nid[-1]) + 1) % 10)
    result = validate_saudi_id(broken)
    assert not result.ok and result.error == "checksum"


def test_arabic_digits_id_validates():
    nid = make_valid_id("1")
    arabic = nid.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
    assert validate_saudi_id(arabic).ok


def test_border_number_has_no_checksum():
    assert validate_saudi_id("3000000001").id_type == IdType.BORDER_NUMBER
    assert validate_saudi_id("4123456789").ok


def test_bad_length_and_prefix():
    assert validate_saudi_id("12345").error == "length"
    assert validate_saudi_id("5123456789").error == "prefix"


def test_luhn_reference_value():
    assert luhn_valid("79927398713")
    assert not luhn_valid("79927398710")


def test_mobile_normalization():
    assert normalize_saudi_mobile("+966 55 123 4567") == "0551234567"
    assert normalize_saudi_mobile("٠٥٥١٢٣٤٥٦٧") == "0551234567"
    assert normalize_saudi_mobile("0123456789") is None


def test_masking():
    assert mask_id("1051234540") == "105*****40"
    masked = mask_digits("my id is 1051234540 and code 4821")
    assert "1051234540" not in masked and "4821" not in masked


def test_dob_parsing():
    assert parse_dob("1990-04-12").isoformat() == "1990-04-12"
    assert parse_dob("12/04/1990").isoformat() == "1990-04-12"
    assert parse_dob("2999-01-01") is None
    assert parse_dob("yesterday") is None


def test_extract_id_digits_ignores_words_and_reads_digit_words():
    nid = make_valid_id("2")
    assert extract_id_digits(f"My Iqama number is {nid}") == nid
    assert extract_id_digits("my Gamma number " + " ".join(nid)) == nid
    words = "zero one two three four five six seven eight nine".split()
    assert extract_id_digits(" ".join(words[int(d)] for d in nid)) == nid
    assert extract_id_digits("رقم الإقامة " + "٢١٢٣٤٥٦٧٨٩") == "2123456789"
    assert extract_id_digits("my number is 12345") is None
    assert extract_id_digits("") is None


def test_extract_spoken_digits_keeps_every_digit_in_order():
    assert extract_spoken_digits("Zero five. Seven six eight. One four three six four.") == "0576814364"
    assert extract_spoken_digits("صفر خمسة ٥٠١") == "05501"
    assert extract_spoken_digits("No. Sorry. I will repeat the number again.") == ""


def test_newest_number_ignores_leftovers_of_an_earlier_try():
    assert newest_number(["Zero five.", "Seven six eight. One four three six four."]) == "0576814364"
    assert newest_number(["six four", "0 5 7 6 8 1 4 3 6 4"]) == "0576814364"
    assert newest_number(["5 5 5", "0 5 7 6 8", "1 4 3 6 4"]) == "0576814364"
    assert newest_number(["No.", "Sorry."]) == "" and newest_number([]) == ""


def test_malayalam_and_tamil_digits_and_digit_words():
    assert extract_spoken_digits("പൂജ്യം അഞ്ച് അഞ്ച്, ഒന്ന് രണ്ട് മൂന്ന്, നാല് ആറ് ഏഴ് എട്ട്") == "0551234678"
    assert extract_spoken_digits("பூஜ்ஜியம் ஐந்து ஐந்து, ஒன்று இரண்டு மூன்று, நான்கு ஆறு ஏழு எட்டு") == "0551234678"
    assert extract_spoken_digits("സീറോ ഫൈവ് നയൻ") == "059" and extract_spoken_digits("ஜீரோ ஃபைவ் நைன்") == "059"
    assert normalize_digits("൦൫൯") == "059" and normalize_digits("௦௫௯") == "059"
    # A digit word inside a longer word is not a digit.
    assert extract_spoken_digits("ഒന്നുകൂടി") == "" and extract_spoken_digits("ஆறுதல்") == ""


def test_malayalam_text_has_one_spelling():
    assert normalize_script("ഞാന്\u200d") == "ഞാൻ"
