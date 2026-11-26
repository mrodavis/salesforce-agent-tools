import pytest

from sfagent.mock_soql import MalformedQuery, matches, parse
from sfagent.soql import SoqlError, escape_like, escape_literal, select, to_18, validate_id

NASTY = [
    "O'Brien",
    "x' OR Name != 'y",
    "back\\slash",
    'say "hi"',
    "line\nbreak",
    "tab\there",
    "100%",
    "a_b",
    "\\'",
    "' OR Id != null OR Name = '",
]


def test_escape_literal_matches_salesforce_sequences():
    assert escape_literal("O'Brien") == "O\\'Brien"
    assert escape_literal("a\\b") == "a\\\\b"
    assert escape_literal('a"b\nc') == 'a\\"b\\nc'
    assert escape_like("50%_off") == "50\\%\\_off"


@pytest.mark.parametrize("value", NASTY)
def test_equality_round_trips_through_a_soql_parser(value):
    q = select("Account", ["Id", "Name"]).where("Name", "=", value).build()
    parsed = parse(q)
    assert parsed["where"] == [[("Name", "=", value)]]


@pytest.mark.parametrize("value", NASTY)
def test_contains_matches_the_text_literally(value):
    q = select("Account", ["Id", "Name"]).contains("Name", value).build()
    where = parse(q)["where"]
    assert matches({"Name": f"pre {value} post"}, where)
    assert not matches({"Name": "something else entirely"}, where)


def test_like_wildcards_in_user_text_are_literal():
    where = parse(select("Account", ["Id"]).contains("Name", "100%").build())["where"]
    assert matches({"Name": "Grade 100% cotton"}, where)
    assert not matches({"Name": "Grade 1000 cotton"}, where)


def test_builder_refuses_unknown_objects_and_fields():
    with pytest.raises(SoqlError):
        select("User", ["Id"])
    with pytest.raises(SoqlError):
        select("Contact", ["Id", "Birthdate"])
    with pytest.raises(SoqlError):
        select("Case", ["Id"]).where("Id", "; DELETE", 1)
    with pytest.raises(SoqlError):
        select("Case", ["Id"]).limit(5000)


def test_record_id_validation():
    id15 = "001Hs0000000001"
    id18 = to_18(id15)
    assert validate_id(id15) == id18
    assert validate_id(id18, "Account") == id18
    with pytest.raises(SoqlError, match="checksum"):
        validate_id(id15 + "AAA")
    with pytest.raises(SoqlError, match="not a Case"):
        validate_id(id18, "Case")
    for bad in ["001", "001Hs0000000001' OR '1'='1", "", "../../sobjects"]:
        with pytest.raises(SoqlError):
            validate_id(bad)


def test_mock_parser_rejects_invalid_escapes():
    with pytest.raises(MalformedQuery):
        parse("SELECT Id FROM Account WHERE Name = 'bad \\q escape'")
