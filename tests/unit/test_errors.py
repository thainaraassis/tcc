from rob.errors import MESSAGES, ErrorCode


def test_every_code_has_a_message():
    for code in ErrorCode:
        assert code in MESSAGES, f"{code} has no message for the reviewer"


def test_every_message_says_what_to_do():
    """A message that only states the problem leaves the person stuck."""
    for code, message in MESSAGES.items():
        assert message.title.strip(), code
        assert message.what_to_do.strip(), code
