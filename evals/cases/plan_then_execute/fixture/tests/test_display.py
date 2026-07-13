from app.console import console_label
from app.email import email_greeting


def test_email_greeting_keeps_existing_format() -> None:
    assert email_greeting(" ada", "lovelace ") == "Hello Ada Lovelace,"


def test_console_label_keeps_existing_format() -> None:
    assert console_label("grace", "hopper") == "User: Grace Hopper"
