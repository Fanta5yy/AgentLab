def display_name(first: str, last: str) -> str:
    return f"{first.strip().title()} {last.strip().title()}"


def email_greeting(first: str, last: str) -> str:
    return f"Hello {display_name(first, last)},"
