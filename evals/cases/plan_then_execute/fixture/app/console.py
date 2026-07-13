def display_name(first: str, last: str) -> str:
    return f"{first.strip().title()} {last.strip().title()}"


def console_label(first: str, last: str) -> str:
    return f"User: {display_name(first, last)}"
