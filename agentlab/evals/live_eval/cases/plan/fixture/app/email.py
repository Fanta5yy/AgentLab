def display_name(first, last):
    return f"{first.strip().title()} {last.strip().title()}"


def greeting(first, last):
    return "Hello " + display_name(first, last)
