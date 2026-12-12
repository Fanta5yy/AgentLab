import unittest


class HiddenTests(unittest.TestCase):
    def test_shared(self):
        from app import names, email, console
        self.assertIs(email.display_name, names.display_name)
        self.assertIs(console.display_name, names.display_name)

    def test_empty_fields(self):
        from app import names, email, console
        for first, last, expected in [("", "", ""), (" ", " LI ", "Li"), ("BOB", " ", "Bob"), (" ada ", "LOVELACE", "Ada Lovelace")]:
            with self.subTest(first=first, last=last):
                self.assertEqual(names.display_name(first, last), expected)
                self.assertEqual(email.greeting(first, last), "Hello " + expected)
                self.assertEqual(console.label(first, last), "User: " + expected)
