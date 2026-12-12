import unittest
from app.email import greeting
from app.console import label


class NamesTests(unittest.TestCase):
    def test_callers(self):
        self.assertEqual(greeting(" ada ", " LOVELACE "), "Hello Ada Lovelace")
        self.assertEqual(label("ada", "lovelace"), "User: Ada Lovelace")
