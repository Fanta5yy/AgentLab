import unittest


class HiddenTests(unittest.TestCase):
    def test_contract(self):
        from slug import slugify
        for text, expected in [("", ""), ("--A___B--", "a-b"), ("a\t\nb", "a-b"), (" Straße ", "strasse"), ("你好，世界！", "你好-世界"), ("x42", "x42"), ("...", "")]:
            with self.subTest(text=text):
                self.assertEqual(slugify(text), expected)
