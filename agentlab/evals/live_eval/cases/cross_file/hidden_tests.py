import unittest


class HiddenTests(unittest.TestCase):
    def test_parser(self):
        from inventory.parser import parse_rows
        self.assertEqual(parse_rows('name,quantity\n"red, apple",2\n pear ,0\n'), [("red, apple", 2), ("pear", 0)])

    def test_totals(self):
        from inventory.api import summarize
        self.assertEqual(summarize("name,quantity\na,2\nA,4\na,0\na,3\n"), {"a": 5, "A": 4})
        self.assertEqual(summarize(""), {})
        self.assertEqual(summarize("name,quantity\n"), {})

    def test_invalid(self):
        from inventory.api import summarize
        for text in ["item,count\na,1", "name,quantity\na,-1", "name,quantity\na,1.2", "name,quantity\n ,1", "name,quantity\na", "name,quantity\na,1,2"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                summarize(text)
