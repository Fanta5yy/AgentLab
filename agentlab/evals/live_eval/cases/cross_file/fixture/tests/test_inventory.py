import unittest
from inventory.api import summarize


class InventoryTests(unittest.TestCase):
    def test_totals(self):
        self.assertEqual(summarize("name,quantity\napple,2\napple,3\npear,1\n"), {"apple": 5, "pear": 1})
