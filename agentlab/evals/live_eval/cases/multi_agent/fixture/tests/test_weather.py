import unittest
from weather.units import c_to_f
from weather.summary import summarize


class WeatherTests(unittest.TestCase):
    def test_conversion(self):
        self.assertEqual(c_to_f(0), 32)
        self.assertEqual(c_to_f(100), 212)

    def test_summary(self):
        self.assertEqual(summarize([0, 10, 20]), {"count": 3, "min_f": 32, "max_f": 68, "mean_f": 50})
