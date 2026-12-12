import unittest


class HiddenTests(unittest.TestCase):
    def test_conversion(self):
        from weather.units import c_to_f
        self.assertAlmostEqual(c_to_f(-40), -40)
        self.assertAlmostEqual(c_to_f(12.5), 54.5)

    def test_empty(self):
        from weather.summary import summarize
        self.assertEqual(summarize(iter([])), {"count": 0, "min_f": None, "max_f": None, "mean_f": None})

    def test_generator(self):
        from weather.summary import summarize
        self.assertEqual(summarize(x for x in [-40, 0, 10]), {"count": 3, "min_f": -40, "max_f": 50, "mean_f": 14})
        values = [10, 0, -40]
        summarize(values)
        self.assertEqual(values, [10, 0, -40])
