import copy
import unittest


class HiddenTests(unittest.TestCase):
    def test_boundaries(self):
        from intervals import merge_intervals
        for source, expected in [([], []), ([[4, 5]], [[4, 5]]),
            ([[3, 4], [1, 2], [2, 3]], [[1, 4]]),
            ([[-4, -1], [-1, 0], [8, 9]], [[-4, 0], [8, 9]]),
            ([[1, 9], [2, 3], [1, 9]], [[1, 9]]),
            ([[0, 0], [0, 1]], [[0, 1]])]:
            with self.subTest(source=source):
                original = copy.deepcopy(source)
                self.assertEqual(merge_intervals(source), expected)
                self.assertEqual(source, original)
