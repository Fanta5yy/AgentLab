import unittest
from slug import slugify


class SlugTests(unittest.TestCase):
    def test_punctuation(self):
        self.assertEqual(slugify("  Hello, WORLD!! "), "hello-world")

    def test_empty(self):
        self.assertEqual(slugify(" !!! "), "")
