import unittest

from rollout_gate.extract import Brand, BoundaryAliasExtractor, SubstringExtractor, load_brands

RAW = [
    {"name": "Zentra", "aliases": ["Zentra Cloud"]},
    {"name": "Bluewren Labs", "aliases": ["Bluewren"]},
    {"name": "Ora", "aliases": ["Ora Health"]},
    {"name": "Nova", "aliases": ["NovaPay"]},
]


def brands():
    return load_brands(RAW)


class AliasTests(unittest.TestCase):
    def test_v2_resolves_alias_to_canonical_name(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("Bluewren is a good pick."), {"Bluewren Labs"})

    def test_v1_has_no_alias_table_so_misses_alias(self):
        v1 = SubstringExtractor(brands())
        self.assertEqual(v1.extract("Bluewren is a good pick."), set())

    def test_multiword_alias_matches_across_extra_whitespace(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("Try Zentra   Cloud today."), {"Zentra"})

    def test_brand_named_twice_is_counted_once(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("Bluewren Labs, aka Bluewren, is listed."), {"Bluewren Labs"})

    def test_case_insensitive_and_possessive(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("NOVA's pricing is clear."), {"Nova"})

    def test_novapay_alias_resolves_to_nova(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("Check NovaPay statements."), {"Nova"})

    def test_empty_alias_and_name_rejected(self):
        with self.assertRaises(ValueError):
            Brand("   ")
        with self.assertRaises(ValueError):
            load_brands([{"name": "A"}, {"name": "a"}])


class SubstringTests(unittest.TestCase):
    def test_v1_substring_hits_inside_words(self):
        v1 = SubstringExtractor(brands())
        self.assertEqual(v1.extract("Ignorance of the terms is common."), {"Ora"})
        self.assertEqual(v1.extract("The innovation budget is small."), {"Nova"})

    def test_v2_word_boundaries_block_substring_hits(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("Ignorance of the terms is common."), set())
        self.assertEqual(v2.extract("The innovation budget is small."), set())

    def test_v2_known_limit_homonym_is_still_matched(self):
        v2 = BoundaryAliasExtractor(brands())
        self.assertEqual(v2.extract("Nova Scotia has a tourism board."), {"Nova"})


if __name__ == "__main__":
    unittest.main()
