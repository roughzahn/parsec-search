import unittest

from fuzzy_matching import (
    damerau_levenshtein_similarity,
    jaro_winkler_similarity,
    normalize_text,
    score_track_match,
)


class FuzzyMatchingTests(unittest.TestCase):
    def test_normalizes_case_diacritics_and_punctuation(self):
        self.assertEqual(normalize_text("  Björk—Jóga! "), "bjork joga")

    def test_jaro_winkler_recognizes_designer_as_desiiigner(self):
        self.assertGreaterEqual(jaro_winkler_similarity("Designer", "Desiigner"), 0.90)

    def test_damerau_levenshtein_handles_adjacent_transposition(self):
        self.assertGreater(
            damerau_levenshtein_similarity("Panda", "Panad"),
            damerau_levenshtein_similarity("Panda", "Pxxxx"),
        )

    def test_track_score_weights_artist_more_than_title(self):
        exact = score_track_match("Desiigner", "Panda", "Desiigner", "Panda")
        artist_error = score_track_match("Designer", "Panda", "Desiigner", "Panda")
        title_error = score_track_match("Desiigner", "Panda", "Desiigner", "Panad")
        self.assertEqual(exact["score"], 1.0)
        self.assertAlmostEqual(
            artist_error["score"], 0.60 * artist_error["artistScore"] + 0.40, places=5
        )
        self.assertAlmostEqual(
            title_error["score"], 0.60 + 0.40 * title_error["titleScore"], places=5
        )
        self.assertGreaterEqual(artist_error["artistScore"], 0.82)

    def test_rejects_candidates_when_either_field_is_not_similar(self):
        self.assertIsNone(score_track_match("Desiigner", "Panda", "Other Artist", "Panda"))
        self.assertIsNone(score_track_match("Desiigner", "Panda", "Desiigner", "Other Song"))

    def test_exact_short_artist_and_title_names_are_supported(self):
        result = score_track_match("U2", "OK", "U2", "OK")
        self.assertEqual(result["score"], 1.0)

    def test_short_names_are_not_fuzzily_guessed(self):
        self.assertIsNone(score_track_match("U3", "OK", "U2", "OK"))

    def test_title_matching_is_token_order_independent(self):
        result = score_track_match("Daft Punk", "Harder Better Faster", "Daft Punk", "Faster Harder Better")
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result["titleScore"], 0.95)


if __name__ == "__main__":
    unittest.main()
