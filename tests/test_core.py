"""Kleine Checks für die Logik, die die Zahlen bestimmt."""

import unittest

import numpy as np

from rag_test.evaluate import metrics_from_ranks, ranks_of_gold
from rag_test.prepare import clean_context


class CleanContextTest(unittest.TestCase):
    def test_title_with_underscores(self) -> None:
        title, text = clean_context(
            "Titel_mit_Unterstrich\n\n=== Abschnitt ===\nText."
        )
        self.assertEqual(title, "Titel mit Unterstrich")
        self.assertEqual(text, "Abschnitt. Text.")

    def test_title_without_underscores(self) -> None:
        title, text = clean_context("Guam\nGuam ist eine Insel.")
        self.assertEqual(title, "Guam")
        self.assertEqual(text, "Guam ist eine Insel.")

    def test_no_title(self) -> None:
        title, text = clean_context("=== Abschnitt ===\nText.")
        self.assertEqual(title, "")
        self.assertEqual(text, "Abschnitt. Text.")


class RankingTest(unittest.TestCase):
    def test_ranks_and_metrics(self) -> None:
        ranked = np.array([[2, 0, 1], [0, 1, 2]])
        gold = np.array([0, 2])

        ranks = ranks_of_gold(ranked, gold)
        np.testing.assert_array_equal(ranks, [2, 3])

        metrics = metrics_from_ranks(ranks, (1, 2, 3))
        self.assertEqual(metrics["recall@1"], 0.0)
        self.assertEqual(metrics["recall@2"], 0.5)
        self.assertEqual(metrics["recall@3"], 1.0)
        self.assertAlmostEqual(metrics["mrr"], (0.5 + 1 / 3) / 2)


if __name__ == "__main__":
    unittest.main()
