"""Checks für Antwort-Bewertung, Belegprüfung und Kontextaufbereitung."""

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

import numpy as np
import pandas as pd

from rag_test.answer import chat, generate, parse_answer, validate_answer
from rag_test.evaluate_answers import (
    clean_negative_hits,
    contains_gold,
    exact_match,
    is_abstention,
    normalize,
    summarize,
    token_f1,
)


class NormalizeTest(unittest.TestCase):
    def test_citations_and_punctuation(self) -> None:
        self.assertEqual(normalize("  Rottweil [gq_0191]! "), "rottweil")
        self.assertEqual(normalize("Weiß, ich – nicht."), "weiß ich nicht")


class MetricsTest(unittest.TestCase):
    def test_token_f1_ignores_citations_and_case(self) -> None:
        self.assertEqual(token_f1("Rottweil [gq_0191]", "Rottweil"), 1.0)
        self.assertAlmostEqual(token_f1("in Rottweil", "Rottweil"), 2 / 3)
        self.assertEqual(token_f1("Rottweil", "Berlin"), 0.0)

    def test_exact_match_and_contains_gold(self) -> None:
        self.assertTrue(exact_match("Rottweil [gq_0191].", "Rottweil"))
        self.assertTrue(contains_gold("Die Stadt ist Rottweil.", "Rottweil"))
        self.assertFalse(contains_gold("Die Stadt ist Rottweil.", ""))

    def test_abstention(self) -> None:
        self.assertTrue(is_abstention("Weiß ich nicht."))
        self.assertTrue(is_abstention("Das weiss ich nicht [gq_0001]."))
        self.assertFalse(is_abstention("Rottweil [gq_0191]"))
        self.assertFalse(
            is_abstention(
                "Ich weiß nicht, ob das stimmt, aber laut Kontext Rottweil [gq_0191]."
            )
        )

    def test_clean_negative_hits_skip_gold_sibling_and_answer(self) -> None:
        docs = pd.DataFrame(
            {
                "doc_id": ["gq_0", "gq_1", "gq_2", "gq_3", "gq_4"],
                "title": ["Thema", "Thema", "Anderes", "Fremd", "Fremd"],
                "text": [
                    "Gold",
                    "Geschwister",
                    "Enthält Rottweil",
                    "Nichts",
                    "Auch nichts",
                ],
            }
        )
        self.assertEqual(
            clean_negative_hits(docs, np.array([0, 1, 2, 3, 4]), "gq_0", "Rottweil", 3),
            [3, 4],
        )
        self.assertEqual(
            clean_negative_hits(docs, np.array([1, 2, 3, 4]), "gq_0", "Rottweil", 1),
            [3],
        )

    def test_clean_negative_hits_check_short_answer(self) -> None:
        docs = pd.DataFrame(
            {
                "doc_id": ["gq_0", "gq_1", "gq_2"],
                "title": ["Rom", "Italien", "Fremd"],
                "text": ["Gold", "Liegt in Rom.", "Nichts"],
            }
        )
        self.assertEqual(
            clean_negative_hits(docs, np.array([0, 1, 2]), "gq_0", "Rom", 3),
            [2],
        )

    def test_clean_negative_hits_ignore_stopword_answer(self) -> None:
        docs = pd.DataFrame(
            {
                "doc_id": ["gq_0", "gq_1"],
                "title": ["A", "B"],
                "text": ["Gold", "Der Text"],
            }
        )
        self.assertEqual(
            clean_negative_hits(docs, np.array([0, 1]), "gq_0", "der", 3),
            [1],
        )


class StructuredAnswerTest(unittest.TestCase):
    def test_parse_answer_accepts_fenced_json(self) -> None:
        raw = (
            "Hier:\n```json\n"
            '{"answer": "Rottweil", "sources": ["gq_0001"], '
            '"quote": "In Rottweil steht der Aufzug."}\n```'
        )
        data = parse_answer(raw)
        self.assertEqual(data["answer"], "Rottweil")
        self.assertEqual(data["sources"], ["gq_0001"])
        self.assertIsNone(parse_answer("keine json antwort"))
        self.assertIsNone(parse_answer('{"answer": 1}'))
        self.assertIsNone(parse_answer('{"answer": "x", "sources": "gq_1"}'))

    def test_parse_answer_skips_braces_and_extra_objects(self) -> None:
        raw = (
            'Hinweis {kein json}: {"answer": "Rottweil", '
            '"sources": ["gq_0001"], "quote": "Zitat"} '
            '{"answer": "Berlin", "sources": [], "quote": ""}'
        )
        self.assertEqual(parse_answer(raw)["answer"], "Rottweil")
        self.assertIsNone(parse_answer("{kein json}"))

    def test_validate_answer_checks_sources_and_quote(self) -> None:
        sources = {"gq_0001": "Titel: Aufzug\nIn Rottweil steht der Aufzug."}
        good = {
            "answer": "Rottweil",
            "sources": ["gq_0001"],
            "quote": "in Rottweil steht der aufzug",
        }
        self.assertEqual(validate_answer(good, sources), [])

        unknown = {**good, "sources": ["gq_9999"]}
        self.assertTrue(
            any(
                "unbekannte" in problem for problem in validate_answer(unknown, sources)
            )
        )
        wrong_quote = {**good, "quote": "In Berlin steht der Aufzug."}
        self.assertTrue(validate_answer(wrong_quote, sources))
        short_quote = {**good, "quote": "Rottweil steht"}
        self.assertIn("Belegzitat zu kurz", validate_answer(short_quote, sources))
        nacht_sources = {"gq_0001": "Titel: Nacht\nDie Nacht ist dunkel."}
        piece_quote = {**good, "quote": "acht"}
        self.assertTrue(validate_answer(piece_quote, nacht_sources))
        mid_word = {**good, "quote": "zugsanlagenbau ist groß"}
        word_sources = {"gq_0001": "Titel: Test\nDer Aufzugsanlagenbau ist groß."}
        self.assertTrue(
            any(
                "nicht im zitierten Kontext" in problem
                for problem in validate_answer(mid_word, word_sources)
            )
        )
        abstain = {"answer": "Weiß ich nicht", "sources": [], "quote": ""}
        self.assertEqual(validate_answer(abstain, sources), [])
        abstain_with_source = {**abstain, "sources": ["gq_0001"]}
        self.assertTrue(validate_answer(abstain_with_source, sources))

    def test_generate_retries_once_then_accepts(self) -> None:
        sources = {"gq_0001": "Titel: Aufzug\nIn Rottweil steht der Aufzug."}
        bad = '{"answer": "Rottweil", "sources": ["gq_0001"], "quote": "Berlin"}'
        good = (
            '{"answer": "Rottweil", "sources": ["gq_0001"], '
            '"quote": "In Rottweil steht der Aufzug."}'
        )
        with patch("rag_test.answer.chat", side_effect=[bad, good]) as chat:
            result = generate("Wo?", sources)
        self.assertEqual(chat.call_count, 2)
        prompt = chat.call_args_list[0].args[0][1]["content"]
        self.assertIn(
            '<context id="gq_0001">\nTitel: Aufzug\nIn Rottweil steht der Aufzug.\n</context>',
            prompt,
        )
        self.assertEqual(result["answer"], "Rottweil")
        self.assertTrue(result["grounded"])
        self.assertEqual(result["retries"], 1)
        self.assertEqual(result["problems"], [])

    def test_generate_falls_back_to_abstention(self) -> None:
        sources = {"gq_0001": "Titel: Aufzug\nIn Rottweil steht der Aufzug."}
        with patch("rag_test.answer.chat", return_value="keine json antwort") as chat:
            result = generate("Wo?", sources)
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(result["answer"], "Weiß ich nicht")
        self.assertFalse(result["grounded"])
        self.assertTrue(result["problems"])


class SummaryTest(unittest.TestCase):
    def test_summarize_handles_empty_rows(self) -> None:
        summary = summarize([], [], skipped_negatives=2)
        self.assertIsNone(summary["generation"]["false_abstention_rate"])
        self.assertEqual(summary["generation"]["latency_s_p95"], 0.0)
        self.assertEqual(summary["abstention"]["questions"], 0)
        self.assertEqual(summary["abstention"]["questions_skipped"], 2)

    def test_summarize_counts_false_abstention_only_on_retrieval_hits(self) -> None:
        hit = {
            "gold_id": "gq_0",
            "cited": [],
            "hit_ids": ["gq_0"],
            "grounded": False,
            "problems": ["keine Quelle"],
            "retries": 1,
            "retrieval_hit": True,
            "abstained": True,
            "latency_s": 1.0,
            "token_f1": 0.0,
            "exact_match": False,
            "contains_gold": False,
        }
        miss = {
            **hit,
            "gold_id": "gq_9",
            "problems": [],
            "retries": 0,
            "retrieval_hit": False,
            "abstained": False,
        }
        summary = summarize([hit, miss], [], skipped_negatives=0)
        generation = summary["generation"]
        self.assertEqual(generation["retrieval_hit_rate"], 0.5)
        self.assertEqual(generation["retrieved_questions"], 1)
        self.assertEqual(generation["false_abstentions"], 1)
        self.assertEqual(generation["false_abstention_rate"], 1.0)
        self.assertEqual(generation["validation_fallbacks"], 1)
        self.assertEqual(generation["repair_retries"], 1)


class ChatRetryTest(unittest.TestCase):
    def test_chat_retries_after_network_error(self) -> None:
        body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
        with (
            patch(
                "rag_test.answer.urllib.request.urlopen",
                side_effect=[urllib.error.URLError("down"), io.BytesIO(body)],
            ) as urlopen,
            patch("rag_test.answer.time.sleep") as sleep,
        ):
            result = chat([{"role": "user", "content": "hi"}])
        self.assertEqual(result, "ok")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once()

    def test_chat_raises_after_last_attempt(self) -> None:
        with (
            patch(
                "rag_test.answer.urllib.request.urlopen",
                side_effect=urllib.error.URLError("down"),
            ) as urlopen,
            patch("rag_test.answer.time.sleep"),
            self.assertRaises(urllib.error.URLError),
        ):
            chat([{"role": "user", "content": "hi"}])
        self.assertEqual(urlopen.call_count, 3)


if __name__ == "__main__":
    unittest.main()
