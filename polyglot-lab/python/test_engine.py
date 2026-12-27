import unittest
from pathlib import Path
from unittest import mock

import engine
from engine import parse_top_k, search, tokenize

CORPUS = str(Path(__file__).resolve().parent.parent / "data" / "corpus.tsv")


class EngineTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertIn("知识", tokenize("知识库 RAG"))
        self.assertIn("rag", tokenize("知识库 RAG"))

    def test_top_hit(self):
        self.assertEqual(search(CORPUS, "Rust 内存安全")[0][0], "rust")

    def test_query_tokenised_once_not_per_document(self):
        # Regression: search() used to re-tokenise (and re-sort) the query
        # inside the per-document loop -- once per corpus document.
        query = "Rust 内存安全"
        with mock.patch.object(
            engine, "tokenize", wraps=engine.tokenize
        ) as counting:
            results = search(CORPUS, query)
        query_calls = [
            call for call in counting.call_args_list if call.args == (query,)
        ]
        self.assertEqual(len(query_calls), 1)
        self.assertEqual(results[0][0], "rust")

    def test_top_k_boundaries(self):
        # Spec: top_k <= 0 means no results (never slice from the end);
        # a huge top_k returns every match.
        self.assertEqual(search(CORPUS, "检索", 0), [])
        self.assertEqual(search(CORPUS, "检索", -1), [])
        self.assertEqual(search(CORPUS, "检索", -100), [])
        all_results = search(CORPUS, "检索", 100000)
        self.assertTrue(all_results)
        self.assertEqual(search(CORPUS, "检索", 10**30), all_results)

    def test_parse_top_k_non_numeric_keeps_default(self):
        # Spec: only an optional sign + ASCII digits is numeric;
        # anything else keeps the default of 5 instead of raising.
        self.assertEqual(parse_top_k(None), 5)
        for arg in ("abc", "3.5", "3abc", " 3", "1_0", "", "+", "-"):
            self.assertEqual(parse_top_k(arg), 5, arg)
        self.assertEqual(parse_top_k("3"), 3)
        self.assertEqual(parse_top_k("+3"), 3)
        self.assertEqual(parse_top_k("-1"), -1)
        self.assertEqual(parse_top_k("0"), 0)
        # Absurdly long digit strings clamp instead of tripping
        # Python's int-string digit limit.
        self.assertGreater(parse_top_k("9" * 5000), 0)
        self.assertLess(parse_top_k("-" + "9" * 5000), 0)

    def test_scores_unchanged_and_duplicate_terms_count_once(self):
        results = search(CORPUS, "Rust 内存安全")
        self.assertEqual(results[0][0], "rust")
        self.assertAlmostEqual(results[0][1], 17.768258071731456, places=12)
        # Unique query terms only (spec): repeating a term changes nothing.
        self.assertEqual(search(CORPUS, "Rust Rust 内存安全 内存安全"), results)


if __name__ == "__main__":
    unittest.main()
