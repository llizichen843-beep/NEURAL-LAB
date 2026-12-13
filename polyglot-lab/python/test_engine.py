import unittest
from pathlib import Path

from engine import search, tokenize

CORPUS = str(Path(__file__).resolve().parent.parent / "data" / "corpus.tsv")


class EngineTests(unittest.TestCase):
    def test_tokenize(self):
        self.assertIn("知识", tokenize("知识库 RAG"))
        self.assertIn("rag", tokenize("知识库 RAG"))

    def test_top_hit(self):
        self.assertEqual(search(CORPUS, "Rust 内存安全")[0][0], "rust")


if __name__ == "__main__":
    unittest.main()
