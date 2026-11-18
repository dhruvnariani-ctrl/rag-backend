
import unittest
from unittest.mock import Mock

from reranker import Reranker


def candidate(chunk_id, rank, text):
    return {
        "chunk_id": chunk_id,
        "document": "test",
        "rank": rank,
        "score": 0.9 - rank * 0.01,
        "text": text,
        "metadata": {},
        "relationships": [],
        "image_assets": [],
        "warnings": [],
    }


class TestReranker(unittest.TestCase):
    def test_empty_input(self):
        r = Reranker(enabled=True)
        self.assertEqual(r.rerank("question", []), [])
        self.assertEqual(r.last_status, "empty")
        self.assertFalse(r._load_attempted)

    def test_rerank_preserves_fields_and_dense_scores(self):
        r = Reranker(enabled=True)
        r._load_model = Mock(return_value=Mock(
            predict=Mock(return_value=[0.1, 0.9])
        ))

        original = [
            candidate("a", 1, "weak"),
            candidate("b", 2, "strong"),
        ]

        result = r.rerank("question", original)

        self.assertEqual([c["chunk_id"] for c in result], ["b", "a"])
        self.assertEqual([c["rerank_rank"] for c in result], [1, 2])
        self.assertEqual([c["rerank_score"] for c in result], [0.9, 0.1])
        self.assertTrue(all(c["rerank_status"] == "ok" for c in result))

        # Original dense rank and score are unchanged.
        self.assertEqual(result[0]["rank"], 2)
        self.assertEqual(result[0]["score"], original[1]["score"])
        self.assertEqual(original[0]["rank"], 1)
        self.assertNotIn("rerank_score", original[0])

    def test_dense_fallback_when_disabled(self):
        r = Reranker(enabled=False)
        original = [
            candidate("b", 2, "second"),
            candidate("a", 1, "first"),
        ]

        result = r.rerank("question", original)

        self.assertEqual([c["chunk_id"] for c in result], ["a", "b"])
        self.assertTrue(all(c["rerank_status"] == "fallback" for c in result))
        self.assertTrue(all(c["rerank_score"] is None for c in result))
        self.assertEqual(r.last_status, "fallback")

    def test_scoring_failure_falls_back(self):
        r = Reranker(enabled=True)
        model = Mock()
        model.predict.side_effect = RuntimeError("test failure")
        r._load_model = Mock(return_value=model)

        result = r.rerank(
            "question",
            [candidate("b", 2, "second"), candidate("a", 1, "first")],
        )

        self.assertEqual([c["chunk_id"] for c in result], ["a", "b"])
        self.assertEqual(r.last_status, "fallback")
        self.assertIn("test failure", r.last_error)

    def test_prunes_relationship_block(self):
        c = candidate(
            "x",
            1,
            'Risk: material mismatch\n'
            'relationships: [\n'
            '  {"source_id": "x", "target_id": "y"},\n'
            ']\n'
            'Action: verify incoming material',
        )

        text = Reranker._scoring_text(c)

        self.assertIn("Risk: material mismatch", text)
        self.assertIn("Action: verify incoming material", text)
        self.assertNotIn("relationships:", text)
        self.assertNotIn("source_id", text)

    def test_load_failure_is_cached(self):
        r = Reranker(enabled=True)
        r._load_attempted = True
        r._model = None
        r.last_error = "ImportError: unavailable"

        result = r.rerank("question", [candidate("a", 1, "text")])

        self.assertEqual(result[0]["rerank_status"], "fallback")
        self.assertEqual(r.last_status, "fallback")


if __name__ == "__main__":
    unittest.main()
