import tempfile
import unittest
from pathlib import Path

from app import initialize_db
from schema_tool import inspect_database_schema
from schema_rag import retrieve_schema


class FakeEmbeddingModel:
    """Deterministic vectors; no model download required."""

    def encode(self, texts, normalize_embeddings=False):
        assert normalize_embeddings

        vectors = {
            "customers": [1, 0, 0, 0],
            "orders": [0, 1, 0, 0],
            "order_items": [0, 0, 1, 0],
            "products": [0, 0, 0, 1],
        }

        question = texts[0].lower()

        if "customers" in question:
            query_vector = [1, 0, 0, 1]
        else:
            query_vector = [0, 0, 1, 1]

        document_vectors = [
            vectors[text.splitlines()[0].removeprefix("Table: ")]
            for text in texts[1:]
        ]

        return [query_vector, *document_vectors]


class SchemaRagTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)

        self.db_path = Path(temp_dir.name) / "test.db"
        initialize_db(self.db_path)

        self.schema = inspect_database_schema(self.db_path)
        self.model = FakeEmbeddingModel()

    def test_retrieves_relevant_tables(self):
        result = retrieve_schema(
            "Which product generated revenue?",
            self.schema,
            model=self.model,
        )

        self.assertEqual(
            set(result),
            {"products", "order_items"},
        )

    def test_includes_join_bridge_tables(self):
        result = retrieve_schema(
            "Which customers bought which products?",
            self.schema,
            model=self.model,
        )

        self.assertEqual(
            set(result),
            {"customers", "orders", "order_items", "products"},
        )

    def test_rejects_invalid_top_k(self):
        with self.assertRaises(ValueError):
            retrieve_schema(
                "Revenue",
                self.schema,
                top_k=0,
                model=self.model,
            )

    def test_rejects_empty_schema(self):
        with self.assertRaises(ValueError):
            retrieve_schema(
                "Revenue",
                {},
                model=self.model,
            )


if __name__ == "__main__":
    unittest.main()