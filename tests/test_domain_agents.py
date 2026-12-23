import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import initialize_db
from schema_tool import inspect_database_schema
from domain_agents import generate_domain_sql
from llm_sql import SqlGeneration


class DomainAgentTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)

        self.db_path = Path(temp_dir.name) / "test.db"
        initialize_db(self.db_path)
        self.schema = inspect_database_schema(self.db_path)

    def test_specialists_use_scoped_schemas(self):
        expected = {
            "customers": {"customers", "orders", "order_items"},
            "orders": {"orders", "order_items", "customers"},
            "products": {"products", "order_items"},
        }

        generated = SqlGeneration(
            sql="SELECT 1",
            explanation="Test response.",
        )

        with patch(
            "domain_agents.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            for domain, tables in expected.items():
                with self.subTest(domain=domain):
                    generate_domain_sql(
                        "Test question",
                        domain,
                        self.schema,
                        self.db_path,
                    )

                    kwargs = mock_generator.call_args.kwargs

                    self.assertEqual(
                        set(kwargs["schema"]), tables
                    )
                    self.assertTrue(kwargs["instructions"])

    def test_rejects_unknown_domain(self):
        with self.assertRaises(ValueError):
            generate_domain_sql(
                "Test", "invalid", self.schema, self.db_path
            )

    def test_rejects_missing_required_tables(self):
        with self.assertRaises(ValueError):
            generate_domain_sql(
                "Test", "products", {}, self.db_path
            )

    def test_specialist_uses_retrieved_schema(self):
        retrieved = {
            "products": self.schema["products"]
        }

        generated = SqlGeneration(
            sql="SELECT name FROM products",
            explanation="Lists products.",
        )

        with patch(
            "domain_agents.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            generate_domain_sql(
                "List products",
                "products",
                self.schema,
                self.db_path,
                retrieved_schema=retrieved,
            )

        self.assertEqual(
            set(mock_generator.call_args.kwargs["schema"]),
            {"products"},
        )

if __name__ == "__main__":
    unittest.main()