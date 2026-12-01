import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import initialize_db
from agent_graph import build_graph
from llm_sql import SqlGeneration


class AgentGraphTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)

        self.db_path = Path(temp_dir.name) / "test.db"
        initialize_db(self.db_path)

    def test_graph_executes_query(self):
        generated = SqlGeneration(
            sql=(
                "SELECT SUM(quantity * unit_price) AS revenue "
                "FROM order_items"
            ),
            explanation="Calculates total revenue.",
        )

        with patch(
            "agent_graph.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            state = build_graph().invoke({
                "question": "What is the total revenue?",
                "db_path": self.db_path,
            })

        self.assertEqual(state["result"]["rows"], [[320.0]])
        self.assertEqual(
            state["explanation"],
            "Calculates total revenue.",
        )

        # Verify that schema inspection reached the LLM node
        schema = mock_generator.call_args.kwargs["schema"]
        self.assertIn("order_items", schema)

    def test_unsafe_sql_is_rejected(self):
        generated = SqlGeneration(
            sql="DELETE FROM customers",
            explanation="Unsafe operation.",
        )

        with patch(
            "agent_graph.generate_structured_sql",
            return_value=generated,
        ):
            with self.assertRaises(ValueError):
                build_graph().invoke({
                    "question": "Delete all customers",
                    "db_path": self.db_path,
                })

        # Confirm no records were deleted
        with sqlite3.connect(self.db_path) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM customers"
            ).fetchone()[0]

        self.assertEqual(count, 2)

    def test_missing_database_is_rejected(self):
        with patch(
            "agent_graph.generate_structured_sql"
        ) as mock_generator:
            with self.assertRaises(FileNotFoundError):
                build_graph().invoke({
                    "question": "List customers",
                    "db_path": self.db_path.parent / "missing.db",
                })

            mock_generator.assert_not_called()

    def test_empty_question_is_rejected(self):
        with patch(
            "agent_graph.generate_structured_sql"
        ) as mock_generator:
            with self.assertRaises(ValueError):
                build_graph().invoke({
                    "question": "   ",
                    "db_path": self.db_path,
                })

            mock_generator.assert_not_called()

    def test_repairs_invalid_sql(self):
        responses = [
            SqlGeneration(
                sql="SELECT fake_column FROM customers",
                explanation="Initial incorrect query.",
            ),
            SqlGeneration(
                sql="SELECT name FROM customers ORDER BY name",
                explanation="Corrected customer query.",
            ),
        ]

        with patch(
            "agent_graph.generate_structured_sql",
            side_effect=responses,
        ) as mock_generator:
            state = build_graph().invoke({
                "question": "List customers",
                "db_path": self.db_path,
            })

        self.assertEqual(state["attempts"], 2)
        self.assertIsNone(state["error"])
        self.assertEqual(
            state["result"]["rows"],
            [["Ava"], ["Noah"]],
        )
        self.assertEqual(mock_generator.call_count, 2)

        # Confirm the error was passed back to the LLM.
        repair_prompt = mock_generator.call_args_list[1].kwargs[
            "question"
        ]

        self.assertIn("fake_column", repair_prompt)
        self.assertIn("no such column", repair_prompt)

    def test_stops_after_max_attempts(self):
        generated = SqlGeneration(
            sql="SELECT fake_column FROM customers",
            explanation="Invalid query.",
        )

        with patch(
            "agent_graph.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            state = build_graph().invoke({
                "question": "List customers",
                "db_path": self.db_path,
            })

        self.assertEqual(state["attempts"], 3)
        self.assertEqual(mock_generator.call_count, 3)
        self.assertIsNone(state["result"])
        self.assertIn("no such column", state["error"])

    def test_authorization_errors_are_not_retried(self):
        generated = SqlGeneration(
            sql="SELECT load_extension('example')",
            explanation="Disallowed operation.",
        )

        with patch(
            "agent_graph.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            with self.assertRaises(sqlite3.DatabaseError):
                build_graph().invoke({
                    "question": "Load extension",
                    "db_path": self.db_path,
                })

        self.assertEqual(mock_generator.call_count, 1)

    def test_product_agent_executes_query(self):
        generated = SqlGeneration(
            sql="SELECT name FROM products ORDER BY name",
            explanation="Lists products.",
        )

        with patch(
            "agent_graph.generate_domain_sql",
            return_value=generated,
        ) as mock_agent:
            state = build_graph().invoke({
                "question": "List products",
                "domain": "products",
                "db_path": self.db_path,
            })

        self.assertEqual(
            state["result"]["rows"],
            [["Keyboard"], ["Mouse"], ["USB Hub"]],
        )
        self.assertEqual(
            mock_agent.call_args.kwargs["domain"],
            "products",
        )
        self.assertEqual(state["attempts"], 1)

    def test_specialist_preserved_during_repair(self):
        responses = [
            SqlGeneration(
                sql="SELECT fake_column FROM products",
                explanation="Incorrect query.",
            ),
            SqlGeneration(
                sql="SELECT name FROM products ORDER BY name",
                explanation="Corrected query.",
            ),
        ]

        with patch(
            "agent_graph.generate_domain_sql",
            side_effect=responses,
        ) as mock_agent:
            state = build_graph().invoke({
                "question": "List products",
                "domain": "products",
                "db_path": self.db_path,
            })

        self.assertEqual(state["attempts"], 2)
        self.assertIsNone(state["error"])
        self.assertEqual(mock_agent.call_count, 2)

        for call in mock_agent.call_args_list:
            self.assertEqual(
                call.kwargs["domain"], "products"
            )

    def test_unknown_domain_is_rejected(self):
        with self.assertRaises(ValueError):
            build_graph().invoke({
                "question": "List customers",
                "domain": "invalid",
                "db_path": self.db_path,
            })
    
if __name__ == "__main__":
    unittest.main()