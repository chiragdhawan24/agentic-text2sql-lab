import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import initialize_db
from agent_graph import build_graph
from llm_sql import SqlGeneration

from router_agent import RoutingDecision
from schema_tool import inspect_database_schema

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
    
    def test_automatic_product_routing(self):
        decision = RoutingDecision(
            domain="products",
            reason="Product-related question.",
        )

        generated = SqlGeneration(
            sql="SELECT name FROM products ORDER BY name",
            explanation="Lists products.",
        )

        with patch(
            "agent_graph.route_question",
            return_value=decision,
        ) as mock_router, patch(
            "agent_graph.generate_domain_sql",
            return_value=generated,
        ) as mock_agent:
            state = build_graph().invoke({
                "question": "List products",
                "domain": "auto",
                "db_path": self.db_path,
            })

        self.assertEqual(state["domain"], "products")
        self.assertEqual(
            state["result"]["rows"],
            [["Keyboard"], ["Mouse"], ["USB Hub"]],
        )
        mock_router.assert_called_once()
        self.assertEqual(
            mock_agent.call_args.kwargs["domain"], "products"
        )

    def test_general_fallback_for_cross_domain_question(self):
        decision = RoutingDecision(
            domain="general",
            reason="Requires customer and product tables.",
        )

        generated = SqlGeneration(
            sql=(
                "SELECT c.name, p.name FROM customers c "
                "JOIN orders o ON c.customer_id = o.customer_id "
                "JOIN order_items oi ON o.order_id = oi.order_id "
                "JOIN products p ON oi.product_id = p.product_id "
                "ORDER BY c.name, p.name"
            ),
            explanation="Lists customers and purchased products.",
        )

        with patch(
            "agent_graph.route_question",
            return_value=decision,
        ), patch(
            "agent_graph.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            state = build_graph().invoke({
                "question": "Show customers and their purchased products",
                "domain": "auto",
                "db_path": self.db_path,
            })

        self.assertEqual(state["domain"], "general")
        self.assertEqual(len(state["result"]["rows"]), 3)
        mock_generator.assert_called_once()

    def test_manual_selection_skips_router(self):
        generated = SqlGeneration(
            sql="SELECT COUNT(*) FROM products",
            explanation="Counts products.",
        )

        with patch(
            "agent_graph.route_question"
        ) as mock_router, patch(
            "agent_graph.generate_domain_sql",
            return_value=generated,
        ):
            state = build_graph().invoke({
                "question": "Count products",
                "domain": "products",
                "db_path": self.db_path,
            })

        mock_router.assert_not_called()
        self.assertEqual(state["domain"], "products")
        self.assertEqual(state["result"]["rows"], [[3]])

    def test_rag_supplies_schema_to_general_agent(self):
        schema = inspect_database_schema(self.db_path)

        retrieved = {
            "order_items": schema["order_items"]
        }

        generated = SqlGeneration(
            sql="SELECT SUM(quantity * unit_price) FROM order_items",
            explanation="Calculates revenue.",
        )

        with patch(
            "agent_graph.retrieve_schema",
            return_value=retrieved,
        ) as mock_retriever, patch(
            "agent_graph.generate_structured_sql",
            return_value=generated,
        ) as mock_generator:
            state = build_graph().invoke({
                "question": "Total revenue?",
                "domain": "general",
                "rag_enabled": True,
                "db_path": self.db_path,
            })

        mock_retriever.assert_called_once()
        self.assertEqual(
            mock_generator.call_args.kwargs["schema"],
            retrieved,
        )
        self.assertEqual(state["result"]["rows"], [[320.0]])

    def test_rag_supplies_schema_to_specialist(self):
        schema = inspect_database_schema(self.db_path)

        retrieved = {
            "products": schema["products"]
        }

        generated = SqlGeneration(
            sql="SELECT name FROM products ORDER BY name",
            explanation="Lists products.",
        )

        with patch(
            "agent_graph.retrieve_schema",
            return_value=retrieved,
        ) as mock_retriever, patch(
            "agent_graph.generate_domain_sql",
            return_value=generated,
        ) as mock_agent:
            state = build_graph().invoke({
                "question": "List products",
                "domain": "products",
                "rag_enabled": True,
                "db_path": self.db_path,
            })

        candidate_schema = (
            mock_retriever.call_args.kwargs["schema"]
        )

        self.assertEqual(
            set(candidate_schema),
            {"products", "order_items"},
        )
        self.assertEqual(
            mock_agent.call_args.kwargs["retrieved_schema"],
            retrieved,
        )
        self.assertEqual(len(state["result"]["rows"]), 3)

if __name__ == "__main__":
    unittest.main()