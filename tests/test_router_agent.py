import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from pydantic import ValidationError

from router_agent import route_question


class RouterAgentTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.set_response(
            '{"domain":"products","reason":"Product analytics."}'
        )

    def set_response(self, content):
        self.client.chat.completions.create.return_value = (
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=content)
                    )
                ]
            )
        )

    def test_selects_product_domain(self):
        decision = route_question(
            "Which product sold the most?",
            client=self.client,
        )

        self.assertEqual(decision.domain, "products")
        self.assertEqual(decision.reason, "Product analytics.")

    def test_requests_strict_schema(self):
        route_question("List products", client=self.client)

        config = (
            self.client.chat.completions.create
            .call_args.kwargs["response_format"]
        )

        self.assertEqual(config["type"], "json_schema")
        self.assertTrue(config["json_schema"]["strict"])

    def test_rejects_invalid_domain(self):
        self.set_response(
            '{"domain":"payments","reason":"Invalid domain."}'
        )

        with self.assertRaises(ValidationError):
            route_question("List payments", client=self.client)

    def test_rejects_empty_question(self):
        with self.assertRaises(ValueError):
            route_question("   ", client=self.client)

        self.client.chat.completions.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()