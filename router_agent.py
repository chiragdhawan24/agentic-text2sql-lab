import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict


class RoutingDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: Literal["customers", "orders", "products", "general"]
    reason: str


def route_question(question: str, client=None) -> RoutingDecision:
    if not question.strip():
        raise ValueError("Question cannot be empty")

    load_dotenv()

    if client is None:
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("Add GROQ_API_KEY to your .env file")

        from groq import Groq
        client = Groq()

    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a routing agent for an e-commerce "
                    "Text-to-SQL application.\n"
                    "Select exactly one domain:\n"
                    "customers: customer activity, spending, and behavior.\n"
                    "orders: order counts, totals, and order analysis.\n"
                    "products: product sales, quantities, and performance.\n"
                    "general: questions spanning multiple domains, "
                    "or questions where the correct domain is unclear.\n"
                    "Return the domain and a brief reason. "
                    "Do not generate SQL."
                ),
            },
            {"role": "user", "content": question},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "routing_decision",
                "strict": True,
                "schema": RoutingDecision.model_json_schema(),
            },
        },
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("Router returned an empty response")

    return RoutingDecision.model_validate_json(content)