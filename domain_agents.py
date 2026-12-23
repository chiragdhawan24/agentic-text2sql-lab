from pathlib import Path

from app import DB_PATH
from llm_sql import SqlGeneration, generate_structured_sql


DOMAIN_CONFIG = {
    "customers": {
        "tables": ("customers", "orders", "order_items"),
        "instructions": (
            "You are a Customer Analytics SQL specialist. "
            "Focus on customer activity, order counts, "
            "and customer spending."
        ),
    },
    "orders": {
        "tables": ("orders", "order_items", "customers"),
        "instructions": (
            "You are an Orders Analytics SQL specialist. "
            "Focus on order totals, quantities, "
            "and order-level analysis."
        ),
    },
    "products": {
        "tables": ("products", "order_items"),
        "instructions": (
            "You are a Product Analytics SQL specialist. "
            "Focus on product performance, sales volume, "
            "and product revenue."
        ),
    },
}

def generate_domain_sql(
    question: str,
    domain: str,
    schema: dict,
    db_path: Path = DB_PATH,
    retrieved_schema: dict | None = None,
) -> SqlGeneration:
    if domain not in DOMAIN_CONFIG:
        raise ValueError(f"Unknown domain: {domain}")

    config = DOMAIN_CONFIG[domain]

    # Ensure every required table actually exists.
    missing = set(config["tables"]) - set(schema)

    if missing:
        raise ValueError(
            f"Missing tables for {domain}: {sorted(missing)}"
        )

    # Give this specialist only its relevant schema.
    scoped_schema = {
        table: schema[table]
        for table in config["tables"]
        if retrieved_schema is None or table in retrieved_schema
    }

    if not scoped_schema:
        raise ValueError("No relevant tables retrieved")

    return generate_structured_sql(
        question=question,
        db_path=db_path,
        schema=scoped_schema,
        instructions=config["instructions"],
    )