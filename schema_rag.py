from collections import deque
from functools import lru_cache

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# Small business glossary to improve semantic retrieval.
TABLE_DESCRIPTIONS = {
    "customers": (
        "Customer profiles, buyers, names, and customer identity."
    ),
    "orders": (
        "Order headers, purchases, customer transactions, "
        "and order counts."
    ),
    "order_items": (
        "Order line items, quantities, unit prices, "
        "sales, spending, and revenue."
    ),
    "products": (
        "Product catalog, merchandise, item names, "
        "and product performance."
    ),
}


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)


def describe_table(name: str, metadata: dict) -> str:
    columns = ", ".join(
        f"{col['name']} ({col['type']})"
        for col in metadata["columns"]
    )

    relationships = ", ".join(
        f"{fk['column']} -> "
        f"{fk['references_table']}.{fk['references_column']}"
        for fk in metadata["foreign_keys"]
    ) or "none"

    return (
        f"Table: {name}\n"
        f"Description: {TABLE_DESCRIPTIONS.get(name, '')}\n"
        f"Columns: {columns}\n"
        f"Foreign keys: {relationships}"
    )


def shortest_path(schema: dict, start: str, target: str) -> list[str]:
    """Find joining tables using foreign-key relationships."""
    neighbors = {table: set() for table in schema}

    for table, metadata in schema.items():
        for fk in metadata["foreign_keys"]:
            parent = fk["references_table"]

            if parent in neighbors:
                neighbors[table].add(parent)
                neighbors[parent].add(table)

    pending = deque([(start, [start])])
    visited = {start}

    while pending:
        current, path = pending.popleft()

        if current == target:
            return path

        for neighbor in sorted(neighbors[current] - visited):
            visited.add(neighbor)
            pending.append((neighbor, path + [neighbor]))

    return []


def retrieve_schema(
    question: str,
    schema: dict,
    top_k: int = 2,
    model=None,
) -> dict:
    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not schema:
        raise ValueError("Database schema is empty")

    if top_k < 1:
        raise ValueError("top_k must be positive")

    model = model if model is not None else get_embedding_model()

    table_names = list(schema)

    documents = [
        describe_table(name, schema[name])
        for name in table_names
    ]

    # Generate normalized query and document embeddings.
    embeddings = model.encode(
        [question, *documents],
        normalize_embeddings=True,
    )

    query_vector = embeddings[0]

    # Dot product of normalized vectors = cosine similarity.
    scores = [
        sum(
            float(a) * float(b)
            for a, b in zip(query_vector, vector)
        )
        for vector in embeddings[1:]
    ]

    ranked = sorted(
        zip(table_names, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    selected_names = [
        name for name, _ in ranked[:top_k]
    ]

    selected = set(selected_names)

    # Include intermediate tables needed for JOINs.
    for name in selected_names[1:]:
        selected.update(
            shortest_path(schema, selected_names[0], name)
        )

    return {
        name: metadata
        for name, metadata in schema.items()
        if name in selected
    }


if __name__ == "__main__":
    import json
    import sys

    from schema_tool import inspect_database_schema

    question = (
        " ".join(sys.argv[1:])
        or "Which product generated the most revenue?"
    )

    retrieved = retrieve_schema(
        question,
        inspect_database_schema(),
    )

    print(json.dumps({
        "question": question,
        "retrieved_tables": list(retrieved),
    }, indent=2))