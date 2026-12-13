import argparse
import hashlib
import json
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import pymupdf
from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_PDF = ROOT_DIR / "data" / "WHO Model List of Essential Medicines, 24th list.pdf"
MAX_TOKENS = 4_096
MAX_RESPONSE_SPLITS = 3
ENTITY_TYPES = {
    "medicine": "Medicine",
    "indication": "Indication",
    "therapeuticclass": "TherapeuticClass",
    "dosageform": "DosageForm",
    "route": "Route",
    "strength": "Strength",
    "population": "Population",
}
RELATIONSHIP_TYPES = {
    "treats": "TREATS",
    "hasform": "HAS_FORM",
    "hasstrength": "HAS_STRENGTH",
    "administeredby": "ADMINISTERED_BY",
    "recommendedfor": "RECOMMENDED_FOR",
    "memberof": "MEMBER_OF",
    "associatedwith": "ASSOCIATED_WITH",
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    text: str
    pages: list[int]


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    with pymupdf.open(pdf_path) as document:
        pages = [
            (page_number, page.get_text("text").strip())
            for page_number, page in enumerate(document, start=1)
        ]
    pages = [(page_number, text) for page_number, text in pages if text]
    if not pages:
        raise ValueError(
            f"No extractable text found in {pdf_path.name}; scanned PDFs need OCR first."
        )
    return pages


def build_page_chunks(pages: list[tuple[int, str]]) -> list[TextChunk]:
    return [
        TextChunk(text=f"[Page {page_number}]\n{text}", pages=[page_number])
        for page_number, text in pages
    ]


def _normalise_token(value: str) -> str:
    return re.sub(r"[\s_-]+", "", value).casefold()


def _parse_model_json(response: dict[str, Any]) -> dict[str, Any]:
    content = response.get("output", {}).get("message", {}).get("content", [])
    text = "\n".join(
        item["text"] for item in content if isinstance(item, dict) and "text" in item
    ).strip()
    if not text:
        raise ValueError("Bedrock returned an empty response.")

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Bedrock response did not contain a JSON object.")

    result = json.loads(text[start : end + 1])
    if not isinstance(result, dict):
        raise ValueError("Bedrock response JSON must be an object.")
    if not isinstance(result.get("entities"), list):
        raise ValueError("Bedrock response must contain an entities list.")
    if not isinstance(result.get("relationships"), list):
        raise ValueError("Bedrock response must contain a relationships list.")
    return result


def _split_chunk(chunk: TextChunk) -> tuple[TextChunk, TextChunk]:
    midpoint = len(chunk.text) // 2
    split_at = chunk.text.rfind("\n", 0, midpoint)
    if split_at <= 0:
        split_at = chunk.text.rfind(" ", 0, midpoint)
    if split_at <= 0:
        split_at = midpoint
    left, right = chunk.text[:split_at].strip(), chunk.text[split_at:].strip()
    if not left or not right:
        raise ValueError("Could not split malformed Bedrock request into smaller chunks.")
    return TextChunk(left, chunk.pages), TextChunk(right, chunk.pages)


def extract_graph_data(
    client: Any,
    model_id: str,
    chunk: TextChunk,
    chunk_number: int,
    split_depth: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    prompt = f"""Extract only facts explicitly stated in the supplied WHO essential medicines text.
Do not infer facts or use outside knowledge. Return one JSON object with exactly these
top-level arrays:
- "entities": objects with "name" and "type"
- "relationships": objects with "source_name", "source_type", "relationship",
  "target_name", and "target_type"

Allowed entity types: Medicine, Indication, TherapeuticClass, DosageForm, Route,
Strength, Population.
Allowed relationship types: TREATS, HAS_FORM, HAS_STRENGTH, ADMINISTERED_BY,
RECOMMENDED_FOR, MEMBER_OF, ASSOCIATED_WITH.
Use exact entity names from the text. Include both endpoints in entities. Avoid
duplicate entities and relationships. If no supported facts are present, return
empty arrays. Return valid JSON only, without markdown or commentary.

TEXT:
{chunk.text}"""
    response = client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": 0.0},
    )
    stop_reason = response.get("stopReason", "unknown")
    try:
        if stop_reason == "max_tokens":
            raise ValueError("Bedrock reached its output token limit.")
        data = _parse_model_json(response)
    except ValueError as error:
        if split_depth >= MAX_RESPONSE_SPLITS:
            raise ValueError(
                f"Invalid Bedrock response for chunk {chunk_number} after "
                f"{split_depth} splits (stopReason={stop_reason}): {error}"
            ) from error

        logger.warning(
            "Bedrock response for chunk %d was invalid or truncated "
            "(stopReason=%s); retrying as smaller chunks.",
            chunk_number,
            stop_reason,
        )
        left, right = _split_chunk(chunk)
        left_entities, left_relationships = extract_graph_data(
            client, model_id, left, chunk_number, split_depth + 1
        )
        right_entities, right_relationships = extract_graph_data(
            client, model_id, right, chunk_number, split_depth + 1
        )
        return (
            left_entities + right_entities,
            left_relationships + right_relationships,
        )

    entities: list[dict[str, Any]] = []
    entity_keys: set[tuple[str, str]] = set()
    for item in data["entities"]:
        if not isinstance(item, dict):
            continue
        name, raw_type = item.get("name"), item.get("type")
        if not isinstance(name, str) or not isinstance(raw_type, str):
            continue
        name = name.strip()
        entity_type = ENTITY_TYPES.get(_normalise_token(raw_type))
        if not name or not entity_type:
            continue
        key = (entity_type, name.casefold())
        if key not in entity_keys:
            entities.append({"name": name, "type": entity_type})
            entity_keys.add(key)

    entity_by_key = {
        (entity["type"], entity["name"].casefold()): entity for entity in entities
    }
    relationships: list[dict[str, Any]] = []
    for item in data["relationships"]:
        if not isinstance(item, dict):
            continue
        source_name, source_type = item.get("source_name"), item.get("source_type")
        target_name, target_type = item.get("target_name"), item.get("target_type")
        raw_relationship = item.get("relationship")
        if not all(
            isinstance(value, str)
            for value in (source_name, source_type, target_name, target_type, raw_relationship)
        ):
            continue
        source_name, target_name = source_name.strip(), target_name.strip()
        source_type = ENTITY_TYPES.get(_normalise_token(source_type))
        target_type = ENTITY_TYPES.get(_normalise_token(target_type))
        relationship_type = RELATIONSHIP_TYPES.get(_normalise_token(raw_relationship))
        if not source_name or not target_name or not source_type or not target_type:
            continue
        if not relationship_type:
            continue
        if (source_type, source_name.casefold()) not in entity_by_key:
            continue
        if (target_type, target_name.casefold()) not in entity_by_key:
            continue
        relationships.append(
            {
                "source_name": source_name,
                "source_type": source_type,
                "target_name": target_name,
                "target_type": target_type,
                "type": relationship_type,
            }
        )

    return entities, relationships


def _entity_id(entity_type: str, name: str) -> str:
    value = unicodedata.normalize("NFKC", f"{entity_type}:{name}").casefold().strip()
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def collect_graph(
    client: Any, model_id: str, chunks: list[TextChunk]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    entities: dict[str, dict[str, Any]] = {}
    relationships: dict[tuple[str, str, str], dict[str, Any]] = {}

    for chunk_number, chunk in enumerate(chunks, start=1):
        logger.info("Extracting chunk %d/%d (pages %s)", chunk_number, len(chunks), chunk.pages)
        chunk_entities, chunk_relationships = extract_graph_data(
            client, model_id, chunk, chunk_number
        )
        ids_by_key: dict[tuple[str, str], str] = {}
        for entity in chunk_entities:
            entity_id = _entity_id(entity["type"], entity["name"])
            key = (entity["type"], entity["name"].casefold())
            ids_by_key[key] = entity_id
            record = entities.setdefault(
                entity_id,
                {
                    "id": entity_id,
                    "name": entity["name"],
                    "type": entity["type"],
                    "source_pages": set(),
                },
            )
            record["source_pages"].update(chunk.pages)

        for relationship in chunk_relationships:
            source_id = ids_by_key[
                (relationship["source_type"], relationship["source_name"].casefold())
            ]
            target_id = ids_by_key[
                (relationship["target_type"], relationship["target_name"].casefold())
            ]
            key = (source_id, relationship["type"], target_id)
            record = relationships.setdefault(
                key,
                {
                    "source_id": source_id,
                    "target_id": target_id,
                    "type": relationship["type"],
                    "source_pages": set(),
                },
            )
            record["source_pages"].update(chunk.pages)

    for record in entities.values():
        record["source_pages"] = sorted(record["source_pages"])
    for record in relationships.values():
        record["source_pages"] = sorted(record["source_pages"])
    return list(entities.values()), list(relationships.values())


def write_graph_to_neo4j(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    source: str,
) -> None:
    from neo4j import GraphDatabase

    uri = os.getenv("NEO4J_URI")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    if not uri or not username or not password:
        raise ValueError("Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in .env.")

    entity_query = """
    UNWIND $entities AS row
    MERGE (entity:Entity {id: row.id})
    SET entity.name = row.name,
        entity.type = row.type,
        entity.source = $source,
        entity.source_pages = reduce(
            acc = coalesce(entity.source_pages, []),
            page IN row.source_pages |
            CASE WHEN page IN acc THEN acc ELSE acc + page END
        )
    """
    relationship_query = """
    UNWIND $relationships AS row
    MATCH (source:Entity {id: row.source_id})
    MATCH (target:Entity {id: row.target_id})
    MERGE (source)-[relationship:RELATED_TO {type: row.type}]->(target)
    SET relationship.source = $source,
        relationship.source_pages = reduce(
            acc = coalesce(relationship.source_pages, []),
            page IN row.source_pages |
            CASE WHEN page IN acc THEN acc ELSE acc + page END
        )
    """

    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        with driver.session(database=database) as session:
            def write_transaction(tx: Any) -> None:
                tx.run(entity_query, entities=entities, source=source).consume()
                tx.run(
                    relationship_query,
                    relationships=relationships,
                    source=source,
                ).consume()

            session.execute_write(write_transaction)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract a medicine knowledge graph from the WHO Model List PDF."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_PDF,
        help="PDF path (defaults to the WHO 24th list in the data folder).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract with Bedrock but do not write to Neo4j.",
    )
    args = parser.parse_args()
    pdf_path = args.pdf.resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    load_dotenv(ROOT_DIR / ".env")
    model_id = os.getenv("MODEL_ID")
    region = os.getenv("AWS_DEFAULT_REGION")
    if not model_id:
        raise ValueError("Set MODEL_ID in .env to your Bedrock model ID.")
    if not region:
        raise ValueError("Set AWS_DEFAULT_REGION in .env to your Bedrock region.")

    pages = extract_pdf_pages(pdf_path)
    chunks = build_page_chunks(pages)
    logger.info("Read %d text pages; processing one page per request.", len(pages))
    bedrock = boto3.client("bedrock-runtime", region_name=region)
    entities, relationships = collect_graph(bedrock, model_id, chunks)
    if not entities:
        raise RuntimeError("Bedrock did not extract any supported entities.")

    logger.info(
        "Extracted %d unique entities and %d unique relationships.",
        len(entities),
        len(relationships),
    )
    if args.dry_run:
        logger.info("Dry run complete; Neo4j was not modified.")
        return

    write_graph_to_neo4j(entities, relationships, pdf_path.name)
    logger.info(
        "Successfully merged the graph into Neo4j database %s.",
        os.getenv("NEO4J_DATABASE", "neo4j"),
    )


if __name__ == "__main__":
    main()
