import re
from typing import Any


STOP_WORDS = {
    "a",
    "about",
    "an",
    "and",
    "are",
    "as",
    "available",
    "can",
    "class",
    "classes",
    "connected",
    "dosage",
    "do",
    "does",
    "essential",
    "evidence",
    "for",
    "from",
    "give",
    "graph",
    "how",
    "i",
    "in",
    "information",
    "is",
    "linked",
    "list",
    "lists",
    "listed",
    "medicine",
    "medicines",
    "me",
    "model",
    "of",
    "on",
    "or",
    "recommended",
    "represented",
    "route",
    "routes",
    "therapeutic",
    "tell",
    "the",
    "to",
    "use",
    "used",
    "what",
    "who",
    "which",
    "with",
    "administration",
    "indication",
    "indications",
    "form",
    "forms",
}

SYNONYMS = {
    "acetaminophen": "paracetamol",
    "aspirin": "acetylsalicylic acid",
}

RETRIEVE_QUERY = """
UNWIND $terms AS term
MATCH (entity:Entity)
WHERE toLower(entity.name) CONTAINS term
WITH entity,
     sum(CASE WHEN toLower(entity.name) = term THEN 3 ELSE 1 END) AS score
ORDER BY score DESC, entity.name
LIMIT $top_k
OPTIONAL MATCH (entity)-[relationship:RELATED_TO]-(neighbor:Entity)
WITH entity, score, relationship, neighbor
ORDER BY CASE relationship.type
    WHEN 'TREATS' THEN 0
    WHEN 'HAS_FORM' THEN 1
    WHEN 'ADMINISTERED_BY' THEN 2
    WHEN 'RECOMMENDED_FOR' THEN 3
    WHEN 'MEMBER_OF' THEN 4
    WHEN 'HAS_STRENGTH' THEN 5
    ELSE 6
END, neighbor.name
WITH entity, score, collect(DISTINCT CASE
    WHEN relationship IS NULL THEN null
    ELSE {
        source_name: startNode(relationship).name,
        relationship: relationship.type,
        target_name: endNode(relationship).name,
        source: relationship.source,
        pages: relationship.source_pages
    }
END)[0..20] AS relationships
WITH entity, score, relationships
ORDER BY score DESC, entity.name
RETURN entity.name AS name,
       entity.type AS type,
       entity.source AS source,
       entity.source_pages AS pages,
       relationships
"""

THERAPEUTIC_CLASS_QUERY = """
MATCH (class:Entity {type: 'TherapeuticClass'})
      -[relationship:RELATED_TO {type: 'MEMBER_OF'}]-
      (medicine:Entity {type: 'Medicine'})
WITH class, collect(DISTINCT {
    source_name: startNode(relationship).name,
    relationship: relationship.type,
    target_name: endNode(relationship).name,
    source: relationship.source,
    pages: relationship.source_pages
})[0..10] AS relationships
RETURN class.name AS name,
       class.type AS type,
       class.source AS source,
       class.source_pages AS pages,
       relationships
ORDER BY class.name
LIMIT $top_k
"""


def query_terms(question: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", question.casefold())
    expanded_terms = (
        SYNONYMS.get(token, token)
        for token in tokens
        if len(token) > 1 and token not in STOP_WORDS
    )
    unique_terms = dict.fromkeys(expanded_terms)
    return list(unique_terms)[:12]


class GraphRetriever:
    def __init__(self, driver: Any, database: str) -> None:
        self._driver = driver
        self._database = database

    def retrieve(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        terms = query_terms(question)
        if not terms and re.search(r"\btherapeutic classes?\b", question, re.IGNORECASE):
            with self._driver.session(database=self._database) as session:
                result = session.run(THERAPEUTIC_CLASS_QUERY, top_k=top_k)
                return [record.data() for record in result]
        if not terms:
            return []

        with self._driver.session(database=self._database) as session:
            result = session.run(RETRIEVE_QUERY, terms=terms, top_k=top_k)
            return [record.data() for record in result]
