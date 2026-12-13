import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, Field

from backend.config import Settings
from backend.graph import GraphRetriever
from backend.rag import answer_from_graph


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1_000)
    top_k: int = Field(default=5, ge=1, le=25)


class SourceReference(BaseModel):
    source: str
    pages: list[int]
    matched_entities: list[str]


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceReference]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(PROJECT_ROOT / ".env")
    settings = Settings.from_env()
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )
    bedrock = boto3.client("bedrock-runtime", region_name=settings.aws_region)
    try:
        driver.verify_connectivity()
        app.state.graph_retriever = GraphRetriever(driver, settings.neo4j_database)
        app.state.bedrock = bedrock
        app.state.model_id = settings.bedrock_model_id
        yield
    finally:
        driver.close()
        bedrock.close()


app = FastAPI(
    title="Pharmaceutical Knowledge Graph API",
    description="GraphRAG question answering over the Neo4j medicines knowledge graph.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_graph(body: QueryRequest, request: Request) -> QueryResponse:
    retriever: GraphRetriever = request.app.state.graph_retriever
    bedrock: Any = request.app.state.bedrock
    model_id: str = request.app.state.model_id
    try:
        retrieved = retriever.retrieve(body.question, body.top_k)
        answer, sources = answer_from_graph(
            bedrock, model_id, body.question, retrieved
        )
    except Neo4jError as error:
        logger.exception("Neo4j retrieval failed.")
        raise HTTPException(
            status_code=503, detail="Neo4j retrieval is temporarily unavailable."
        ) from error
    except (BotoCoreError, ClientError) as error:
        logger.exception("Bedrock answer generation failed.")
        raise HTTPException(
            status_code=502, detail="Bedrock answer generation failed."
        ) from error
    except RuntimeError as error:
        logger.exception("Bedrock returned an invalid answer.")
        raise HTTPException(
            status_code=502, detail="Bedrock returned an invalid answer."
        ) from error

    return QueryResponse(answer=answer, sources=sources)
