# pharma_graph_rag

## Ingest the WHO essential medicines list

The `src/ingest_who_essential_medicines.py` script processes
`data/WHO Model List of Essential Medicines, 24th list.pdf` one text page per
AWS Bedrock request, extracts medicine entities and relationships, then merges
them into Neo4j.
The PDF's text is sent to the configured Bedrock model for extraction.

Copy `.env.example` to `.env` and fill in your Neo4j and Bedrock settings:

```powershell
Copy-Item .env.example .env
```

Keep `.env` private; it is excluded from Git. AWS credentials can use the
standard boto3 credential chain, so the access key fields may remain empty.

Install the Python dependencies and run the ingestion script from the project
root:

```powershell
python -m pip install -r requirements.txt
python src\ingest_who_essential_medicines.py
```

By default, the script reads the PDF from `data/`. Use `--pdf` to select
another file. Add `--dry-run` to run extraction without writing to Neo4j. The
graph uses `:Entity` nodes with `id`, `name`, and `type` properties;
`RELATED_TO` edges store the semantic relationship in their `type` property.
Both nodes and edges retain the source filename and the page numbers of the
text chunks used for provenance. If Bedrock returns invalid or truncated JSON,
the script retries the affected chunk by splitting it into smaller requests;
it stops with an explicit error if the response remains invalid after bounded
retries.

## Run the GraphRAG API

The `backend/` package exposes a FastAPI service that finds matching medicine
entities and their relationships in Neo4j, then uses Bedrock to answer from
that retrieved graph context. Answers include source and page references when
available. Ingest the PDF first so the graph contains data to retrieve.

Install dependencies and start the API from the project root:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```

The API listens on `http://127.0.0.1:8000` by default. Open
`http://127.0.0.1:8000/docs` for interactive documentation. Check service
liveness with `GET /health`, and submit questions with `POST /query`:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/query -Method Post `
  -ContentType "application/json" `
  -Body '{"question":"What is aspirin used for?","top_k":5}'
```

The query request accepts `question` (3-1000 characters) and optional `top_k`
(1-25, default 5). AWS credentials use the standard boto3 credential chain or
the optional access-key variables in `.env`.

## Run the React chat frontend

Start the backend as above, then open a second terminal at the project root:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL shown in the terminal (usually `http://localhost:5173`).
The frontend proxies API requests to FastAPI on port 8000. Chat messages live
only in browser memory and are cleared when you refresh or start a new chat;
the frontend does not save conversation history.

## Frontend screenshots

### Welcome screen

![PharmaGraph chat welcome screen](screenshots/chat-welcome.png)

### Answer with source references

![PharmaGraph answer with source references](screenshots/chat-answer.png)
