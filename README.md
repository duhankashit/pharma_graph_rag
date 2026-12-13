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
