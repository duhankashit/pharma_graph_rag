import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str
    aws_region: str
    bedrock_model_id: str

    @classmethod
    def from_env(cls) -> "Settings":
        required = {
            "NEO4J_URI": os.getenv("NEO4J_URI"),
            "NEO4J_USERNAME": os.getenv("NEO4J_USERNAME"),
            "NEO4J_PASSWORD": os.getenv("NEO4J_PASSWORD"),
            "AWS_DEFAULT_REGION": os.getenv("AWS_DEFAULT_REGION"),
            "MODEL_ID": os.getenv("MODEL_ID"),
        }
        missing = [
            name
            for name, value in required.items()
            if not value
            or value.startswith("replace-with-")
            or "your-instance-id" in value
        ]
        if missing:
            raise ValueError(
                "Set valid values for these .env settings: " + ", ".join(missing)
            )

        return cls(
            neo4j_uri=required["NEO4J_URI"] or "",
            neo4j_username=required["NEO4J_USERNAME"] or "",
            neo4j_password=required["NEO4J_PASSWORD"] or "",
            neo4j_database=os.getenv("NEO4J_DATABASE") or "neo4j",
            aws_region=required["AWS_DEFAULT_REGION"] or "",
            bedrock_model_id=required["MODEL_ID"] or "",
        )
