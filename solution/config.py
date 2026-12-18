"""Configuration management loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    gemini_api_key: str
    llm_model: str
    openai_api_key: str
    openai_base_url: str
    llm_input_cost_per_1m: float
    llm_output_cost_per_1m: float
    candidate_name: str
    index_dir: Path
    modules_dir: Path
    schemas_dir: Path

    @classmethod
    def from_env(cls, root_dir: Path | None = None) -> "Settings":
        load_dotenv(override=False)
        root = root_dir or Path(__file__).resolve().parents[1]
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower(),
            gemini_api_key=(
                os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
            ).strip(),
            llm_model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.getenv(
                "OPENAI_BASE_URL", "https://api.openai.com/v1"
            ).strip(),
            llm_input_cost_per_1m=float(os.getenv("LLM_INPUT_COST_PER_1M", "0.15")),
            llm_output_cost_per_1m=float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0.60")),
            candidate_name=os.getenv("CANDIDATE_NAME", "Candidate").strip() or "Candidate",
            index_dir=root / os.getenv("INDEX_DIR", "index"),
            modules_dir=root / "data" / "modules",
            schemas_dir=root / "data" / "schema",
        )
