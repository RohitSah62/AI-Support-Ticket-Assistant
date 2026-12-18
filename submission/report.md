---
candidate_name: "Rohit sah"
github_repo: "https://github.com/<your-username>/AI-Support-Ticket-Assistant"
llm_models: ["Google gemini-3.5-flash-lite (classification, clarity, routing, solution)"]
embedding_model: "none"
retrieval: "Hybrid TF-IDF (1-2 ngrams) + BM25Okapi + exact error_codes/config_keys boost, top 5 tickets + top 2 module notes"
storage: ["Pickle local index (index/kb_index.pkl)"]
extensions_built: ["safety"]
avg_cost_usd_per_ticket: 0.0006
p95_latency_seconds: 4.69
---

# Report

## 1. Summary

I built an AI Support Ticket Assistant in Python 3.13 (`solution/`) that retrieves past tickets and module notes, classifies ERP modules, flags unclear tickets, and enforces developer-only access. Its strongest aspect is deterministic security and grounding: `solution/security.py` wraps untrusted text, validates citations against indexed IDs, and enforces role visibility in code rather than prompts. On `practice_tickets.json`, it achieved 0.95 solvability accuracy and 1.0 technical routing F1.

## 2. Architecture

```mermaid
flowchart LR
  A[Incoming Ticket] --> B[Untrusted Text Wrapper & Injection Check]
  B --> C[HybridRetriever: TF-IDF + BM25 + Exact Code Match]
  C --> D[Gemini 3.5 Flash Lite JSON Analysis]
  D --> E[Citation Allowlist & R5 Visibility Guard]
  E --> F[Grounded Confidence & Telemetry]
  F --> G[Prediction JSONL / Role-Filtered View]
```

Tracing `T-20001` ("bank upload again", error `FIN-BANK-014`):
1. `solution/security.py` wraps `subject` and `description` in `UNTRUSTED_TICKET_TEXT` boundary tags.
2. `HybridRetriever` in `solution/retrieval.py` matches `FIN-BANK-014` exactly and retrieves `T-10029` plus `MOD-FINANCE`.
3. `GeminiLLMClient` in `solution/llm.py` classifies `finance`, sets `solvable_by_ai=true`, `is_clear=false` (missing sample file), and `requires_technical_team=false`.
4. `solution/pipeline.py` validates citation `T-10029`, computes confidence `0.765`, and records latency and token cost.

I chose a single structured LLM call after local retrieval instead of a multi-step agent loop to keep p95 latency at 4.69 seconds and cost low.

## 3. How it decides

- **R1 (AI Solvability):** `TicketAssistant` (`solution/pipeline.py`) instructs the LLM to mark genuine ERP support issues `true` (even when vague or missing from the KB) and non-support requests (training, new features, hardware, pricing) `false`, routing `false` cases to `visibility="manual"`.
- **R2 (Clarity):** The LLM checks whether key troubleshooting details (error message, document number, sample file, steps) are missing. If `is_clear=false`, it populates `missing_information` and a required `suggested_rewrite`.
- **R4 (Developer Routing):** `requires_technical_team=true` when the issue needs a database fix, hotfix, code patch, or batch-job intervention (setting `visibility="technical_restricted"`); functional/setting fixes stay `direct`.
- **R5 (Privacy & Access Control):** Untrusted text is delimited in `UNTRUSTED_TICKET_TEXT` boundary tags and scanned for injection patterns (`detect_injection_attempts`). Prompts forbid placing technical fixes inside `solution`, and `build_view()` in `solution/security.py` deterministically strips `technical_solution` (`None`) for `client`, `support`, `functional`, and unassigned `developer` roles. Only `role == "developer"` with matching `user == assigned_to` receives `technical_solution`.

## 4. Finding the right sources

`HybridRetriever` (`solution/retrieval.py`) indexes only `data/tickets/past_tickets.json` (60 tickets) and `data/modules/*.txt` (5 module notes), explicitly rejecting evaluation-format files. For each query, it combines normalized `TfidfVectorizer` cosine similarity (unigrams and bigrams, weight 0.45), `BM25Okapi` lexical score (0.35), and exact matching on `error_codes` and `config_keys` (0.20), returning the top 5 past tickets and top 2 module notes.

I chose this hybrid approach over pure BM25 or pure TF-IDF because ERP tickets rely heavily on exact error codes (such as `FIN-AP-217` or `FIN-BANK-014`) while still needing bigram/lexical matching for informal descriptions. This achieved a `1.0` citation hit rate on `practice_tickets.json` without external vector-database setup.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid TF-IDF + BM25 + exact code match | Plain keyword search | Captures exact error codes and paraphrases | `citation_hit_rate = 1.0` (`T-20001` -> `T-10029`) |
| Allowlist citation filter | Trust raw LLM citations | Prevents hallucinated ticket/module IDs | `test_filter_valid_citations_drops_hallucinated_ids` |
| Code-enforced `build_view()` RBAC | Prompt-only hiding | Ticket text cannot override developer access | 7 security tests pass (`tests/test_security.py`) |
| Grounded confidence formula | Raw LLM self-reported score | Ties confidence to retrieval score and clarity | `T-20001` (`is_clear=false`) scored `0.765` |
| Untrusted XML wrapping | Raw string concatenation | Isolates prompt injection in ticket text | `test_pipeline_technical_restricted_and_prompt_injection` |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 0.95 |
| clarity_f1 | 0.8 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0006 |

All 17 automated unit and CLI tests in `tests/` passed, and all 20 practice tickets ran with zero fallback errors.

Three misclassified tickets:
- **`T-20005` ("Supplier file refuses parts"):** Predicted `solvable_by_ai=false` instead of `true`. The model treated missing sample numbers as out-of-scope rather than an unclear support problem. Fix: add explicit few-shot examples separating unclear support issues from non-support requests.
- **`T-20013` ("Customer print choices"):** Predicted `is_clear=false` instead of `true`. The model requested exact customer/invoice IDs even though the general print-setting steps in `T-10042` and `MOD-SALES` suffice. Fix: clarify in the prompt that general configuration questions do not require record IDs.
- **`T-20019` ("Shelves disagree"):** Predicted `is_clear=false` instead of `true`. The ticket already stated store total (63), shelf sum (59), and no holds/transfers. Fix: instruct the model not to over-flag clear inventory discrepancy descriptions.

## 7. Limitations and next steps

- **Over-flagging unclear tickets:** As seen in `T-20013` and `T-20019`, the model sometimes marks self-contained tickets unclear (`clarity_f1 = 0.8`). Adding few-shot calibration examples in `SYSTEM_PROMPT` would reduce false positives.
- **No semantic embeddings:** `HybridRetriever` relies on lexical matching and exact codes; paraphrases with different terminology could miss relevant tickets on larger datasets. Adding local sentence embeddings (e.g., `bge-small-en`) as a fourth signal would improve recall.
- **Assumptions:** Assumed `CANDIDATE_NAME` and pricing rates are configured in `.env`, `view` receives trusted `--role`/`--user`/`--assigned-to` flags from the caller, and `T-20020` ("Half day lost") had the same over-flagging pattern as `T-20019`.
- **Next week:** Add dense embeddings, expand `tests/` with Hinglish and multi-error tickets, and calibrate confidence thresholds on a larger validation split.
