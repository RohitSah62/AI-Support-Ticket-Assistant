---
candidate_name: "Rohit Sah"
github_repo: "https://github.com/RohitSah62/AI-Support-Ticket-Assistant"
llm_models: ["Google gemini-3.5-flash-lite"]
embedding_model: "none"
retrieval: "Hybrid Search (TF-IDF + BM25 + Exact Code Matching, top 5 tickets + 2 module notes)"
storage: ["Local Pickle Index (index/kb_index.pkl)"]
extensions_built: ["safety"]
avg_cost_usd_per_ticket: 0.0006
p95_latency_seconds: 4.69
---

# Report

## 1. Summary

I built an AI Support Ticket Assistant using Python 3.13 (`solution/`) to simplify handling ERP support tickets. It analyzes incoming tickets, identifies the ERP module, checks whether the issue can be solved using available knowledge, and determines if developer intervention is needed. Using Google Gemini 3.5 Flash Lite with hybrid search over past tickets and module notes, plus a code-enforced security layer, it achieved 0.95 solvability accuracy and 1.0 technical routing F1 on `practice_tickets.json`.

## 2. Architecture

```mermaid
flowchart LR
  A[Support Ticket] --> B[Security Layer: Untrusted Input Check]
  B --> C[Hybrid Retriever: Past Tickets & Module Notes]
  C --> D[Gemini 3.5 Flash Lite JSON Output]
  D --> E[Citation Validator & RBAC Check]
  E --> F[Confidence & Telemetry]
  F --> G[Role-Filtered View]
```

Example (`T-20001`, "bank upload again", error `FIN-BANK-014`):
1. `solution/security.py` wraps subject and description in untrusted text boundaries.
2. `HybridRetriever` (`solution/retrieval.py`) matches `FIN-BANK-014` and retrieves `T-10029` and `MOD-FINANCE`.
3. Gemini classifies `finance`, `solvable_by_ai=true`, and `is_clear=false` (missing sample file).
4. Citation validation verifies IDs, confidence scores `0.765`, and telemetry records cost/time.

I chose a single LLM call after local retrieval instead of a multi-agent workflow to keep the design simple, fast, and low-cost.

## 3. How it decides

- **R1 (AI Solvability):** Checks whether a ticket is a normal ERP support issue solvable with available knowledge. Requests for training, new features, hardware, or pricing are marked `solvable_by_ai=false` and routed to `visibility="manual"`.
- **R2 (Ticket Clarity):** Checks whether the ticket has enough details (error messages, document numbers, sample files, reproduction steps). When missing, it lists `missing_information` and provides `suggested_rewrite`.
- **R4 (Developer Routing):** Checks whether the issue requires database changes, code modifications, hotfixes, or batch job corrections. If technical work is needed, it sets `requires_technical_team=true` and `visibility="technical_restricted"`. Functional/configuration issues stay `direct`.
- **R5 (Privacy and Access Control):** Implemented in `solution/security.py` rather than relying on LLM prompts alone. Untrusted ticket text is wrapped and scanned for injection, and `build_view()` enforces role-based visibility in code: clients, support, functional staff, and unassigned developers never see `technical_solution`; only the assigned developer (`user == assigned_to`) sees it.

## 4. Finding the right sources

For retrieval, I implemented a Hybrid Retrieval System (`solution/retrieval.py`) over two knowledge sources: `data/tickets/past_tickets.json` (60 previous tickets) and `data/modules/*.txt` (5 ERP module notes), stored in `index/kb_index.pkl` without an external vector database or embedding model.

It combines normalized TF-IDF cosine similarity (weight 0.45), `BM25Okapi` keyword ranking (0.35), and exact matching on `error_codes` and `config_keys` (0.20), returning the top 5 tickets and top 2 module notes.

I chose this approach because ERP tickets often include exact error codes like `FIN-AP-217` and `FIN-BANK-014` alongside varied phrasing. Combining lexical similarity with exact code matching achieved a 1.0 citation hit rate.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| Hybrid Retrieval | Plain keyword search | Handles both exact error codes and varied descriptions | `citation_hit_rate = 1.0` (`T-20001` -> `T-10029`) |
| Citation Validation | Trust raw LLM output | Prevents citing non-existent ticket or module IDs | `test_filter_valid_citations_drops_hallucinated_ids` |
| Role-Based Access Control | Prompt-only hiding | Enforces `technical_solution` privacy in `build_view()` | 7 passing tests in `tests/test_security.py` |
| Untrusted Input Wrapping | Raw prompt text | Reduces prompt injection risk in ticket descriptions | `test_pipeline_technical_restricted_and_prompt_injection` |
| Grounded Confidence Score | Raw LLM confidence | Computes confidence from retrieval quality and clarity | `T-20001` scored `0.765` |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 0.95 |
| clarity_f1 | 0.8 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0006 |

All 17 unit and CLI tests passed, and all 20 practice tickets completed without fallback errors (p95 latency: 4.69 seconds).

Issues found during testing:
- **`T-20005` (Supplier file refuses parts):** Marked `solvable_by_ai=false` instead of `true`; missing sample numbers were treated as out-of-scope rather than unclear. Fix: add prompt examples separating unclear support issues from non-support requests.
- **`T-20013` (Customer print choices):** Marked unclear even though `T-10042` and `MOD-SALES` answer the general configuration question. Fix: clarify that general settings questions do not require record IDs.
- **`T-20019` (Shelves disagree):** Marked unclear despite already stating store total, shelf total, and holds/transfers status. Fix: refine clarity prompt rules.

## 7. Limitations and next steps

- **Clarity over-flagging:** The assistant sometimes requests extra details when the ticket already has enough information (`clarity_f1 = 0.8`). Adding prompt examples will improve this.
- **Semantic embeddings:** Retrieval currently uses TF-IDF, BM25, and exact matching without dense embeddings. Integrating a model like `bge-small-en` would improve semantic matching for differently worded tickets.
- **Expanded testing & tuning:** Add tests with Hinglish descriptions and multiple error codes, and tune confidence thresholds on a larger validation dataset.
- **Trusted auth integration:** Assumed `view` receives trusted `--role`/`--user`/`--assigned-to` flags; in production, these should come from an authenticated identity layer.
