# Schema-Guided Agent Memory demo

This is the companion demo for
[Schema-Guided Agent Memory: Typed State for Long-Running Agents](https://slavadubrov.github.io/review/posts/2026-06-15-schema-guided-agent-memory/).

It shows the SGAM pattern without requiring an LLM, API key, Docker, GPU, or
external database. The default path is deterministic so readers can always run
the demo. There is also an optional LiteLLM extraction path for DeepSeek, OpenAI,
Anthropic, Ollama, OpenAI-compatible endpoints, and other LiteLLM providers.

## What readers should learn

The article argues that vector notes and summaries are useful but insufficient
for durable agent state. This demo turns that argument into a small executable
example:

- raw episodes are kept as provenance;
- candidate memory facts are extracted into a typed schema;
- invalid structured writes are rejected before storage;
- newer facts supersede stale facts without deleting history;
- reads are scoped by tenant, memory type, subject, attribute, and time;
- point-in-time queries can answer what the system believed before an update.

## 10-minute path

From this directory:

```bash
uv run demo.py
uv run demo.py --eval
uv run pytest
uv run ruff check .
```

The default walkthrough prints the stale-note failure first, then shows the
typed SGAM read path:

```text
Naive text memory:
  returned episode: e1 -> Mira prefers concise answers. She is renewing her passport and the deadline is 2026-07-15.

SGAM current state:
  mira.passport_deadline = 2026-06-30 (valid_from=2026-06-03T10:00:00Z, source=e2)
  source text: Mira says the passport office moved the deadline to 2026-06-30.

SGAM point-in-time state:
  on 2026-06-02, mira.passport_deadline = 2026-07-15

Typed read path:
  project_decision: invoice_parser.local_store = SQLite

Malformed write handling:
  rejected e4: confidence must be between 0 and 1

Smoke checks passed: schema validation, supersession, temporal lookup, provenance, tenant scope, memory-type filtering.
```

The evaluation mode turns the same ideas into checks:

```text
SGAM evaluation checks:
  PASS schema validation: malformed confidence=1.4 candidate was rejected
  PASS stale invalidation: new passport deadline supersedes the earlier deadline
  PASS temporal lookup: point-in-time query still sees the original value
  PASS provenance grounding: current fact cites the episode that changed the value
  PASS tenant scope: Globex state is unavailable from the Acme tenant scope
  PASS memory-type filter: structured reads can ask only for project decisions

All 6 checks passed.
```

## Optional LLM extraction

The no-key path is the default because article demos should be reproducible in
CI, on planes, and in restricted work environments. Real SGAM systems usually do
use an LLM or background consolidator at the write boundary, so the demo also
supports that path:

```bash
cp .env.example .env
# edit .env and set SGAM_LLM_API_KEY or a provider-specific key
uv run --extra llm demo.py --extractor llm
uv run --extra llm demo.py --eval --extractor llm
```

DeepSeek is the default LiteLLM provider:

```text
SGAM_LLM_MODEL=deepseek/deepseek-v4-flash
SGAM_LLM_API_KEY=replace-with-your-key
```

For another native LiteLLM provider, change the model prefix and key:

```text
SGAM_LLM_MODEL=openai/gpt-4.1-mini
SGAM_LLM_API_KEY=replace-with-your-openai-key
```

For arbitrary OpenAI-compatible endpoints, use LiteLLM's `openai/` prefix and
set `SGAM_LLM_API_BASE`:

```text
SGAM_LLM_MODEL=openai/my-model
SGAM_LLM_API_BASE=http://localhost:4000/v1
SGAM_LLM_API_KEY=replace-with-that-provider-key
```

If you already keep keys under provider-specific names, point the demo at that
environment variable. LiteLLM can also read common provider env vars directly.

```text
DEEPSEEK_API_KEY=replace-with-your-key
SGAM_LLM_API_KEY_ENV=DEEPSEEK_API_KEY
```

The LLM path still writes through `MemoryFact.validate()`. The model proposes
facts; the schema gate decides whether they are safe to persist.

## Files

- `demo.py`: article-compatible entrypoint.
- `sample_episodes.json`: synthetic episode stream for two tenants.
- `src/sgam_demo/models.py`: typed episode and memory-fact schema.
- `src/sgam_demo/extraction.py`: deterministic extractor for offline runs.
- `src/sgam_demo/llm.py`: optional LiteLLM JSON extraction client.
- `src/sgam_demo/env.py`: small `.env` loader for local API-key config.
- `src/sgam_demo/store.py`: SQLite ledger, supersession, temporal reads, and
  rejected writes.
- `src/sgam_demo/evaluation.py`: article-aligned checks.
- `tests/test_sgam_demo.py`: focused regression tests for the SGAM behavior.

## Concept-to-code map

| Article concept | Demo implementation |
| --- | --- |
| SGR-on-write | `MemoryFact.validate()` rejects malformed candidates from either extractor. |
| SGAM-at-rest | `memory_facts` keeps scope, validity, supersession, and provenance. |
| Retrieval-on-read | `current_fact`, `point_in_time_fact`, and `current_facts` filter structured state. |
| Tenant isolation | Every write and read is scoped by `tenant_id`. |
| Provenance | Every fact points back to `source_episode_id` and source text. |
| Evaluation | `uv run demo.py --eval` checks write and read correctness. |

## Production notes

In production, the optional LLM extractor would usually run behind structured
output, constrained decoding, or a background consolidation job. `MemoryFact`
would often be a Pydantic model, and SQLite could be replaced by Postgres, a
document store, or a temporal graph. The important invariant stays the same: the
model may propose a memory, but only validated typed state enters the durable
memory store.

This demo intentionally starts with a relational ledger instead of a graph. That
keeps the first implementation straightforward while still exercising the
operations that matter for SGAM: validation, supersession, temporal lookup,
provenance, tenant scope, and memory-type filtering.
