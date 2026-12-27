# Schema-Guided Agent Memory demo

This is the companion demo for
[Schema-Guided Agent Memory: Typed State for Long-Running Agents](https://slavadubrov.github.io/blog/2026/06/20/schema-guided-agent-memory/).

![Decide which facts an agent may remember. Episodes, validation, memory.](assets/pipeline-overview.svg)

With [uv](https://docs.astral.sh/uv/) and Make, run these commands from the repository root. Python 3.14 is the default.

```sh
make setup
uv run --locked demo.py --eval
```

It shows the SGAM pattern without requiring an LLM, API key, Docker, GPU, or
external database. The default path is deterministic so readers can always run
the demo. There is also an optional LiteLLM extraction path for DeepSeek, OpenAI,
Anthropic, Ollama, OpenAI-compatible endpoints, and other LiteLLM providers.

## The running example: Mira

The diagrams and sample data follow one user, **Mira**, so the abstract pattern
stays concrete.

> Imagine a long-running assistant serving a user named Mira. In one episode,
> Mira says her passport deadline is July 15. Later, she corrects it to June 30.
> A vector hit can find the old note. It cannot know, by itself, which deadline
> is current. That is the difference between recall and memory.

That correction is the thread running through this README:
`mira.passport_deadline` starts at `2026-07-15` (episode `e1`), then a later
episode (`e2`) supersedes it with `2026-06-30`. The supersession timeline and
the read-path examples below are all built from those two episodes. The same
sample stream adds a second tenant (Globex, user Jon) to show tenant isolation,
and a malformed write to show the schema gate rejecting bad input.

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

## How it fits together

The whole demo is one small pipeline: free-form episodes go in on the left, and
typed, queryable state comes out on the right. The diagram below is the map for
everything that follows — each later section zooms into one stage.

The pipeline has four moving parts, and each one exists to fix a specific
failure mode of "just dump notes into a vector store":

1. **Episodes (provenance).** Raw text is never thrown away. Every fact later
   points back to the episode it came from, so the store stays auditable instead
   of becoming a pile of ungrounded assertions.
2. **Extractor (pluggable write boundary).** Episodes are turned into *candidate*
   `MemoryFact`s. The backend is swappable — a deterministic regex extractor for
   reproducible offline runs, or an LLM via LiteLLM for real text. Both emit the
   exact same typed shape, which is the point: the rest of the system does not
   care how a fact was proposed.
3. **Schema gate (SGR-on-write).** No candidate enters durable storage until
   `MemoryFact.validate()` accepts it. Garbage is diverted to an audit table
   rather than silently stored.
4. **Ledger + read APIs.** Accepted facts live in an append-only SQLite ledger
   with validity intervals and provenance, and are read back through narrow,
   typed queries instead of fuzzy similarity search.

The two sections below open up the **write path** (how a fact earns its place)
and the **read paths** (how state is queried back), because those are where the
SGAM pattern earns its keep.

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

## The write path: how a fact earns its place

Extraction is cheap and noisy; storage is durable and trusted. The write path is
the boundary between the two. Every candidate fact runs the same gauntlet,
regardless of whether a regex or an LLM proposed it.

![Write path flowchart: each candidate fact is validated; valid facts close the previous active fact and insert a new active row, invalid facts are recorded in rejected_writes](assets/write-path.svg)

Walking the diagram:

- **`MemoryFact.validate()` is the gate.** It enforces the schema's invariants —
  required fields are present, `memory_type` is one of the allowed types,
  `schema_version` is supported, `confidence` is in `[0, 1]`, and `valid_from`
  is a real RFC3339 timestamp. This is the *SGR-on-write* idea: a model (or a
  regex) may *propose* anything, but only typed, well-formed state is allowed to
  persist. In the demo, episode `e4` carries `confidence = 1.4`; the gate rejects
  it and records the reason. Nothing malformed reaches the ledger.
- **Rejections are kept, not dropped.** Failed candidates land in
  `rejected_writes` with the original payload and the validation error. That
  turns "the model hallucinated a bad write" into an auditable event you can
  inspect, instead of a silent data-quality problem.
- **Valid facts supersede, they do not overwrite.** Before inserting, the store
  calls `close_previous_fact()`, which finds the current active fact for the same
  `(tenant, memory_type, subject, attribute)` and stamps its `valid_to`. The new
  fact is then inserted with `valid_to = null`, marking it active. History is
  never deleted — it is closed.

That last point is what makes the store *temporal*. Because old facts are closed
rather than erased, the ledger records not just the current value but the entire
sequence of beliefs and exactly when each one held:

![Timeline of mira.passport_deadline: fact #1 (2026-07-15) is valid from 06-01 to 06-03, then superseded by fact #2 (2026-06-30); a point-in-time query at 06-02 returns the old value while a current query returns the new one](assets/temporal-supersession.svg)

This is why the demo can answer two different questions about the same
attribute. `current_fact()` returns the newest active value (`2026-06-30`), while
`point_in_time_fact(at="2026-06-02")` reconstructs what the agent believed
*before* the update (`2026-07-15`). A summary-based memory collapses these into
one fuzzy blob; a typed ledger keeps them distinct and provable.

## The read paths: structured queries over typed state

Because facts are typed and time-stamped, reads are precise lookups, not
similarity guesses. The store exposes three narrow read APIs, and every one of
them is scoped by `tenant_id`.

![Read paths: an agent queries the memory_facts ledger via current_fact, current_facts, and point_in_time_fact, all scoped by tenant_id](assets/read-paths.svg)

- **`current_fact(subject, attribute)`** — the single active row for one
  attribute (`valid_to is null`). Use it when you want "the answer right now".
- **`current_facts(filters)`** — every active row matching a filter on tenant,
  memory type, subject, or attribute. This is how the demo asks "give me only the
  `project_decision`s for Acme" without scanning prose.
- **`point_in_time_fact(at)`** — the row whose validity interval contains a given
  timestamp (`valid_from ≤ at < valid_to`). This is the time-travel query from
  the diagram above.

The tenant scope is an invariant of the query itself, not a convention callers
are trusted to follow: a lookup for a Globex subject inside the Acme tenant
simply resolves to nothing. Multi-tenant isolation falls out of the schema for
free.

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

Two things keep the LLM path aligned with the deterministic one. First, the
extraction prompt in `src/sgam_demo/llm.py` is itself *schema-guided*: it pins
the subject/attribute naming rules and a controlled attribute vocabulary, so the
model emits the same canonical facts (`mira.passport_deadline`, not
`passport_renewal.deadline`) that the read paths and checks expect. Second, the
LLM path still writes through `MemoryFact.validate()`. The model proposes facts;
the prompt steers their shape, and the schema gate decides whether they are safe
to persist.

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
- `assets/*.svg`: the pipeline, write-path, supersession, and read-path diagrams
  used in this README.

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
