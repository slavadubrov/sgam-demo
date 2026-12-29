# sgam-demo

An agent that remembers facts about a user must know which value is current. This demo stores facts as rows in SQLite. Each row has a tenant, a source message, a start and an end. A new value closes the old row, so the history stays. A malformed fact is not stored.

The design follows the article [AI Agent Memory: Schema-Guided State and Provenance](https://slavadubrov.com/blog/2026/06/20/schema-guided-agent-memory/). The demo needs only the Python standard library, no API key and no network.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/five-messages.dark.svg">
  <img alt="Five messages and the rows they create. The second message moves a passport deadline: it adds a row from June 3, and the older row gets the end June 3. The fourth message has the confidence 1.4 and goes to the table of rejected writes with the reason." src="docs/diagrams/five-messages.svg" width="840">
</picture>

## Run it

You need [uv](https://docs.astral.sh/uv/) and Make.

```sh
make setup
make demo
```

The command reads [the five messages](sample_episodes.json) and prints the rows and five reads:

```text
Facts
  tenant  fact                        value       from        to          source
  acme    invoice_parser.local_store  SQLite      2026-06-04  open        e3
  acme    mira.answer_style           concise     2026-06-01  open        e1
  acme    mira.passport_deadline      2026-07-15  2026-06-01  2026-06-03  e1
  acme    mira.passport_deadline      2026-06-30  2026-06-03  open        e2
  globex  jon.passport_deadline       2026-09-20  2026-06-05  open        e5

Rejected writes
  e4  confidence must be between 0 and 1, got 1.4
      {"subject": "mira", "attribute": "reminder_channel", "value": "email", "confidence": 1.4}

Reads
  text search "Mira passport deadline"  words found: e1 has 3 of 3, e2 has 3 of 3
  Mira's deadline now                   2026-06-30, from e2
  Mira's deadline on June 2             2026-07-15, from e1
  project decisions of acme             invoice_parser.local_store = SQLite
  Jon's deadline, asked by acme         no fact for acme: jon.passport_deadline
```

`make eval` checks seven properties of the memory with the same messages, for example that they give the same rows in reverse order.

## How a fact is stored

1. The message is saved with its tenant and time.
2. An extractor proposes facts. In the demo it is [four fixed patterns](src/sgam_demo/extraction.py). A model can do the same.
3. Code checks each proposal ([models.py](src/sgam_demo/models.py)). The attribute must be in a fixed list, the confidence must be from 0 to 1, and a time must have a zone. A rejected proposal goes to `rejected_writes` with the reason.
4. Code adds the tenant and the source message. The extractor cannot set them.
5. The row goes between its neighbours in time ([store.py](src/sgam_demo/store.py)). It ends the row before it. If a message arrives late, its row ends where the next one starts, and the current value stays.

A unique index allows only one current value for each tenant, subject and attribute. The same value again changes nothing. Two different values with the same start are a conflict, and the second one is rejected.

## How a fact is read

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/reads.dark.svg">
  <img alt="The stored rows on a time axis. The deadline now is 2026-06-30, on June 2 it was 2026-07-15. Tenant acme gets no fact about Jon, because that row belongs to globex. A text search finds both messages about the deadline and cannot say which one is current." src="docs/diagrams/reads.svg" width="840">
</picture>

| Question | Method |
|---|---|
| What is true now? | `current_fact(tenant_id=…, subject=…, attribute=…)` |
| What was true at a time? | `point_in_time_fact(…, at="2026-06-02T12:00:00Z")` |
| Which facts of one subject or type are true now? | `current_facts(tenant_id=…, subject=…, memory_type=…)` |

Every read needs a tenant. Each row comes with the text of its source message.

## Let a model find the facts

```sh
cp .env.example .env     # set DEEPSEEK_API_KEY, or choose another model
make demo-llm            # five paid calls, one for each message
```

[LiteLLM](https://docs.litellm.ai/docs/providers) calls the model, so other providers and a local Ollama model work too; `.env.example` shows how. The model gets the list of attributes and returns JSON. Its proposals pass the same checks as before. If an answer is not valid JSON, it goes to `rejected_writes`, and the run continues.

## Use it for your agent

```python
from sgam_demo.llm import llm_extractor
from sgam_demo.models import Episode
from sgam_demo.store import MemoryStore

store = MemoryStore("memory.db")
message = Episode("m1", "acme", "2026-12-01T10:00:00Z", "Priya prefers short answers.")
store.ingest([message], llm_extractor())
store.current_fact(tenant_id="acme", subject="priya", attribute="answer_style")["value"]
```

- To remember something else, add a line to `ATTRIBUTES` in [models.py](src/sgam_demo/models.py). The prompt and the check both use this list.
- To try your own messages, write a file like `sample_episodes.json` and run `uv run --locked --extra llm --env-file .env demo.py --extractor llm --episodes FILE`.

The demo leaves out four things that a real agent needs: a rule for corrected mistakes, a value for "no longer true", deletion for privacy, and the time when each row was stored. The last one answers the question "what did the agent know on June 2?". The [article](https://slavadubrov.com/blog/2026/06/20/schema-guided-agent-memory/) explains them.

## Development

`make check` runs Ruff, Pyrefly, Skylos and the tests, without a network. `make help` lists the other targets. The project supports Python 3.12 and later; 3.14 is the default.

License: [MIT](LICENSE).
