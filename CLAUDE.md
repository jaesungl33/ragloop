# ragloop

Pluggable, self-correcting agentic RAG. The loop is:

```
plan -> retrieve -> fuse -> score -> generate --(low conf)--> critique --(grounded?)--> done
                                        \-(high conf)--> done         \-(retry)--> retrieve
```

The engine is a LangGraph state machine. Backends (LLM, vector store) are
injected via `Deps`; the engine never imports a concrete provider.

## Hard invariants

1. **The engine never imports a concrete backend.** Nodes depend only on
   `Retriever` and `LLMProvider`. New backends register in
   `config._build_retriever` / `_build_llm`.
2. **Interfaces stay stable.** Do not change `Retriever` or `LLMProvider`
   method signatures to add a backend.
3. **Tests stay offline.** In-memory fakes only. No API key, no network.
4. **No secrets in code or config.** Keys come from the environment
   (`ANTHROPIC_API_KEY`).
5. **Self-correction is bounded.** Respect `max_attempts`. The loop must
   always terminate.

Default model: `claude-sonnet-4-6`. Omit `temperature`. Python ≥ 3.10.

## Review policy — agentic RAG (generic reviewers miss these)

When reviewing a diff against this file, **flag** the following. These are
the failure modes that look like "just another LLM call" but break the
product.

1. **Unbounded critique / retry loops.** Any new back-edge from critique (or
   a new retry node) must honor `max_attempts` (or an equivalent
   max-iteration guard) on the routing condition. A graph that can re-enter
   retrieve/generate forever is a bug, even in a demo.

2. **New graph nodes without cost / latency instrumentation.** Every node
   added to `build_graph` must run inside `tracer.span(name)` so the per-node
   trace records **tokens + latency + retrieval count**. A node that calls
   the LLM or the retriever and does not show up in `trace["nodes"]` is
   incomplete. Do not add a "silent" stage.

3. **Retrieval calls with no timeout.** `semantic_search`, `keyword_search`,
   `get_chunk`, and any HTTP client used by a retriever or LLM provider must
   have an explicit timeout. A hung retrieval holds the whole loop.

4. **Self-only critique.** The critic must not be "ask the same model if
   the answer looks right." That is the Kamoi et al. (TACL 2024) / Huang et
   al. failure mode: self-reflection often does not help and can hurt.
   Critique must run an **external grounding check** against retrieved
   evidence (citation validity + overlap, optionally conflict detection).
   See `ragloop/engine/grounding.py`. An LLM-as-judge *instead of* that
   check is a regression; an LLM-as-judge *in addition* still needs the
   external check.

5. **Engine importing a concrete backend.** `ragloop/engine/` must not
   import Anthropic, Ollama, Chroma, or any other vendor SDK. Flag it.

6. **Online tests.** New tests must pass with no API key and no network.
   HuggingFace dataset loaders belong behind fixtures / `--offline`.

## What "review" is not

Do not run the eval harness, compare `baseline.json`, or judge Hit@K / cost
regressions here. That is a separate job (`.github/workflows/eval.yml` +
`eval_harness.py`). Review is architecture and the invariants above.

## Comment tone

PR comments from this policy are a staff-engineer review, not a chatbot:

- Factual and terse. Cite `path:line` and the invariant.
- No jokes, slang, emojis, filler praise, or "nice work" padding.
- No style nits, drive-by refactors, or suggestions unrelated to the six flags above.
- If nothing is flagged: one line, `Architecture review: no CLAUDE.md invariant breaks.`
