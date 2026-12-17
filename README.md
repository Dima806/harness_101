# harness_101

> **The model isn't the agent, the harness is.**

A hands-on arena that builds an agent **harness** from scratch, the loop and the plumbing that
wrap a language model and turn it into something that actually completes tasks, and then proves,
measured against a suite of tasks with known answers, that reliability is overwhelmingly a
property of the **harness** and barely a property of the **model**.

Hold the model fixed and a naive harness solves a minority of tasks while a well-built one solves
most of them. A deliberately weaker model in a good harness beats a stronger model in a naive one.
Everything runs on a 2-CPU / 8 GB GitHub Codespace: no GPU, no API key, no registration, no
external data. The default model is a controllable stub, so the whole arena is instant and
reproducible.

## The result, in two figures

Hold the model fixed and add one harness layer at a time. The same model climbs from solving a
minority of the suite to solving most of it:

![Success climbs as harness layers are added](outputs/figures/fig_05_climb.png)

Then the experiment that settles it. Sweep the model's competence and compare the naive and full
harnesses: a **weak** model in the **full** harness (78%) beats a **strong** model in the **naive**
one (60%).

![A weak model in a good harness beats a strong model in a naive one](outputs/figures/fig_05_crossover.png)

The model you were waiting for helps a little; the harness you did not build helps more.

## Quickstart

```bash
make setup       # install uv if needed, sync deps, register the Jupyter kernel
make test        # run the behaviour tests (fast, on the stub)
make tasks       # run the arena across harness configs and print the climb
make notebooks   # execute all six notebooks on the stub (under 4 min each)
make run         # launch the Streamlit app
make ci          # sync + lint + guardrails + test (the full gate)
make help        # list every target
```

No `pip`, ever: this project uses [`uv`](https://docs.astral.sh/uv/).

## What it builds

An agent is a `while` loop around a model. The harness is everything that makes that loop reliable,
built here from scratch, one layer at a time:

| Layer | File | What it does |
|---|---|---|
| The loop | `src/harness/loop.py` | think -> act -> observe -> stop (ReAct style); always halts |
| The protocol | `src/harness/protocol.py` | parse the tool call, validate against a schema, **repair** malformations |
| Verification | `src/harness/verify.py` | ground the answer in a tool result; **withhold** if it cannot be verified |
| Retries | `src/harness/retry.py` | feed the error back and try again, bounded |
| Context | `src/harness/context.py` | keep bulky tool output out; bound the transcript |
| Budget | `src/harness/budget.py` | step budget, loop detection, stopping criteria |

Around the loop sit four **tools** (`calculator`, `corpus_search`, `kvstore`, `units`), each with a
validated pydantic argument schema and sandboxing; a controllable **stub model** (`src/models/stub.py`)
with a tunable competence and seeded failure modes; a planted-truth **task suite** with mechanical
graders (`src/tasks/`); and the **arena** that measures success across harness configs and models
(`src/evaluation/`).

Two rules protect the result. **No-answer-leak:** every task answer is computed from tool calls, never
retrievable from the corpus or the store, so the agent cannot read the solution out of its own tools.
**Withhold:** a result that cannot be verified against the planted answer fails, it is not returned.

## The notebooks

Each notebook saves its figures to `outputs/figures/` (PNG) and its inputs to `outputs/data/` (JSON).

1. **[01 The Loop](notebooks/01_the_loop.ipynb)** - the smallest agent; it solves, and it must be made to halt.
2. **[02 Tools and Structured Output](notebooks/02_tools_and_structured_output.ipynb)** - how much "model failure" is really unparsed output.
3. **[03 Verification and Retries](notebooks/03_verification_and_retries.ipynb)** - verify and withhold; retries turn confident wrong answers into solved ones.
4. **[04 Context Management](notebooks/04_context_management.ipynb)** - context as a managed resource, not a log.
5. **[05 The Harness Beats the Model](notebooks/05_the_harness_beats_the_model.ipynb)** - the showpiece: the climb and the crossover.
6. **[06 What to Actually Do](notebooks/06_what_to_actually_do.ipynb)** - the honest framework.

## The app

`make run` opens a Streamlit app: watch the loop step through a task, flip the harness switches and
watch the suite success rate move, slide the model's competence to find the crossover, and inspect
each tool's schema and a repaired malformed call.

## Constraints

CPU only (2 cores, 8 GB), Python 3.11+, managed with `uv`. Runtime deps are `numpy`, `pandas`,
`pydantic`, `pydantic-settings`, `pyyaml`, `matplotlib`, `plotly`, `streamlit`. The optional realism
cell in notebook 05 runs a small open-weights GGUF on CPU via `llama-cpp-python` (keyless download,
opt-in with `HARNESS_101_RUN_LOCAL=1`); the core lessons never depend on it.

## Related projects

Part of the [Dima806](https://github.com/Dima806) "101" series. This one owns the orchestration layer;
its neighbours own the pieces it wraps:

- **[rag_101](https://github.com/Dima806/rag_101)** - retrieval-augmented generation end to end on CPU; retrieval is a tool the harness calls.
- **[decoding_101](https://github.com/Dima806/decoding_101)** - turning a model's probabilities into text; how the structured output the harness parses is produced.
- **[reinforcement_learning_101](https://github.com/Dima806/reinforcement_learning_101)** - value iteration, Q-learning and SARSA from scratch; the loop as sequential decisions, verification as verbal reinforcement.
- **[quantization_101](https://github.com/Dima806/quantization_101)** - shrinking a model so it runs on a laptop; the tiny CPU model the optional cell loads.
- **[transformers_101](https://github.com/Dima806/transformers_101)** - the architecture behind every LLM, from scratch in numpy.
- **[tokenization_101](https://github.com/Dima806/tokenization_101)** - the invisible first step every language model depends on.

## License

[Apache-2.0](LICENSE).
