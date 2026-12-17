# Project: harness_101

> Agent Harness 101: the model isn't the agent, the harness is.

A hands-on arena that builds an agent harness from scratch (the loop and the plumbing that
wrap a language model) and proves, measured against a suite of tasks with KNOWN answers, that
reliability is overwhelmingly a property of the HARNESS and barely a property of the MODEL.

Audience: data scientists building or evaluating agents. A "101" portfolio project in the
Dima806 family (rag_101, decoding_101, rl_101, quantization_101). Everything runs inside a
2-CPU / 8 GB GitHub Codespace: no GPU, no API key, no registration, no external data.

Deliverables: 6 notebooks (01-06), a `src/` library, a Streamlit app, a planted-truth task
suite, mechanical graders, and an arena that measures success across harness configs and models.

---

## 1. The thesis (never lose this)

- Hold the MODEL fixed, vary the HARNESS, measure task success on a KNOWN-ANSWER suite.
- A naive harness (a model in a loop with a couple of tools and no rails) solves a MINORITY.
- Add layers, each a few lines, and the success rate climbs:
  `+parse/repair tool calls` -> `+verify & withhold` -> `+retry with the error fed back`
  -> `+context management & budgets` => the SAME model now solves MOST of the suite.
- The crossover that settles it: a WEAK model in the FULL harness BEATS a STRONG model in the
  NAIVE harness. The model you were waiting for helps a little; the harness you did not build
  helps more.
- The agent is a `while` loop around a model. Every choice in that loop is a reliability lever,
  and the loop is the part no benchmark shows you.
- Most "model failure" is HARNESS failure: an unparsed tool call, unvalidated args, a result
  nobody checked, a transcript that overflowed, a loop that never stopped.

Three misreadings this corrects: reliability is a model property (it is mostly the loop); more
context is always better (models use long context poorly, context is managed not accumulated);
confident output can be trusted (verify mechanically and withhold when you cannot).

## 2. Build-up (the notebook arc is also the article arc)

the loop -> tools + structured output -> verification + retries -> context management ->
THE HARNESS BEATS THE MODEL (the showpiece) -> what to actually do.

Keep the build-up intact: each layer is introduced alone, measured on the suite, and shown to
move the success rate before the next layer is added. The story is the measured lift.

---

## 3. Hard constraints (non-negotiable)

- CPU only, 2 cores, 8 GB RAM. No GPU anywhere. No CUDA deps.
- No API key, no registration, no external data, no network at run time for the core path.
- Default MODEL is the controllable STUB (deterministic, tunable competence, seeded failures,
  zero deps, no download). The arena is instant and fully reproducible on the stub.
- The optional local model is a small open-weights GGUF pulled keyless from a public host via
  `llama-cpp-python`; it lives behind the `local-model` extra and only in clearly marked,
  opt-in notebook cells. The core lessons NEVER depend on it.
- Python 3.11+. Package manager is `uv`. Never `pip`, never `conda`, never `poetry` in docs,
  Makefile, CI, or notebooks. Always `uv add` / `uv sync` / `uv run`.
- Every arena lift and the model-versus-harness crossover is asserted against planted truth.
  Seeds are fixed (stub, tasks, failure injection) so results reproduce exactly.
- Each notebook runs in under 4 minutes on the stub on 2 CPUs. Optional local-model cells may
  run longer and must be labelled as such.

## 4. Stack

Runtime: `numpy`, `pandas`, `pydantic` (tool arg schemas + validation), `pydantic-settings` +
`pyyaml` (config from `config/settings.yaml`), `matplotlib`, `plotly`, `streamlit`.
Optional extras: `local-model` = `llama-cpp-python` + `huggingface-hub`; `search` = `rank-bm25`.
Dev: `pytest` (+`pytest-cov`), `ruff`, `ty`, `vulture`, `jupyter`, `ipykernel`, `nbconvert`,
`nbclient`. All dependency versions live in `pyproject.toml`; do not pin elsewhere.

---

## 5. Repository map

```
.claude/CLAUDE.md            this file (tracked); .claude/skills/ is local-only (gitignored)
config/settings.yaml         model backend, stub competence, max steps, budgets, seeds
notebooks/01..06.ipynb        the loop / tools / verify+retry / context / showpiece / what-to-do
src/
  config.py                   typed settings (pydantic-settings) loaded from config/settings.yaml
  harness/
    loop.py                   the agent loop: think -> act -> observe -> stop (ReAct style)
    protocol.py               tool-call protocol: JSON parse + pydantic validation + REPAIR
    verify.py                 result verification / guardrails; WITHHOLD if unverified
    retry.py                  error-feedback retries and tool-failure recovery
    context.py                transcript mgmt: truncate, summarize, keep tool output OUT
    budget.py                 step + token budgets, loop detection, stopping criteria
  tools/
    base.py                   Tool interface + pydantic argument schema
    calculator.py             safe arithmetic (NO eval of arbitrary code)
    corpus_search.py          BM25 / substring search over a tiny bundled local corpus
    kvstore.py                sandboxed file / key-value read-write (temp dir ONLY)
    units.py                  unit and date conversions
  models/
    base.py                   Model interface (messages -> completion)
    stub.py                   deterministic, tunable-competence, tunable-failure stub (default)
    local_llm.py              optional: llama-cpp-python + small GGUF (behind local-model extra)
  tasks/
    suite.py                  the planted-ground-truth task suite
    check.py                  mechanical graders (answers are checkable, never judged)
  evaluation/
    arena.py                  success rate / steps / budget across harness configs and models
    comparison.py             the harness-vs-model crossover comparison
  visualisation.py            shared plotting helpers for notebooks and the app
app/streamlit_app.py          watch the loop, harness switches, model-vs-harness, tool inspector
tools/
  check_conventions.py        house + project convention checks (see Guardrails)
  vulture_whitelist.py        reviewed dead-code false positives (dynamic use)
tests/                        behaviour tests (see Testing and acceptance)
outputs/figures/              generated figures for the article
```

Imports are `from src.harness.loop import ...` etc. The project runs in place from the repo
root (for example `uv run python -m src.evaluation.arena`); it is not installed as a wheel.

---

## 6. Component contracts (what each piece must guarantee)

**Model interface (`models/base.py`).** One method: messages in, a completion out. The stub and
the local model are interchangeable behind it. The harness NEVER inspects which model it holds.

**Stub model (`models/stub.py`).** Deterministic given a seed. Exposes a tunable `competence`
(probability of emitting the right action) and tunable, seeded FAILURE MODES that mimic real
agents: malformed tool call (trailing prose, fenced JSON, wrong types), wrong tool, skipped
verification, a spin that never stops. This is the one knob the arena turns to simulate a
weaker or stronger model, so weak-vs-strong is reproducible and needs no download.

**The loop (`harness/loop.py`).** Show the task + tools, read the next action, run the tool,
feed the observation back, repeat until a final answer or a budget stop. It MUST halt, MUST
respect the step budget, and MUST always emit a final answer or an explicit give-up. ReAct style,
small enough to read on one screen.

**Protocol (`harness/protocol.py`).** The contract between model and harness. Parse the tool
call out of the model's text, validate args against the tool's pydantic schema, and REPAIR the
common malformations (strip prose, unfence JSON, coerce obvious type mistakes). On unrepairable
input, reject cleanly and re-ask with a precise error. A large share of apparent model failure
is really unparsed or invalid output, and this layer is where it is recovered.

**Verify (`harness/verify.py`).** A check applied to the result BEFORE it is accepted. WITHHOLD
rule: a result that cannot be verified FAILS, it is not returned. For checkable tasks the
verifier is mechanical. A model-based check is shown only with the explicit caveat that it needs
evaluation and a budget and does NOT carry the authority of a mechanical check (it is not a
compiler). Prefer mechanical verification wherever the task allows it.

**Retry (`harness/retry.py`).** When a tool errors or verification fails, feed the specific error
back to the model and let it try again, within a bounded attempt count. A transient failure
becomes a correction, not a dead end. Bounded always: no unbounded retry loops.

**Context (`harness/context.py`).** Context is a MANAGED resource, not an ever-growing log.
Truncate and summarize the transcript, and keep bulky tool output OUT of the window (pass a
handle or a short summary instead). Watch quality and cost degrade without this, and recover
with it.

**Budget (`harness/budget.py`).** Step and token budgets, loop detection (catch a spinning
agent), and the stopping criteria the loop obeys. Nothing in the harness runs unbounded.

**Tools (`tools/*`).** Tools are designed for the MODEL, not the human: small, named, validated,
forgiving. Every tool declares a pydantic argument schema via `base.py` and validates before
running. `calculator` uses safe arithmetic (no `eval` of arbitrary code). `kvstore` reads and
writes ONLY inside a temp dir (sandboxed, no escape). `corpus_search` searches the tiny bundled
corpus. `units` converts units and dates.

**Tasks (`tasks/suite.py`, `tasks/check.py`).** Small tasks with PLANTED correct answers
(arithmetic, a lookup in the bundled corpus, a file / key-value transform, a unit or date
conversion). Graders in `check.py` are MECHANICAL: success is measured against known truth,
never judged. Tasks and any injected noise are seeded.

**Arena (`evaluation/arena.py`, `evaluation/comparison.py`).** Run the suite across harness
configs (naive, +parsing, +verify/retry, +context) and across model settings, reporting success
rate, steps, and budget use. `comparison.py` runs the crossover (weak+full vs strong+naive).
`make tasks` runs the arena on the stub.

---

## 7. The two rules that protect the result

**No-answer-leak (project rule, enforced mechanically).** Task ground truth must NOT be reachable
by the model or by any tool. The bundled corpus carries no answer that a grader checks. If the
agent could read a task's solution through `corpus_search`, `kvstore`, or any other tool, the
result is meaningless. `tests/test_no_answer_leak.py` asserts this, and `check_conventions.py`
guards it. When adding a task or a tool, confirm the answer is not retrievable.

**Withhold (acceptance rule).** If a check cannot establish, against the planted answer, that a
result is correct, it FAILS rather than passes. An unverifiable change is not an acceptable
change. This applies to the harness and to our own work on the repo.

---

## 8. Notebooks (01-06)

01 The Loop: the smallest agent, think-act-observe from scratch with the stub and one tool; show
it solve, and show it fail to stop without a budget. The whole skeleton on one screen.
02 Tools and Structured Output: pydantic tool schemas, parse + validate + repair; measure how
many failures were never reasoning at all but unparsed or invalid output.
03 Verification and Retries: add the verifier and the withhold rule, add error-feedback retries,
measure the lift; show the honest limits of a model-based checker.
04 Context Management: let the transcript grow and watch quality and cost degrade, then truncate,
summarize, keep tool output out, bound the steps; show loop detection catching a spin.
05 The Harness Beats the Model (SHOWPIECE): hold the stub fixed, turn layers on one at a time,
watch success climb from a minority to most; then the crossover (weak+full beats strong+naive),
asserted against planted truth; optionally repeat the trend with the real tiny local model.
06 What to Actually Do: the honest framework (design tools for the model; verify and withhold;
budget and detect loops; keep tool output out and summarize; add a subagent only when context
isolation earns it; reach for a framework only when it removes real work; evaluate your harness
like a model). Cross-links to rag_101, decoding_101, rl_101.

Naming is strict: `NN_title.ipynb` with a two-digit prefix `01`..`06` (a convention check).
Notebooks import from `src/`; they do not redefine library logic inline. Each runs under 4 min
on the stub (currently 5-7s each). `/compact` at notebook boundaries (see Token rules).

Artifacts: every notebook saves its figures to `outputs/figures/` (PNG, via
`src.visualisation.save_figure`) and its textual/numerical inputs to `outputs/data/` (JSON).
Keep the total figure count at or under 19 (currently 14). A first cell adds the repo root to
`sys.path` so `import src` works when nbconvert runs from `notebooks/`.

## 9. Streamlit app (`app/streamlit_app.py`)

1. Watch the loop: pick a task and step through the think-act-observe trace, each tool call,
   observation, and the stop.
2. Harness switches: toggle parsing-repair, verification, retries, and context management and
   watch the suite success rate move live.
3. Model vs harness: slide the stub's competence and compare harness configs; find the crossover.
4. Tool inspector: each tool's schema, a sample call, its validation, and a repaired malformed call.

---

## 10. Coding conventions

- `ruff` is the formatter and linter (line length 99, `E501` ignored because the formatter owns
  wrapping). Lint rules: `E, F, W, I, UP, N, B, A, SIM, PTH`. `make lint` = format + check + typecheck.
- `ty` (Astral) is the type checker over `src/`. Public functions and tool/model interfaces are
  type-annotated. pydantic models carry the argument and config schemas.
- Prefer `pathlib` over `os.path` (the `PTH` rule enforces it). No bare `eval`/`exec` of model
  output anywhere, especially the calculator.
- Determinism first: thread an explicit seed through the stub, the tasks, and any sampling. No
  wall-clock or unseeded randomness in the arena path.
- The library holds the logic; notebooks and the app call into `src/`. Do not duplicate harness
  logic in a notebook or in the app.
- Text rule (enforced): NO em dashes anywhere in the repo (code, docs, notebooks, comments).
  Use commas, colons, parentheses, or a plain hyphen. This file follows the rule.

## 11. Guardrails (mechanical, not prose)

- `make lint` = `ruff format` + `ruff check --fix` + `ty check src/`.
- `make deadcode` = `vulture` over `src app tools/vulture_whitelist.py` at `--min-confidence 60`.
  The output is an INVENTORY to review, NOT a deletion queue. The whitelist is hand-checked:
  only reviewed, genuinely-dynamic false positives go in `tools/vulture_whitelist.py`.
- `make conventions` = `tools/check_conventions.py`: house rules (no em dashes, uv-not-pip,
  notebooks named 01-06) plus PROJECT_RULES, including the NO-ANSWER-LEAK rule. Zero findings.
- `make guardrails` = `deadcode` + `conventions`. `make ci` = `sync` + `lint` + `guardrails` + `test`.

## 12. Testing and acceptance

- Tests assert REQUIRED BEHAVIOUR, not implementation. Assert task success against PLANTED
  answers and assert the harness-beats-model crossover; do NOT assert that a given function was
  called a certain way.
- Required coverage (see `tests/`): the loop halts and respects the budget and always emits a
  final answer; malformed tool calls are repaired or cleanly rejected and valid ones validate;
  an unverifiable result is withheld; each tool validates its args and is sandboxed; the full
  harness beats the naive one on the same model and weak+full beats strong+naive; task ground
  truth is not reachable by the model or tools.
- WITHHOLD applies to our own work: if a check cannot establish correctness against the planted
  answer, treat the change as failing. Run `make test` and `make guardrails` before calling done.

## 13. Workflow and Makefile

First-time: `make setup` (installs uv if missing, `uv sync --all-extras`, registers the kernel).
Daily: `make dev` (lint + test) for the fast loop; `make tasks` to run the arena; `make notebooks`
to execute all notebooks on the stub; `make run` for the Streamlit app; `make lab` for JupyterLab.
Before done / before commit: `make ci` (sync + lint + guardrails + test). `make clean` / `make reset`.
`make help` lists every target. Never run `pip`; use the Makefile and `uv`.

## 14. Definition of done (thresholds)

Loop halts and emits a final answer within budget (asserted). Protocol repairs or cleanly rejects
malformed calls (asserted). Unverifiable results withheld (asserted). Harness lift and the
weak-vs-strong crossover asserted against planted truth. No-answer-leak asserted. `make lint` and
`make test` pass with zero errors. `make conventions` has zero findings. Each notebook runs under
4 minutes on the stub. All open-source, CPU-only, no GPU, no key, no registration (verified).

Current calibration (24-task suite, 6 seeds/task, `make ci` green, 28 tests): the climb at mid
competence (0.60) is naive 28% -> +parse 38% -> +verify+retry 84% -> full 89%; the crossover is a
strong model in the naive harness 60% versus a weak model in the full harness 78%. These are set by
`config/settings.yaml` (competence presets, failure weights, context thresholds); retune there if
the suite changes, keeping the climb monotonic and the crossover's margin comfortable.

## 15. Token rules

- Caveman mode: ON. Code-first, minimal prose, no filler. Say the next action and take it.
- `/compact` at notebook boundaries.
- The thesis, the no-answer-leak rule, and the withhold rule are the things never to drop when
  context is tight.

## 16. Cross-links

Sibling Dima806 repos (use the real repo names when linking):
`rag_101` (retrieval as a tool the harness calls), `decoding_101` (how the model emits the
structured output the harness must parse), `reinforcement_learning_101` (the loop as sequential
decisions, verification as verbal reinforcement; note: the PRD calls this "rl_101"),
`quantization_101` (the tiny CPU local model), plus `transformers_101` and `tokenization_101` (the
model internals the harness wraps). Shared uv / Makefile / ruff / ty / pytest tooling across them.
