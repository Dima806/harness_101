# The Model Is Not the Agent, the Harness Is

I built an agent harness (the code wrapped around the model) from scratch, held the model fixed, and switched on each piece one at a time to see what it was worth. A bare loop solved 28% of my task runs. The finished harness solved 89%, the same model throughout. Then I handed the good harness a weaker model, and it still beat a stronger model in the bare loop.

Every agent headline is really a model headline. A new one ships, the benchmark numbers move, and the advice that follows is to wait for the next one. The number people quote is always the model on its own, because that is the only number anyone publishes.

The part that decides whether an agent finishes a task is almost never in that number. It is in the harness: the plumbing that runs the model in a loop, hands it tools, and reads what it says. It checks the result, retries when something breaks, and decides when to stop. Two teams can take the same model and build agents so different that one ships and the other stays a demo. The difference is all scaffolding.

**Reliability is won or lost in the harness far more than in the model.** It is also testable, so I tested it.

I wrote 24 small tasks and set every answer myself: evaluate an expression, look a fact up in a tiny local corpus (a small bundled set of text documents) and compute from it, convert a unit, read a value from a key-value store (values saved under labels) and transform it. A grader, a few lines of code that compare the agent's output to the answer I planted, scores each one, so success is measured, not judged. The model is a stub I wrote and fully control, with a dial for competence and realistic ways it fails when it misses: a malformed tool call, the wrong tool, a confident guess, a spin that never ends. These failure modes are not invented for convenience; each is one I have watched real agents commit, and the stub reproduces them on demand. Because the model is a stub, I can hold it dead still and change only the harness. What transfers is the ordering and the mechanism, not the exact percentages: real models and tasks land elsewhere, but the layers move them the same way. Everything runs on two CPUs in a free Codespace, no GPU, no API key, no download.

## The agent is a while loop

Underneath, an agent is a loop around a model. Show it the task and the tools, read its next action, run the tool, feed the result back, and repeat until it gives a final answer or a budget stops it.

```python
# the whole agent: a loop around a model
messages = [system(task, tools), user(task.prompt)]
for step in range(max_steps):
    action = parse(model.complete(messages))           # read the next action
    if action.is_final:
        return action.answer                           # stop
    observation = tools[action.name].run(action.args)  # act
    messages.append(observation)                       # observe, then repeat
```

With a competent model this solves a task in a handful of steps.

The trouble is the loop does not stop on its own. Take the budget away and an agent that spins keeps spinning. I forced the stub to emit a thought with no action every turn, then ran it twice: once with a large step budget and no loop detection, once with loop detection on. Without it the agent burned its whole budget and still failed. With it the harness caught the repeat and halted at once.

![Horizontal bar chart comparing steps before halting, sixteen with no loop detection against three with loop detection on.](outputs/figures/fig_01_loop_needs_a_stop.png)

The same spinning agent halts only because the harness makes it: sixteen steps spent spinning against three.

## Most failure is the harness, not the model

The contract between model and harness is the tool call. The model writes an action as text, and the harness has to read it, check the arguments against a schema (the fields and types the tool expects), and run the tool. **A large share of what looks like the model being wrong is really the harness throwing away output it could have used.**

I ran the bare loop on the whole suite and sorted the failures by cause. Of the 104 failed trials, 38 were actions the parser choked on and 56 were confident wrong answers that nobody checked. Only 10 were the model reaching for the wrong tool.

![Horizontal bar chart of naive-harness failures by cause, fifty-six wrong answers, thirty-eight unparsed actions, ten wrong-tool errors, zero other.](outputs/figures/fig_02_failure_attribution.png)

Most failures are the harness's to fix: unparsed actions and unchecked answers, not bad reasoning.

The malformed ones are the cheapest to recover. The model meant well and the formatting was off: JSON wrapped in a code block, a stray sentence after it, single quotes where the parser wanted double. A few lines of repair turn those back into valid calls. The rest of that bucket are agents that spun without emitting an action, which no repair can fix.

```python
# the model meant well; the formatting was broken
raw = "```json\n{'expression': '3 * 14 + 2'}\n```"  # fenced, single quotes
args = json.loads(strip_fences(extract_braces(raw)).replace("'", '"'))  # repaired, then validated
```

Switch that repair on, change nothing about the model, and the success rate climbs.

![Bar chart of success rate for the naive harness at 28% and with parse and repair at 38%.](outputs/figures/fig_02_parse_lift.png)

Parsing and repairing the tool call, same model, lifts success from 28% to 38%.

## Make it refuse to be confidently wrong

The bigger bucket was answers nobody checked. An agent that cannot verify its own result and withhold a bad one will hand you a wrong number with full confidence.

My check needs no answer key. It grounds: the final answer has to match a result the tools actually produced, not one the model asserted on its own. An answer the tools never computed gets withheld rather than returned.

```python
# an answer the tools never produced is withheld, not returned
def verify(answer, observations):
    if not observations:
        return False                    # nothing to ground on
    return answer == observations[-1]   # must match the last tool result
```

Verification on its own does not solve more tasks. Instead it stops the agent from returning answers it never checked: the confident wrong answers drop to zero, replaced by an admission that the result could not be verified. What turns those admissions into correct answers is the retry, which feeds the specific error back and lets the model try again, within a fixed limit.

![Grouped bar chart over three harnesses, parse, verify, verify plus retry, showing solved rate and confident-wrong rate; verification drives confident-wrong to zero and retries raise solved to 84%.](outputs/figures/fig_03_verify_retry.png)

Verification kills the confident wrong answers; retries turn the withheld cases into solved ones, from 38% to 84%.

One warning. A mechanical check has authority because it recomputes or grounds against a real result. A model asked to judge another model's answer is confident and unreliable, and it needs its own evaluation and budget before you trust it. I fed both a set of answers I knew were wrong. The grounded check rejected every one. The model-based judge waved them all through.

![Bar chart comparing wrong answers accepted, zero percent by the mechanical grounded check and one hundred percent by the model-based checker.](outputs/figures/fig_03_checker_limits.png)

A model-based checker accepts answers a grounded check rejects. Prefer the mechanical one wherever the task allows it.

## Context is a resource you spend

Every bulky tool result so far has sat in the model's context. Models read long contexts poorly, and a bloated transcript (the growing record of the conversation) buries the instruction and raises the cost. Across my runs the stub's competence falls as the conversation grows, which mimics the lost-in-the-middle effect real models show. The fix is to keep the bulky output out of the window, passing a short handle (a stand-in that still carries the number) instead, and to bound the transcript.

The corpus tasks return a whole document as an observation, so they are where this bites.

![Horizontal bar chart of peak transcript characters on corpus tasks, 1484 unmanaged against 1126 managed.](outputs/figures/fig_04_cost.png)

Keeping bulky tool output out of the window cuts the peak transcript the model reads.

The smaller transcript keeps competence up, so accuracy on those bulky tasks recovers.

![Bar chart of corpus-task success, 78% unmanaged against 97% managed.](outputs/figures/fig_04_quality.png)

The same tasks, the same model: managing context takes corpus success from 78% to 97%, while the full suite sits at 89%.

## The experiment that settles it

Put the layers back in order and add them one at a time, model held fixed: parsing, then verification and retries, then context management. The same model climbs from solving a minority of the suite to solving most of it.

![Bar chart of the harness climb at fixed competence, naive 28%, plus parse 38%, plus verify and retry 84%, full 89%.](outputs/figures/fig_05_climb.png)

Same model, one layer at a time. Success climbs from 28% to 89%.

The next comparison is the one worth dwelling on. I swept the model's competence and ran both the bare loop and the full harness at each setting. **A weak model in the full harness lands above a strong model in the bare loop.** At the marked points, the strong model in the bare loop scored 60%, the weak model in the full harness 78%.

![Line chart of success against competence for the naive and full harness, with two marked points, a strong model in the naive harness at 60% and a weak model in the full harness at 78%.](outputs/figures/fig_05_crossover.png)

A weak model in a good harness beats a strong model in a naive one.

## Where the reliability came from

Add up the layers and you can read off what each one bought, in points of success on the same model: parsing ten, verification and retries forty-six, context management five.

![Horizontal bar chart of success-rate points added by each layer, parse and repair ten, verify and retry forty-six, context management five.](outputs/figures/fig_06_layer_lifts.png)

Most of the climb came from verification and retries.

If you are building one of these, the measurements point to a short checklist. Design tools for the model, not the human: small, validated, and forgiving, and repair the common malformations instead of failing on them. Verify mechanically and withhold when you cannot, and do not mistake a confident model-based judge for a compiler. Budget the steps and catch the spins. Keep bulky output out of the context. Reach for a framework only when it removes real work, and evaluate your harness the way you would a model, on a task suite whose answers you know.

## What I keep after building it

None of these layers is complicated. Parsing, checking, retrying, trimming the transcript: each is a few lines of code, and each moved a number I could not have moved by swapping the model. **The model set a ceiling; the harness decided how close I got, and most of that gap was mine to close.**

The reliability you want is not sitting in a model that has not shipped yet. It is in the loop, and the loop is the part the benchmarks never show you.

The whole project is on GitHub: the from-scratch harness, the controllable stub, the planted-answer task suite, six notebooks behind every figure, and tests that check each claim against the known answer.

https://github.com/Dima806/harness_101

It sits beside the pieces it wraps. Retrieval, treated as a tool the harness calls:

https://github.com/Dima806/rag_101

How a model turns probabilities into the structured text this harness has to parse:

https://github.com/Dima806/decoding_101

The loop as a sequence of decisions, and verification as a reward you shape:

https://github.com/Dima806/reinforcement_learning_101

The tiny model that runs on a laptop, for the optional realism run:

https://github.com/Dima806/quantization_101

---

Proposed Medium tags: AI Agents, LLM, Machine Learning, Data Science, Python
