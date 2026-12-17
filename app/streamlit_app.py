"""harness_101 Streamlit app: see the harness, not just read about it.

Four views: watch the loop step through a task, flip the harness switches and watch the
suite success rate move, slide the model's competence to find the crossover, and inspect
each tool's schema, a sample call, and a repaired malformed call. Everything runs on the
stub, so it is instant and needs no model download.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import SETTINGS
from src.evaluation.arena import default_seeds, evaluate
from src.evaluation.comparison import competence_sweep, crossover
from src.harness.loop import HarnessConfig, run_agent
from src.harness.protocol import parse_action
from src.models.stub import StubModel
from src.tasks.check import grade
from src.tasks.suite import build_suite, make_tools, plans


@st.cache_data
def _suite() -> list:
    return build_suite()


st.set_page_config(page_title="harness_101", layout="wide")
st.title("harness_101: the model isn't the agent, the harness is")

tasks = _suite()
plan_book = plans(tasks)
task_ids = [task.task_id for task in tasks]

view = st.sidebar.radio(
    "View",
    ["Watch the loop", "Harness switches", "Model vs harness", "Tool inspector"],
)
competence = st.sidebar.slider("stub competence", 0.0, 1.0, SETTINGS.stub.competence_mid, 0.05)
seed = st.sidebar.number_input("seed", value=SETTINGS.seed, step=1)


def _config_from_switches(prefix: str) -> HarnessConfig:
    repair = st.checkbox("parse + repair tool calls", value=True, key=f"{prefix}_repair")
    verify = st.checkbox("verify + withhold", value=True, key=f"{prefix}_verify")
    retry = st.checkbox("error-feedback retries", value=True, key=f"{prefix}_retry")
    manage = st.checkbox("manage context", value=True, key=f"{prefix}_ctx")
    detect = st.checkbox("loop detection", value=True, key=f"{prefix}_loop")
    return HarnessConfig(
        name="custom",
        repair=repair,
        verify=verify,
        retry=retry,
        manage_context=manage,
        loop_detection=detect,
        max_steps=SETTINGS.harness.max_steps_full if retry else SETTINGS.harness.max_steps_naive,
        max_retries=SETTINGS.harness.max_retries,
    )


if view == "Watch the loop":
    task_id = st.selectbox("task", task_ids)
    task = next(task for task in tasks if task.task_id == task_id)
    st.write(f"**Prompt:** {task.prompt}")
    st.write(f"**Planted answer:** `{task.answer}`")
    config = _config_from_switches("watch")
    tools = make_tools()
    if task.kv_seed:
        tools["kvstore"].reset(task.kv_seed)  # type: ignore[attr-defined]
    model = StubModel(plan_book, competence, seed=int(seed))
    run = run_agent(task, model, tools, config)
    st.write(
        f"**Stop reason:** {run.stop_reason}  |  **steps:** {run.steps}  |  "
        f"**answer:** `{run.final_answer}`  |  **correct:** {grade(task, run.final_answer)}"
    )
    for message in run.transcript:
        st.markdown(f"**{message.role}**")
        st.code(message.content)

elif view == "Harness switches":
    st.write("Flip the layers on and off and watch the suite success rate move.")
    config = _config_from_switches("switch")
    seeds = default_seeds()
    model_result = evaluate(config, competence, tasks, plan_book, seeds)
    st.metric("suite success rate", f"{model_result.success_rate:.1%}")
    st.write(
        f"avg steps {model_result.avg_steps:.2f} | avg retries {model_result.avg_retries:.2f} "
        f"| avg peak chars {model_result.avg_peak_chars:.0f} | trials {model_result.n_trials}"
    )
    st.bar_chart(pd.DataFrame({"success": model_result.per_kind}))

elif view == "Model vs harness":
    st.write("A weak model in a good harness can beat a strong model in a naive one.")
    seeds = default_seeds()
    levels = [round(0.2 + 0.1 * i, 2) for i in range(8)]
    sweep = competence_sweep(levels, tasks, plan_book, seeds)
    frame = pd.DataFrame(
        {
            "competence": [p.competence for p in sweep],
            "naive": [p.naive for p in sweep],
            "full": [p.full for p in sweep],
        }
    ).set_index("competence")
    st.line_chart(frame)
    cross = crossover(tasks, plan_book, seeds)
    st.write(
        f"strong ({cross.strong_competence}) + naive = **{cross.strong_naive:.1%}**  vs  "
        f"weak ({cross.weak_competence}) + full = **{cross.weak_full:.1%}**  "
        f"-> weak+full wins: **{cross.weak_full_wins}**"
    )

else:  # Tool inspector
    st.write("Each tool declares a validated argument schema.")
    tools = make_tools()
    tool_name = st.selectbox("tool", list(tools))
    tool = tools[tool_name]
    st.write(f"**{tool.name}**: {tool.description}")
    st.json(tool.schema())
    sample = st.text_input(
        "Action Input (try malformed JSON)", value='{"expression": "3 * 14 + 2"}'
    )
    repair = st.checkbox("repair malformed input", value=True)
    parsed = parse_action(f"Action: {tool_name}\nAction Input: {sample}", repair=repair)
    st.write(f"parsed kind: `{parsed.kind}`")
    if parsed.kind == "tool":
        if tool_name == "kvstore":
            tool.reset({"demo": 7})  # type: ignore[attr-defined]
            parsed.args.setdefault("op", "get")
            parsed.args.setdefault("key", "demo")
        st.write("tool result:", tool.call(parsed.args))
    else:
        st.write(f"error: {parsed.error}")
