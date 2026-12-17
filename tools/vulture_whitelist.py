# Reviewed vulture false positives: names that ARE used, but only from places vulture
# does not scan (the tests, the notebooks, or tools/check_conventions.py), plus one
# attribute pydantic reads dynamically. Each was hand-checked; this is not the raw report.
# Format is vulture's own: a bare reference marks the identifier as used. Ruff ignores
# F821/B018 here (see pyproject). Regenerate candidates with `vulture --make-whitelist`.

# pydantic-settings reads this configuration attribute dynamically.
model_config

# Used by tests/test_no_answer_leak.py and by tools/check_conventions.py (not scanned).
answer_is_reachable

# Task length, shown in notebooks 01 and 05.
_.n_tool_steps

# Plotting helpers called from the notebooks (notebooks are not scanned by vulture).
save_figure
success_bars
grouped_bars
horizontal_bars

# The model-based checker caveat is demonstrated only in notebook 03.
LenientModelVerifier

# The optional local GGUF model is exercised only in the realism cells of notebook 05.
LocalLLM
