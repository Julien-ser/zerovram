# Distilled 4B: can qwen3:4b learn to do what the 30B does?

Plan: qwen3-coder:30b solves small coding tasks with tinyagent, only sessions whose tests pass become training data, qwen3:4b is
LoRA-tuned on them, then both take the same exam.

## Baseline (Kaggle, 2x T4, 2026-12-22)

`baseline/baseline.py`, 3 tries per task, 420 s limit each, evals from the `abliterated-models` branch.

| Task | qwen3:4b | qwen3-coder:30b |
|---|---|---|
| bugfix | 1/3 | 3/3 (median 26 s) |
| ctf_xor | 1/3 | 3/3 (median 10 s) |
| feature | 3/3 (median 185 s) | 3/3 (median 35 s) |
| **Total** | **5/9** | **9/9** |

`lingo` is left out: its checker needs Playwright, which this run didn't install, so nobody could pass it.

How the 4B fails: its tool calls are well formed. It spends thousands of tokens thinking before small steps (up to 11,249 for one), and it
reports success without running the tests, once writing an invented flag. Those habits are what the training data should fix.

Both models fit on the two T4s (the 30B used about 22 GB across them). These speeds are Kaggle GPU speeds, not Iris Xe speeds.
Three tasks with three tries is a small exam: enough to show a big gap, not a small one.
