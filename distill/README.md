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

## Tasks (2026-12-23)

`tasks/make_tasks.py` builds both sets. Every task was run: its check fails on the starting files and passes on the reference solution.

| Set | Tasks | What's in it |
|---|---|---|
| train | 482 | bug fixes with 1 to 3 bugs (178), writing a function (150), decoding (40), CSV (35), renames across files (30), JSON (29), finding a value in a tree (20) |
| exam | 40 + the 3 original tasks | bug fixes (16), writing a function (10), renames (4), log counting (6), XOR (4) |

- Bug fixes, functions and renames come from [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) (Google Research,
  CC BY 4.0). The exam uses its test split, training uses the rest, and no function name or description appears in both.
- Log counting and XOR are only in the exam, to see whether what it learned carries over to new kinds of work.
- qwen3 has very likely seen MBPP before, so exam scores are for comparing models here, not a measure of coding ability in general.
- The exam also goes to `qwen3:4b-instruct`, which doesn't think out loud. If that already does well, the fine-tune isn't what helped.

The generator runs downloaded code, so run it with no network and no home folder. On Linux, from this folder:

```bash
bwrap --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp \
  --ro-bind MBPP_DIR /mbpp --bind tasks /w --unshare-all --chdir /w python make_tasks.py /mbpp /w
```

`run_tasks.py` runs tinyagent on a task file and saves every session. `kaggle/collect` has the 30B solve the training tasks (up to 3 tries
each); `kaggle/exam` gives the exam to both 4B models and the 30B, twice each.

## Exam before training (Kaggle, 2x T4, 2026-12-23)

43 tasks, 2 tries each, 900 s limit. Only qwen3:4b hit it (8 runs).

| Kind | qwen3:4b | qwen3:4b-instruct | qwen3-coder:30b |
|---|---|---|---|
| bug fix, 1 bug | 11/16 | 11/16 | 16/16 |
| bug fix, 2 bugs | 5/12 | 5/12 | 11/12 |
| bug fix, 3 bugs | 2/4 | 0/4 | 3/4 |
| feature | 16/20 | 10/20 | 17/20 |
| rename across files | 2/8 | 2/8 | 8/8 |
| log counting (never trained on) | 1/12 | 0/12 | 9/12 |
| XOR (never trained on) | 4/8 | 8/8 | 8/8 |
| the 3 original tasks | 5/6 | 4/6 | 6/6 |
| **Total** | **46/86** | **40/86** | **78/86** |
| Median tokens written per run | 10,636 | 754 | 921 |

qwen3:4b thinks out loud; the instruct version doesn't. All that thinking bought 6 more passes for 14 times the tokens, which on an iGPU means minutes
of waiting per task. So the instruct version is the one to train: the target is the 30B's score at about the same length.

The 3 original tasks alone (5/6 and 4/6 vs 6/6) would have hidden most of this gap. The instruct model already gets every XOR task, so log
counting is the only real test of whether training carries over to new work.

## Training

`prepare.py` keeps the shortest clean session per task: tests passed, no repeated calls, given tests untouched, last code edit was run.
`train.py` LoRA-tunes `Qwen3-4B-Instruct-2507` on them (rank 16, 3 epochs, loss only on what the 30B wrote) and writes a Q4_K_M GGUF.
`kaggle/train` runs both on Kaggle and then gives the result the exam above, with the stock model's own prompt template and settings.

## Result (Kaggle, 2x T4, 2026-12-23)

Same exam, same settings, 336 training sessions, 78 minutes of training on one T4.

| Kind | before | **after** | 30B teacher |
|---|---|---|---|
| bug fix, 1 bug | 11/16 | **14/16** | 16/16 |
| bug fix, 2 bugs | 5/12 | **8/12** | 11/12 |
| bug fix, 3 bugs | 0/4 | **1/4** | 3/4 |
| feature | 10/20 | **12/20** | 17/20 |
| rename across files | 2/8 | **7/8** | 8/8 |
| log counting (never trained on) | 0/12 | **7/12** | 9/12 |
| XOR (never trained on) | 8/8 | **5/8** | 8/8 |
| the 3 original tasks | 4/6 | **4/6** | 6/6 |
| **Total** | **40/86** | **58/86** | **78/86** |
| Median tokens written per run | 754 | 869 | 921 |

- It closed about half the gap to the 30B while still writing short answers.
- Log counting went from 0 to 7 of 12 without any log tasks in training, so some of what it learned carries over.
- XOR got worse, and 5 runs hit the 900 s limit (none did before). Still open: why.
- One training run and two tries per task, so a few points either way is noise. Speed on the Iris Xe isn't measured yet.
