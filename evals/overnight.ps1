# Overnight eval: the current tinyagent vs the version before the 2026-12-01 fixes, 5 runs of every task each.
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File evals\overnight.ps1
# Takes about 4-6 hours on the Iris Xe. Keep the laptop plugged in; the runner keeps it awake while it works.
# Close Chrome and other big apps first: the model needs ~20 GB of RAM.
$model = if ($env:TINYAGENT_MODEL) { $env:TINYAGENT_MODEL } else { "huihui_ai/qwen3-abliterated:30b-a3b-instruct-2507-q4_K_M" }
$out = "evals\logs\overnight-$(Get-Date -Format yyyy-MM-dd).txt"
New-Item -ItemType Directory -Force evals\logs | Out-Null
Remove-Item Env:TINYAGENT_MAX_REPLY -ErrorAction SilentlyContinue  # each version uses its own default cap
if (-not (Test-Path evals\baseline\tinyagent_before.py)) {
    New-Item -ItemType Directory -Force evals\baseline | Out-Null
    git show 2320bf0:tinyagent.py | Out-File -Encoding utf8 evals\baseline\tinyagent_before.py
}
"started $(Get-Date)  model $model" | Tee-Object -FilePath $out
python evals\run_evals.py $model --ctx 24576 --timeout 2400 --repeat 5 2>&1 | Tee-Object -FilePath $out -Append
python evals\run_evals.py $model --ctx 24576 --timeout 2400 --repeat 5 --agent evals\baseline\tinyagent_before.py 2>&1 | Tee-Object -FilePath $out -Append
ollama stop $model
"finished $(Get-Date)" | Tee-Object -FilePath $out -Append
