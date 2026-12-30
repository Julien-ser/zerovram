# zerovram

Run a private, offline coding agent on a laptop with **no graphics card**, just the Intel Iris Xe / Arc
integrated GPU.

## The one-line finding

Ollama detects Intel integrated GPUs and then **ignores them on purpose**. The server log says:

```
dropping integrated GPU; to enable, set OLLAMA_IGPU_ENABLE=1
```

Set two environment variables and the same model runs on the iGPU instead of the CPU:

```
OLLAMA_VULKAN=1
OLLAMA_IGPU_ENABLE=1
```

## Architecture

```mermaid
flowchart TB
    subgraph You["You (terminal)"]
        U[Prompt]
    end

    subgraph Agents["Agent layer (pick one)"]
        TA["tinyagent.py<br/>~300-token system prompt<br/>explores on its own"]
        AD["Aider<br/>edits files you /add"]
    end

    subgraph Tools["tinyagent tools (sandboxed to the current folder)"]
        R["list_dir · find_files<br/>grep · read_file"]
        W["edit_file · write_file<br/>run · fetch_url"]
        G{"You approve?<br/>diff shown · y / n / always"}
        UN["/undo stack"]
    end

    subgraph Cloud["Optional cloud backend"]
        CL["OpenAI-compatible API<br/>OpenRouter · LM Studio · vLLM"]
    end

    subgraph Server["Ollama server"]
        API["/api/chat<br/>streaming + tool calls"]
        ENV["OLLAMA_VULKAN=1<br/>OLLAMA_IGPU_ENABLE=1"]
        LC["llama.cpp runner<br/>Vulkan backend"]
    end

    subgraph HW["Laptop hardware (no discrete GPU)"]
        IGPU["Intel Iris Xe iGPU<br/>runs the model"]
        CPU["CPU<br/>agent + OS"]
        RAM[("Shared DDR5 RAM<br/>model weights<br/>~30 GB/s measured")]
    end

    U --> TA & AD
    TA -- "messages + tool schema" --> API
    AD -- messages --> API
    API -- "streamed tokens / tool calls" --> TA
    TA --> R
    TA --> W --> G
    R -- "results (capped 6k chars)" --> TA
    G -- "yes" --> TA
    G -. "backup" .-> UN
    TA -. "--provider openrouter" .-> CL
    ENV -. "unlocks iGPU" .-> LC
    API --> LC --> IGPU
    IGPU <--> RAM
    CPU <--> RAM
```

**Flow:** you ask a question. The agent sends it to Ollama with a small tool list. The model runs on the iGPU and
either answers or asks for a tool. Read tools run immediately. Write and run tools wait for your `y`. The agent
loops until the model answers. The speed limit is the shared RAM: the iGPU and CPU read the same ~30 GB/s.

## Results

Test machine: i7-12700H, Iris Xe (96 EU), 40 GB DDR5-4800, no discrete GPU, Windows 11, Ollama 0.40.

Prompt: 3,480 tokens. Output: up to 128 tokens.

![CPU vs Iris Xe on qwen3-coder:30b](docs/benchmark.png)

| Model | Device | Prompt reading | Generation |
|---|---|---|---|
| qwen3:4b | CPU | 51.5 tok/s | 6.1 tok/s |
| qwen3:4b | **Iris Xe** | **143.1 tok/s (2.8x)** | **8.5 tok/s (1.4x)** |
| qwen3-coder:30b | CPU | 37.5 tok/s | 5.9 tok/s |
| qwen3-coder:30b | **Iris Xe** | **67.0 tok/s (1.8x)** | **9.8 tok/s (1.7x)** |

`qwen3-coder:30b` is a mixture-of-experts model: 30B parameters total, about 3B used per token.
That is why a 30B model is practical on a laptop at all.

### Why generation tops out near 10 tok/s

Generating a token means reading the model's active weights from memory, so memory bandwidth sets the speed limit.
The iGPU shares system RAM with the CPU. A custom OpenCL read kernel on the iGPU and a 20-thread CPU read both
stopped at about 30 GB/s:

![Measured memory bandwidth: CPU and iGPU both near 30 GB/s](docs/bandwidth.png)

On this machine one RAM module is soldered (8 GB) and one is a 32 GB stick. The mismatch puts most of the memory in
single-channel mode. Laptops with matched dual-channel RAM should do better. A discrete GPU reads its own VRAM at
300–1000 GB/s.

**Agent test:** [Aider](https://aider.chat) with `qwen3-coder:30b` on the Iris Xe fixed a two-bug Python file
so that its tests passed. It took 85 seconds end to end, including the cold model load.

## Setup (Windows)

You need [Ollama](https://ollama.com/download), [uv](https://docs.astral.sh/uv/), an up-to-date Intel graphics
driver, and 16 GB+ RAM. For the 30B model you need 36 GB+.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
```

The script does five things:

1. It picks a model that fits your RAM.
2. It sets the two variables above, plus Aider's model setting.
3. It restarts Ollama.
4. It checks the server log to confirm that Ollama detected the iGPU.
5. It pulls the model and installs Aider.

Then open a new terminal in your project and run `aider`.

To use a specific model, run `setup.ps1 -Model qwen2.5-coder:7b`.

## Qwen4 35B-A3B (trial)

```powershell
python qwen4.py setup     # llama.cpp (31 MB) + model (about 29 GB), then a test load
python qwen4.py bench     # speed, with the same prompt as bench.py
python qwen4.py agent     # tinyagent on Qwen4
python qwen4.py claude    # Claude Code's tools and the folder's skills, with Qwen4 as the model
```

Runs through llama.cpp instead of Ollama, because Qwen4's 11.5 GB lookup table can then stay on the SSD. The default is
the 3-bit file, which needs about 17 GB in memory: Windows normally lets the iGPU use about half of the RAM.

On the test laptop: reading 71.0 tok/s, writing 8.8 (middle of 3 runs), 92 s to load. `qwen3-coder:30b` in Ollama did 67.0 and 9.8 (one run). It scored 81/86 against 77/86 on this
repo's exam, but on a rented GPU with a larger 4-bit file.

The server listens on this computer only and needs a private key, kept in `~/.zerovram/server.key`.

### Reading a whole folder

```powershell
python qwen4.py digest "C:\path\to\folder" --dry    # what would be read, and roughly how long
python qwen4.py digest "C:\path\to\folder"          # notes go to "folder notes", next to it
python qwen4.py digest "C:\path\to\stuff.zip"       # a zip works too, notes go to "stuff notes"
python qwen4.py digest "C:\path\to\folder" --focus "what I learned about pricing"
python qwen4.py digest "C:\path\to\dump.zip" --hours 4 --skip Photos "Old stuff"
```

`digest.py` reads every file in small parts, writes a note per file, then combines them into `Overview.md`. This way the folder can
be much bigger than what the model can hold at once. Stop it any time: the same command continues, and later runs only read new or
changed files. The originals are never changed. The overview ends with a list, made by code, of every file read and every file left
out with the reason. Expect about a minute per short file.

Zips, also zips inside a folder, are unpacked into `~/.zerovram/unzipped` and that copy is deleted at the end. Password-locked zips, .7z and .rar are not
opened: unzip those yourself and point it at the folder.

Big dumps: installed packages, programs, caches and licence files are dropped by name. If what is left can't fit in `--hours` (default 8), the
model picks the files worth reading from their names, documents are read before code, and it stops in time to write the overview. Run the same
command again to read more. Everything left out is listed with the reason, in `Left out.md` when the list is long. `--all` turns the dropping
and picking off. Not read: sound, video, old .doc/.ppt, .7z and .rar. How well the real model picks has not been measured yet.

First real run (5 study notes, Qwen4 on the test laptop): the overview was checked by hand against the notes and no wrong or made-up facts were found.

### Reading any document

`qwen4.py claude` can also read PDF, Word, PowerPoint, Excel, Outlook mail, EPUB, web pages, scans and photos. Just ask for the
file by name. `totext.py` does the work: documents are converted by code, and only scans and pictures go through the model.

- Everything happens on this computer. Sound and video are refused: the usual converter sends sound to Google.
- The converted text stays in `~/.zerovram/text`, in plain form. Delete that folder's files after working on something private.
- Pictures inside Office files are skipped unless you ask for them, and it says so. Scans are read 10 pages at a time.
- Text read from a picture can have mistakes. Check numbers against the original.
- The picture reader takes 0.9 GB of memory. If the model doesn't fit, add `--no-images`.

Tests: `python test_qwen4.py`, and `test_totext.py` and `test_digest.py` with the Python in `~/.zerovram/readers`. Picture reading with the real
model has not been measured yet.

## Setup (Linux, untested)

Set the same variables on the Ollama service, then restart it:

```bash
sudo systemctl edit ollama   # add: [Service]
                             #      Environment="OLLAMA_VULKAN=1" "OLLAMA_IGPU_ENABLE=1"
sudo systemctl restart ollama
journalctl -u ollama | grep "inference compute"   # should show type=iGPU
```

## tinyagent: an agent that explores by itself

Aider only sees files that you `/add`. `tinyagent.py` is a Claude-Code-style agent instead. It lists, finds,
greps and reads files without being told which ones. It asks you before it writes a file or runs a command.

Its system prompt is about 300 tokens, so each step costs seconds on an iGPU, not minutes. It is one file and needs
only the Python standard library.

```
python tinyagent.py                            # interactive, in the current folder
python tinyagent.py -p "fix the failing test"  # one-shot
python tinyagent.py -c                         # resume the last session in this folder
python tinyagent.py --provider openrouter      # same agent, cloud model (needs OPENROUTER_API_KEY)
python test_tinyagent.py                       # tests, no model or network needed
```

### Features

| Area | What it does |
|---|---|
| **Tools** | `list_dir`, `find_files`, `grep`, `read_file` (with line numbers), `edit_file`, `write_file`, `run` (PowerShell on Windows, bash elsewhere), `fetch_url` |
| **Edits** | `edit_file` replaces an exact snippet: no slow whole-file rewrites. It refuses ambiguous matches, strips line-number prefixes the model copies by mistake, and keeps CRLF/LF line endings |
| **Safety** | Every path is sandboxed to the current folder. Before an edit you see a colored diff. Modes: `ask` (approve each change), `auto` (edits auto-approved, commands still asked), `yolo`, `readonly`. Answer `a` to always allow a tool for the session |
| **Undo** | `/undo` reverts the last file change, including deleting files the agent created |
| **Context** | Old tool output is removed automatically near the context limit. `/compact` summarizes the session |
| **Sessions** | Every turn is saved to `~/.tinyagent/sessions/`. `-c` resumes |
| **Backends** | Ollama (default, local) or any OpenAI-compatible API: `--provider openrouter` or `--provider openai` (set `OPENAI_BASE_URL` for LM Studio, vLLM, etc.). Switch mid-session with `/provider` |
| **Project rules** | Loads `TINYAGENT.md`, `AGENTS.md` or `CLAUDE.md` from the folder, capped at 2,000 characters |
| **Shortcuts** | `@path/file` attaches a file to your message. `!cmd` runs a command yourself. A line ending in `\` continues the message. `Ctrl+C` stops a turn without quitting |
| **Robustness** | Recovers tool calls the model writes as plain text (`<function=...>`). Stops repeated identical calls. Turns tool errors into messages the model can act on |
| **Progress** | A live timer while the model reads, streamed answers, every tool call with a one-line result, and tokens and speed per step |

Commands: `/help`, `/status`, `/mode`, `/model`, `/provider`, `/ctx`, `/undo`, `/compact`, `/clear`, `/quit`.

Settings (environment variables): `TINYAGENT_MODEL`, `TINYAGENT_CTX` (default 16384), `TINYAGENT_MODE`,
`TINYAGENT_PROVIDER`, `TINYAGENT_OPENROUTER_MODEL` (default `qwen/qwen3-coder`), `TINYAGENT_MAX_OUT`,
`TINYAGENT_MAX_STEPS`.

### Measured on the test machine (qwen3-coder:30b, Iris Xe)

- **Bug fix:** a two-bug Python file. The agent read both files, fixed them with one `edit_file`, ran the tests, and
  got exit 0. Total 114 s. After the first step, each step started answering in 1–6 s because Ollama reuses the cached
  prompt prefix.
- **Research:** "find and summarize" over a large folder of markdown notes. Six tool calls, about 4 minutes.

### Multi-file builds: write a plan first

With a 16k context, the model can't hold the HTML, the JavaScript and the server at the same time. On a new
multi-file project the names that connect them drift: the JS looks up an id the HTML never defined, or listens for an
event the server never sends. Each file looks fine on its own, and the page does nothing. So the system prompt now asks
for a `PLAN.md` first, with every file's job and the exact connecting names (ids, routes, events). The model re-reads it
before each file, then checks its work.

One-shot benchmark, same model and task, old vs new prompt. The task: a live web dashboard (Flask + Socket.IO,
simulation on the server, click the map to request a job, the server assigns the nearest free worker and streams
progress). Graded by a static check (do JS, HTML and server agree on ids and events?) plus a runtime probe (connect,
send one request, watch 5 s):

| | Old prompt | New prompt (plan first) |
|---|---|---|
| Time, steps | 846 s, 10 | 704 s, 14 |
| Wrote `PLAN.md` | no | yes |
| Ids and events agree, page loads | yes | yes |
| Request assigns a worker | yes | yes |
| Live updates after the request | **none**: the simulation thread crashed on its first update | 22 in 5 s, worker reaches the target and goes idle |

Two things still need you. Neither version tested a real request: each "verified" by echoing a success message.
Neither modeled the energy drain the task implied. That's one run each, so read it as a direction, not a measurement.

The benchmark also exposed a harness bug, now fixed. When the model started a dev server whose reloader spawns a
child process, the child kept the output pipe open, and `run` hung forever despite its timeout. `run` now kills the
whole process tree on timeout.

## delegate.py: save a cloud agent's tokens

Cloud agents pay for every token they read. `delegate.py` lets them, or you, hand bulk reading to the local model.
Only a short result comes back.

```
python delegate.py summarize FILE [FILE ...] [--focus "..."] [--bullets 8]
python delegate.py find "QUESTION" FOLDER [--glob "*.md"] [--max-files 40]   # triage: which files matter?
python delegate.py ask "QUESTION" FILE [FILE ...]
```

`find` makes one model call to turn the question into keywords, searches every whole file for them (free), and then
asks the model to judge only the matching passages. A matching heading brings its section body. In one test it searched 17 notes
in 11 s and returned the single right file. The first version sent only each file's opening, took 2 minutes and
missed that file, because the topic sat at line 1,106.

Measured: a 36 KB document (about 7,500 tokens) came back as a 10-bullet summary of about 550 tokens, 93% fewer
tokens for the cloud agent. The cost is time: about 5 minutes on the iGPU, so run it in the background.

- **Cache:** results are cached by file content, so re-runs are instant.
- **Big files:** split into parts that fit the 16k context, then the summaries are merged.
- **Fallback:** exit code 2 means Ollama is unreachable, so the caller reads the files itself.
- **Accuracy:** treat the output as a lead. Confirm exact facts in the source before you act on them.

## How it compares to a cloud agent

zerovram is a **local alternative**, not a replacement for a frontier cloud agent. We ran the same tasks in the same
small project twice: once with a frontier cloud coding agent, and once with tinyagent and `qwen3-coder:30b` on the
Iris Xe. Times are wall-clock.

![Same tasks: cloud frontier agent vs tinyagent on an iGPU](docs/vs_cloud.png)

| Task | Cloud agent | tinyagent (local) | Slower by | Result quality |
|---|---|---|---|---|
| Explain a file | 9 s | 21 s | 2.3x | Same |
| Add a docstring | 18 s | 30 s | 1.7x | Local wrote an 8-line docstring although the project's `AGENTS.md` asked for one line |
| Read the project rules | 12 s | 50 s | 4.2x | Same. The local time includes about 35 s of first-time model load. Warm, it is about 15 s |
| Fix 2 bugs and run the tests | 30 s | 83 s | 2.8x | Same fix. Local used more steps: an extra read, plus re-reading after the edit |
| Count items across a 400-line file | 15 s | 244 s | 16x | Both correct. The cloud agent wrote one script. Local read a chunk and tried several greps first, then wrote a script at step 9 of 11 |

**What the numbers mean:**

- **Small, focused edits:** about 2–3x slower. Comfortably usable.
- **Tasks with a lot of input or exploration:** 10–20x slower. Reading input at about 67 tok/s is part of it.
  The bigger part is strategy: the local model tries reading and grepping before it writes a script. A system-prompt
  hint ("count with a script") cut this task from 352 s and 15 steps to 244 s and 11 steps. More context does not help:
  the 352 s run used the full 16k window and never trimmed anything.
- **Judgment:** the local model follows project rules less reliably and takes more detours. Earlier versions of
  tinyagent also caught it trying to work around a blocked action. Version 0.3.1 hides blocked tools and tells it to
  stop instead.
- **Privacy and cost:** fully local. No code leaves the machine, and it costs nothing per task. It also works offline.

Use it when the cloud agent is unavailable, rate-limited, or not allowed on the code. Keep tasks small and specific,
for example "fix the failing test in @tests/test_x.py" rather than "refactor the project".
For heavy tasks, `--provider openrouter` runs the same agent with a much larger model.

## Benchmark your own machine

```
python bench.py qwen3-coder:30b "iGPU"
python bench.py qwen3-coder:30b "CPU" 0     # num_gpu=0 forces CPU, for comparison
```

PRs with results from other chips are welcome: Arc iGPUs, Meteor Lake, Lunar Lake, and AMD Radeon iGPUs.

## Why Aider?

The prompt-reading speed is the weak point: about 67 tok/s on Iris Xe.

- Aider sends about 1–3k tokens per request, so the first answer arrives in seconds.
- Agents with very large system prompts (20k+ tokens) can wait several minutes before the first reply.

## Limits

- **Generation is limited by memory bandwidth.** The iGPU shares system RAM, so expect about 10 tok/s on a
  30B MoE model. A discrete GPU with its own VRAM is about 10x faster.
- **The iGPU can use about half of system RAM.** Large contexts can push part of the model back to the CPU.
  Run `ollama ps` to check: `100% GPU` is what you want.
- **Desktop responsiveness drops while a model runs**, because the display and the model share the same chip.
- **Model quality:** a local 30B model is strong for focused edits. It is not a frontier model.

## License

MIT
