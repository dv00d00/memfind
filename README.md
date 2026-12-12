# memfind

Semantic search over a Markdown memory store, Codex memory, and local Claude Code and Codex transcripts.
One NativeAOT executable, no service, no server. Embeddings run locally; model weights are downloaded on first use.

## Run locally

Requires the .NET 10 SDK. On macOS the CPU ONNX Runtime package is selected automatically;
Windows and Linux retain the GPU package (CPU inference also works with it).
Intel macOS selects ONNX Runtime 1.23.2 because the newer packages no longer contain
`osx-x64` native binaries; Apple Silicon uses 1.32.0.

```sh
dotnet build -c Release
dotnet run -c Release --no-build -- index
dotnet run -c Release --no-build -- "what did we decide about deployment"
dotnet run -c Release --no-build -- stats --json
python3 tests/smoke.py
# Or test a published executable: python3 tests/smoke.py path/to/publish/memfind
# Two-model regression (downloads Gemma 2 too): python3 tests/models.py path/to/publish/memfind
```

The smoke check creates isolated Claude/Codex/memory fixtures and runs real gemma embeddings,
search, show, incremental updates, agent filtering, deletions and memory edits. It needs the
first-use model download, and does not index or change your real histories.

To publish a native executable for the current platform: `dotnet publish -c Release`.

## Source paths

Paths use the current OS conventions and support `~` in CLI arguments. A missing source is
skipped when another transcript root exists. The default store is created on `index`.

| Source | Default | Override |
| --- | --- | --- |
| Memory/index store | .NET local application data directory + `memfind/memory` | `--store PATH` or `MEMFIND_STORE` |
| Claude chats | `~/.claude/projects` | `--claude-projects PATH` |
| Codex chats | `~/.codex/sessions` | `--codex-sessions PATH` |
| Codex memory | `~/.codex/memories` | `--codex-memories PATH` |

`CODEX_HOME` replaces `~/.codex` for both Codex roots. Existing Windows memory stores can
still be selected with `--store C:\Git\docs\memory`.

Codex memory includes `MEMORY.md`, `memory_summary.md`, `rollout_summaries/**/*.md` and
`extensions/ad_hoc/notes/**/*.md`. It is chunked into passages with original file and line
anchors, in the same memory index as the ordinary Markdown store. Raw memory intermediates
and skill files are excluded.

Codex sessions use `session_meta` for session/cwd/agent identity and canonical
`response_item` user/assistant messages for text. Tool results, reasoning, system/developer
messages and duplicate `event_msg` records are excluded. Short Codex messages are retained.
`--no-agents` also excludes Codex rollouts whose session metadata identifies a subagent.
Both `.jsonl` and compressed `.jsonl.zst` sessions are read directly, including by `show`.
Archive anchors use decompressed line numbers. Unchanged archives are skipped; a changed
archive is replaced in the index in full. No external `zstd` command is needed.
Source transcripts and memories are read only; indexes are written only under the store.

## Commands

| Command | What it does |
| --- | --- |
| `memfind index [options]` | Build both indexes into `<store>\.memfind\` |
| `memfind <query words...>` | Search memories, chats and agent chats (memories first) |
| `memfind <query words...> --chats` | Search chat transcripts only (main and agent) |
| `memfind <query words...> --memories` | Search memories only |
| `memfind show <file>:<line> [-c N]` | Print that transcript message in full, with neighbours |
| `memfind stats` | What is indexed |
| `memfind collection add <name> <folder>` | Register a folder of Markdown (`*.md`, recursive) as a document collection |
| `memfind collection remove <name>` / `list` | Drop a collection and its index / list them |
| `memfind <query words...> --docs` | Search every document collection (passages, with source URL and capture date) |
| `memfind <query words...> --collection <name>` | Search one collection |
| `memfind context-hook` | Claude Code / Codex UserPromptSubmit hook, JSON on stdin/stdout |
| `memfind serve` | Keep one query session loaded for chat searches and `context-hook` over separate per-user named pipes |
| `memfind --help` | Usage |

Every command takes `--model gemma|gemma2` or a comma list such as `gemma,gemma2`; `gemma` is the default.
On `index`, a list builds each model in turn; on a query it searches with each and fuses the rankings.

## Flags

| Flag | Applies to | Meaning |
| --- | --- | --- |
| `--store <path>` | all | Memory/index store root (see Source paths) |
| `--claude-projects <path>` | all | Claude transcript root |
| `--codex-sessions <path>` | all | Codex transcript root |
| `--codex-memories <path>` | all | Codex memory root |
| `-k N` | queries | Hits per source (default 5) |
| `-c N` | `show` | Kept messages of context on each side (default 3) |
| `--json` | queries, `show`, `stats` | JSONL instead of columns |
| `--chats` / `--chats-only` | queries | Search chat transcripts only (main and agent) |
| `--memories` / `--memory-only` | queries | Search memories only; with `--chats` it is an error (exit 2) |
| `--all` | queries | Search everything — the default, accepted for old callers |
| `--chats-only` / `--memory-only` | `index` | Skip the other half |
| `--rebuild` | `index` | Ignore the incremental state, re-read every transcript and document (document vectors of unchanged passage text are kept) |
| `--docs` | `index`, queries | Index / search document collections only |
| `--collection <name>` | `index`, queries | Index / search that collection only |
| `--no-fts` | queries | Leave the full-text (BM25) leg out of the fusion: vectors only, as before |
| `--fts-weight <w>` | queries | RRF weight of the BM25 leg (default 0.25) |
| `--no-agents` | `index` | Skip subagent transcripts and sidechain messages (indexed by default; `--include-agents` is accepted and does nothing) |
| `--sources <list>` | `index` | `claude`, `codex` or `claude,codex` (default both). Codex means its rollouts and its memories. Changing it rebuilds the chat index and rewrites the memory index; on other commands it is validated and ignored. E.g. `memfind index --sources claude`: Codex can import Claude chats, which indexes them twice |
| `--model <name>` | `index`, queries, `stats` | `gemma` (default), `gemma2`, or a comma list such as `gemma,gemma2` |
| `--gpu` | `index` | Try the CUDA execution provider, fall back to CPU |
| `--threads N` | all | Intra-op and parse threads (default: half the cores; a search uses 4 intra-op) |
| `--offline` | all | Fail instead of downloading missing model files |
| `--budget-ms N` | `context-hook` | Give up silently N ms after process start (default 7000) |
| `--idle-minutes N` | `serve` | Exit after N minutes without a query (default 30) |

## Resident chat search on Windows

Start `memfind serve --model gemma --offline` to keep the CPU model warm. From PowerShell 7.2+:

```powershell
& .\tools\Search-MemFind.ps1 -Query 'How did we tune the ONNX graph?' -K 5 -Verbose
```

The script returns the same objects as `memfind --chats --model gemma --offline --json -- <query>`,
including the full-text leg. It uses a live host for the selected store without starting a new process.
If the host is absent, ambiguous or unavailable it runs the offline CLI once. Use `-RequireHost` to
disable fallback, `-Exe` to override the fallback executable, and `-Store` to match a custom `serve --store`.
The script never starts a server. The optional prompt hook can still start one on demand.

Each connection carries one UTF-8 JSON line in each direction. Send `{"query":"ONNX","k":5}` followed by
LF (16 KiB including LF, k defaults to 5 and ranges from 1 to 100). The reply contains a `hits` array
or an `error` code. The server selects the store, model and device at startup and reads the current index
for each request. Both successful searches and hook queries refresh the idle timer (default 30 minutes).

## Full text and fusion

`index` also writes `<store>/.memfind/memfind.db` (SQLite, WAL). It holds an FTS5 index over the memories
(title, description and index hook, plus the whole note body, which the vectors never see) and the chat
chunks (whole text, not the 300-character preview). A query runs each model's cosine ranking and the BM25
ranking and fuses them with RRF (k = 60; the BM25 leg weighted by `--fts-weight`, default 0.25). An exact
identifier, item number or section number (`submissionAuthorityInd`, `75870`, `127A`) is then found even
when no vector ranks it. With full text, the score column is the fused score, and `--json` carries
`models` with an `fts` leg. `--no-fts` gives the old vector-only search. The prompt hook uses full text
only with `context-hook --fts`. There the BM25 leg only reorders hits; every hit still needs a model
cosine above its floor.

The tokenizer is `unicode61 remove_diacritics 2`, without stemming. A query word with inner punctuation
(`MN.1.1`, `GK_COMMENTS`) becomes a phrase of its parts. Every term is quoted, so FTS5 syntax in a query
has no effect. Common English stopwords are dropped.

An existing store needs no migration step. The next `memfind index` creates `memfind.db` and fills the
memory and chat full text by parsing alone, with no embedding. Until then, searches use vectors only.

## Document collections

```sh
memfind collection add medicare C:\Git\docs\medicare\official\md
memfind index --collection medicare --model gemma,gemma2 --gpu
memfind submissionAuthorityInd --collection medicare -k 5          # every model with vectors, plus BM25
memfind how long must an assignment agreement be kept --docs --json
memfind show C:\Git\docs\medicare\official\md\law\act-c138-v2-health-insurance-act-1973.md:2391 -c 1
```

Files are split at Markdown headings. Each section is then packed into passages of at most 1,600 cleaned
characters; a section shorter than 300 characters runs on into the next. A table longer than one passage
is cut between rows (pipe tables at each row, HTML tables at `</tr>`). Every piece repeats the header
row(s). Each passage keeps its heading path and its 1-based line range. The text that is embedded,
indexed and returned has HTML tags, entities, Markdown escapes and `**` removed. The YAML front matter is
read: `title`, `publisher`, `source_url`, `captured`, `last_updated`, `source_page`, `source_file`,
`topic`. There is no cap on hits per file. Without `--model`, a document search uses every model the collection has
vectors for; each leg ranks at least 60 candidates before the fusion.

A doc hit prints five lines:

- the score, `doc`, the collection, `captured` and the document title;
- the heading path;
- the `<file>:<line>` anchor with the line range;
- `source_url`;
- a 160-character preview.

In `--json`, a doc hit has these fields:

- `source="doc"`, `score`, `collection`;
- `file` (absolute) and `path` (relative to the collection);
- `line` (equal to `lineFrom`), `lineFrom`, `lineTo`;
- `heading`, `title`, `publisher`, `source_url`, `captured`;
- `last_updated`, `source_page`, `source_file` and `topic` when present;
- `text` (the whole passage) and `models`.

`show` on a document anchor prints that passage's original lines, with `-c` passages on either side
(`--json`: `path`, `lineFrom`, `lineTo`, `heading`, `anchor`, `text`).

Re-indexing works per file: size and time first, then SHA-256. A changed file is replaced in one
transaction, and passages whose text did not change keep their vectors. Vectors are embedded afterwards in
slices of 1,024 passages, each committed, so an interrupted index resumes where it stopped. A plain
`memfind index` (for example from SessionStart) refreshes the passages and full text of every registered
collection but embeds nothing. It names the passages that still lack vectors; `index --docs` or
`--collection <name>` embeds them.

## Exit codes

| Code | When |
| --- | --- |
| 0 | Success |
| 1 | Missing or outdated index, missing transcript, or an anchor line that is not a kept message |
| 2 | Bad arguments |

## Output — text

The first line of every hit starts with the score, then the source padded to six characters:
`memory` (memory store), `chat`/`agent` (Claude main/subagent transcripts) or `codex`/`codex-agent` (Codex main/subagent rollouts). A default search prints the
memory hits, a blank line, then the chat and agent hits ranked together.

Memory hit, two lines:

```
0.611  memory  workstation   feedback_unsigned_installers.md   Unsigned installers
       He cancels the UAC prompt on anything unsigned ...
```

Chat hit, three lines — score row, anchor, preview:

```
0.628  chat    2026-09-15 08:51  assistant   c--Git   755e4845
       C:\Users\me\.claude\projects\C--Git\755e4845-....jsonl:8412
       the 160-char preview, newlines collapsed ...
```

The second line is the anchor: feed it straight to `memfind show`.

Under a model list such as `--model gemma,gemma2` the score column is the fused score and the first
line ends with the legs that produced it: `[gemma #1 0.592 gemma2 #1 0.780]`.

`show`, one header plus the full text per message, blank line between; the anchored message's
header starts with `>>>` instead of `---`:

```
--- user  2026-09-15 08:50  line 8402
...full text...

>>> assistant  2026-09-15 08:51  line 8412
...full text...
```

## Output — `--json`

One object per line (JSONL). Chat `ts` is the original transcript message timestamp;
memory `ts` is the source file's last-write time in UTC (absent in older indexes).
Text mode renders chat time locally. `score` is rounded to 4 decimals.

| Shape | Fields |
| --- | --- |
| Memory hit | `source="memory"`, `score`, `file`, `theme`, `title`, `description`, `ts`, `line` (Codex memory passage anchor; 0 for ordinary store documents) |
| Chat hit | `source="chat"`/`"agent"` (Claude) or `"codex"`/`"codex-agent"` (Codex), `score`, `file` (full transcript path), `line`, `uuid`, `chunk`, `session`, `cwd`, `role`, `ts`, `text` (the stored preview) |
| `show` | `role`, `ts`, `line`, `uuid`, `anchor` (bool), `text` (full) |
| `stats` | `store`, `memories`, `memoryBytes`, `memoryModel`, `chatItems`, `transcripts`, `chatModel`, `includeAgents`, `metaVersion`, `vecBytes`, `metaBytes`, `stateBytes`, `threads`, `batch`, `cores`, `models` |

Under a model list a hit's `score` is the fused score and it carries `models`, one object per
contributing leg: `{model, score, rank}` — that leg's own cosine and 1-based rank. `stats` always
carries `models`, one object per model with an index on disk: `{key, memories, memoryBytes,
memoryModel, chatItems, transcripts, chatModel, vecBytes}`; the top-level fields stay gemma's.

`line` is the 1-based line of the message's JSONL record in `file`; `uuid` is that record's
top-level `uuid`. A long message is split into chunks that share `line` and `uuid` and differ by
`chunk` (0-based).

## On disk

All under `<store>/.memfind/` (with a `.gitignore` of `*`).

| File | Schema |
| --- | --- |
| `index.json` | `{model, dim, builtAt, items:[{file, theme, title, description, vec[dim]}]}` — the memory index, read whole |
| `chats.vec` | Raw little-endian `float32[dim]` per item, back to back; item *i* is at `i * dim * 4` bytes. Memory-mapped at search time |
| `chats.meta.jsonl` | One object per item, in `chats.vec` order: `{i, file, source, session, cwd, role, ts, line, uuid, chunk, text}`. `file` is an absolute native path; `text` is the 300-char preview |
| `chats.state.json` | `{model, dim, metaVersion, includeAgents, sources (1 claude, 2 codex, 3 both; absent means both), files:[{path, length, lines, lastWriteUtc, itemsFrom, itemsCount}]}` — the incremental state: bytes and lines already consumed per transcript (compressed file size for archives), and the item range they produced |

Index progress reports processed fragments and characters per second (current interval and
overall embedding average). Characters count the text supplied to the embedder, excluding
JSON records and tool output; the count uses .NET UTF-16 string length.

Each model keeps its own set and inserts its key into the names above: `index.gemma.json`,
`chats.gemma.vec`, `chats.gemma.meta.jsonl`, `chats.gemma.state.json`, and `.gemma2` likewise.
Files without a key are left from a removed model; memfind ignores them. `dim` is 768.

`metaVersion` is the layout of `chats.meta.jsonl` (currently **3**). Version 3 adds absolute paths and source tags for mixed Claude/Codex roots. A search against an older one
fails with `chats.meta.jsonl is old — run: memfind index --rebuild` and exit 1; `index` rebuilds
from scratch on the mismatch instead.

## Models

| Key | Model | Dim | Files in the OS local application data directory under `memfind/<model>/` |
| --- | --- | --- | --- |
| `gemma` (default) | embeddinggemma-300m, int8 | 768 | `model_quantized.onnx`, `model_quantized.onnx_data`, `tokenizer.model` |
| `gemma2` | EmbeddingGemma 2 (google/embeddinggemma-2), text path, int8 ONNX by onnx-community, pinned revision, SHA-256 checked | 768 | `model_quantized.onnx`, `model_quantized.onnx_data`, `tokenizer.model` (Google's) |

gemma2's index files carry `.gemma2` (`index.gemma2.json`, `chats.gemma2.vec`, ...). Its graph also takes
image, video and audio features; memfind feeds them empty. See docs/rag.md for the files, hashes and the
measurements.

Downloaded from huggingface.co on first use; `show` never loads a model. gemma's weights are
external to the graph, so both `.onnx` files must keep their published names and sit together.
Each model prefixes what it embeds (`task: search result | query: ` and `title: none | text: `),
and 512/256 token caps are shared, so the chat chunking means the same thing under either.

For `gemma` on CPU, indexing and queries both use the same ONNX file, enable prepacking,
and set `session.disable_quant_qdq=1` so ONNX Runtime can fold constant dequantizations
when loading the session. This trades startup work for faster repeated calls.

### Optional Gather-first patch for EmbeddingGemma 300M INT8

The [tested export](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/tree/5090578d9565bb06545b4552f76e6bc2c93e4a66)
dequantizes the entire 262144 × 768 token table before `Gather`. That produces a
768 MiB FP32 table. [The patch](tools/gemma_gather_first.py) gathers INT8 rows using
`input_ids` first, then converts just those rows to FP32. A 12-token input needs
36 KiB for that output. Padding tokens are included. The reorder is valid because
the table shares a single scale and zero point.

Run once after the model download, between indexing jobs. Python 3.11+ and the
`onnx` package are needed only for patching. On Windows in PowerShell:

```powershell
python -m pip install onnx==1.23.2
$model = "$env:LOCALAPPDATA\memfind\embeddinggemma-300m-int8\model_quantized.onnx"
python tools/gemma_gather_first.py $model
```

The script checks SHA-256 for the original graph and external weights, verifies
the new graph and replaces only the `.onnx` file. It keeps the original alongside
it as `.original-172efde319fe`. Repeating the command is safe. Unknown exports
are rejected. To undo, run `python tools/gemma_gather_first.py $model --restore`.

New sessions use the changed file. Already loaded sessions keep their previous
graph. To build a fresh chat index with the same graph used for search, run
`memfind index --chats-only --model gemma --rebuild` after patching. Run
`python tests/smoke.py` after a Release build to exercise the full model in ONNX
Runtime. The standard ONNX checker alone cannot validate the original export's
`SimplifiedLayerNormalization` operator.

### `--model gemma,gemma2`

Each leg is searched separately and the rankings are fused with RRF,
`sum over legs of 1 / (60 + rank)`, taking 3k from each leg and cutting to k. The models' cosines
are on different scales (gemma2's sit far higher), so nothing but the ranks is comparable. A leg with no index on disk prints
one line to stderr and is skipped; with no legs left the query exits 1.

### `--gpu`

`index --gpu` tries CUDA auto-detection on Windows and reports CPU fallback elsewhere. The package is `Microsoft.ML.OnnxRuntime.Gpu`,
which includes a 187 MiB `onnxruntime_providers_cuda.dll` on Windows x64.

cuDNN 9 ships separately from that package and a missing one surfaces as `NOT_IMPLEMENTED` on the
first `Run`, too late to fall back — so both directories are located up front and put on `PATH`,
and the provider is only appended when they are found. Searched, in order: `%MEMFIND_CUDNN%` /
`%MEMFIND_CUDA%`, then `%LOCALAPPDATA%\memfind\cudnn` and `C:\Tools` for `cudnn64_9.dll`, then
`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA` for `cudart64_13.dll`. Not found prints
`cuda unavailable (...), using cpu`. cuDNN comes from
<https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/> — take the
`_cuda13` archive, since ORT 1.32's provider imports `cublas64_13.dll`, and only its `bin\*.dll`
are needed.

When `--gpu` cannot load CUDA, `index` prints a `WARNING:` line that names every missing library
(`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`, `cufft64_12.dll`, `cudnn64_9.dll`) and the
folders it searched, then embeds on the CPU. On CUDA a batch holds 16 sequences, not 64. At 64, an 8 GB
card ran out of device memory with gemma2 and fell to 16.5 passages/s; at 16 it ran at 69/s.
`MEMFIND_BATCH` overrides both. `memfind serve --model <key> --gpu` holds a query session on CUDA;
`context-hook --gpu` starts its host that way.

Measured here (RTX 5060, cuDNN 9.26, 256-token chunks, batch 64): gemma int8 13.2 items/s on CPU
vs 182.5 on CUDA. The gemma memory index takes 29.9 s on CPU and 4.7 s on
GPU. Queries are ~40 ms, so search has no `--gpu`.

## Prompt context hook (Claude Code and Codex)

`memfind context-hook` is the `UserPromptSubmit` hook for both Claude Code and
Codex. It reads the hook event on stdin, searches the existing memory and chat
indexes in-process and writes one JSON object,
`{"hookSpecificOutput":{"hookEventName":"UserPromptSubmit","additionalContext":...}}`.
It uses the `--model` value given on its command line (`gemma`, `gemma2` or a
comma list, whose rankings it fuses with RRF) and defaults to `gemma`.

`additionalContext` is one header line, then one line per hit: memories first,
then chat transcripts, at most `-k` (default 3) of each after the filters below.

```text
  0.81  memory  some_memory.md  Title - description
  0.90  memory  /home/me/.codex/memories/MEMORY.md:12  Heading - passage, whitespace collapsed, 160 chars...
  0.79  chat    /home/me/.claude/projects/p/session.jsonl:628  2026-10-22 assistant [/project] - text, 160 chars...
```

The number is the gate similarity (a model cosine, never the RRF score). Store
memories print their description whole; Codex memory passages and chat, agent,
codex and codex-agent messages are collapsed to one line and cut at 160 characters.
The hook skips prompts of fewer than three words, truncates the query to 2000
characters, and drops hits below the similarity floor, repeated texts and the
current session/transcript. The whole context is capped at 3000 characters; a
line that would exceed it is dropped. With nothing left it writes nothing.
Errors leave the prompt unchanged: no output, exit 0.

Both hosts allow a **ten-second timeout**. `--budget-ms N` (default 7000) is
counted from process start, so runtime startup is charged. When it runs out the
hook writes nothing and ends the process at once with exit code 0, without
waiting for a model load still inside ONNX Runtime. It never downloads or
indexes, and skips retrieval if any selected model file is missing/empty or a
selected model has neither a memory nor a chat index. Only already-built indexes
are searched; build the chat index separately to include transcripts.

The similarity floor is per model, on that model's cosine: gemma 0.38 (an initial
local probe setting), gemma2 0.74 (its null p99.5); neither is a calibrated
confidence probability. With a model list a hit
passes when at least one of its legs clears its own model's floor, and its similarity
is the highest cosine among the legs that do. Memories keep their search-score order
(RRF when fused, cosine for a single model). The hook retrieves 64 candidates per
source, so this orders that candidate subset, not the whole corpus. Ordinary CLI
search keeps its existing ordering.

Chats and subagent chats get a small additive freshness bonus by default:
`rank = RRF + boost / sqrt(1 + 3 * age_days / half_life)`.
`--recency-boost <score>` is in RRF score units (default 0.001; 0 disables it).
`--recency-half-life <days>` is the age at which the bonus has halved (default 21,
must be greater than 0). With these defaults the bonus is 0.001 when fresh,
about 0.000707 after 7 days, and 0.0005 after 21 days. It has a gradual power-law
tail. Single-model chat hooks use `1 / (60 + retrieval_rank)` as their RRF base,
with ranks assigned before gating. The relevance gate always runs before the bonus.
Future dates are clamped to age zero; missing or invalid dates get no bonus.
To disable it: `memfind context-hook --recency-boost 0`.

Chat fragments use the original message timestamp; tool calls/results are excluded.
All memory sources, including Codex memory passages, stay free of decay regardless
of their file modification time. These options affect the context hook only;
ordinary CLI search keeps its existing ordering.

Publish and install the native executable, then merge this entry into your
Codex home's `hooks.json` (`$CODEX_HOME` or `~/.codex`), or for Claude Code into the
`hooks` of `~/.claude/settings.json` (same shape). Use an absolute executable
path; [hooks/hooks.example.json](hooks/hooks.example.json) is the same example:

```json
{
  "hooks": {
    "UserPromptSubmit": [{
      "hooks": [{
        "type": "command",
        "command": "/usr/local/bin/memfind context-hook --store /path/to/memory --model gemma",
        "timeout": 10,
        "additionalContextLimit": 3000
      }]
    }]
  }
}
```

On Windows use `commandWindows` with the native executable path quoted as needed.
Review and trust the hook in Codex `/hooks` or the app's Hooks settings, then
start a new chat. Codex skips untrusted hook definitions. Local command hooks
require local orchestration; see the [official hooks documentation](https://learn.chatgpt.com/docs/hooks).
Prepare indexes separately with `memfind index` (or start with
`memfind index --memory-only` for curated memory).

Hook checks: `dotnet run -c Release --project tests/HookContracts/HookContracts.csproj`
(native contract checks and a real worker that runs out its budget; no Python).

## Claude SessionStart hook

`~/.claude/settings.json` runs the index on every session start, async so it never blocks:

```json
{ "type": "command", "command": "C:\\Users\\dkushnir\\bin\\memfind\\memfind.exe",
  "args": ["index"], "async": true, "timeout": 300 }
```

## Index writer lock

`index` exclusively opens `.memfind/index.lock` without waiting. A second
indexer for the same store prints `memfind: another index is running, skipping`
and exits 0. Filesystem aliases share the same lock, while independent stores
can index concurrently, including a staging store for a long first build.
The lock file stays in place after release. Older binaries used a global named
mutex; stop any old indexer before indexing the same store with this version.
