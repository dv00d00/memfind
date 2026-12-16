# memfind

Semantic search over a Markdown memory store, Codex memory, and local Claude Code and Codex transcripts.
One NativeAOT executable with an optional local process that keeps a query model loaded between prompts.
Embeddings run locally, and first use downloads the model weights.

## Run locally

The .NET CLI lives in `dotnet/`.
Open `memfind.slnx` in Rider to work on the .NET CLI and its contract tests.

Requires the .NET 11 SDK. On macOS the CPU ONNX Runtime package is selected automatically;
Windows and Linux retain the GPU package (CPU inference also works with it).
Intel macOS selects ONNX Runtime 1.23.2 because the newer packages no longer contain
`osx-x64` native binaries; Apple Silicon uses 1.32.0.

```sh
dotnet build -c Release
dotnet run --project dotnet -c Release --no-build -- index
dotnet run --project dotnet -c Release --no-build -- "what did we decide about deployment"
dotnet run --project dotnet -c Release --no-build -- stats --json
dotnet run --project tests/HookContracts -c Release --no-build
dotnet run --project tests/HookContracts -c Release --no-build -- --cli dotnet/bin/Release/net11.0/memfind.dll
# To test a native release, pass its executable path to --cli.
```

The CLI contracts use isolated Claude, Codex and memory fixtures. They cover search, show,
incremental updates, agent and source filtering, memory edits, title changes, full-text fusion and the resident host.
The CLI suite runs offline and requires Gemma in the local model cache.

Publish the native executable with `dotnet publish dotnet/memfind.csproj -c Release`.

## SQLite schema changes

The CLI embeds the schema scripts in `dotnet/Search/Sql/` and `dotnet/Usage/Sql/`. Each database checks SQLite's `user_version` and applies its scripts in one transaction. `hits.db` holds observed displays and opens, so upgrades preserve existing rows. `memfind.db` holds the search index, which the indexer can rebuild from its sources when its schema changes. Both upgrade paths refuse a newer schema version.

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
| `memfind backfill-hits [database]` | Replay recorded hook displays and successful reads from Claude and Codex into a local SQLite database |
| `memfind collection add <name> <folder>` | Register a folder of Markdown (`*.md`, recursive) as a document collection |
| `memfind collection remove <name>` / `list` | Drop a collection and its index / list them |
| `memfind <query words...> --docs` | Search every document collection (passages, with source URL and capture date) |
| `memfind <query words...> --collection <name>` | Search one collection |
| `memfind context-hook` | Claude Code / Codex UserPromptSubmit hook, JSON on stdin/stdout |
| `memfind configure-hook` | Save the Windows Rust hook profile beside the published CLI |
| `memfind serve` | Keep a model loaded for one store. `context-hook` starts a host on demand. Windows clients can also search chats over a separate named pipe. |
| `memfind --help` | Usage |

A store holds one embedding model, `gemma`, the default for `--model`. A comma list is rejected (exit 2).
Indexing with a model other than the store's drops every vector, so memories, chats and documents are embedded again.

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
| `--rebuild` | `index` | Re-read the selected transcripts and documents. With `--docs` or `--collection`, also recompute the selected document vectors. |
| `--docs` | `index`, queries | Index / search document collections only |
| `--collection <name>` | `index`, queries | Index / search that collection only |
| `--no-fts` | queries | Leave the full-text (BM25) leg out of the fusion: vectors only, as before |
| `--fts-weight <w>` | queries | RRF weight of the BM25 leg (default 0.25) |
| `--no-agents` | `index` | Skip subagent transcripts and sidechain messages (indexed by default; `--include-agents` is accepted and does nothing) |
| `--sources <list>` | `index`, `backfill-hits` | `claude`, `codex` or `claude,codex` (default both). For indexing, Codex includes its rollouts and memories; changing sources rebuilds the chat index and rewrites the memory index. For hit backfill, sources select which transcripts to replay. |
| `--model <name>` | `index`, queries, `stats` | `gemma` (the default and only model) |
| `--gpu` | `index` | Try the CUDA execution provider, fall back to CPU |
| `--threads N` | all | Intra-op and parse threads (default: half the cores; a search uses 4 intra-op) |
| `--offline` | all | Fail instead of downloading missing model files |
| `--budget-ms N` | `context-hook` | Give up silently N ms after process start (default 7000) |
| `--idle-minutes N` | `serve` | Exit after N minutes without a query (default 30) |

## Resident chat search on Windows

Start `memfind serve --offline` or let `context-hook` start it. In PowerShell 7.2 or later, run

```powershell
& .\tools\Search-MemFind.ps1 -Query 'How did we tune the ONNX graph?' -K 5 -Verbose
```

The script asks the CPU host for the selected store and returns the same fields as
`memfind --chats --offline --json -- <query>`. The `--` separator treats command names
and flags in the query as literal text. Use `-Store` to match `serve --store`.
If a single matching host cannot answer, the script runs `memfind.exe` from PATH once.
Use `-Exe` to choose the fallback binary or `-RequireHost` to disable fallback.

The chat pipe accepts one UTF-8 JSON line per connection, for example
`{"query":"ONNX","k":5}` followed by LF. The request limit is 16 KiB including LF.
`k` defaults to 5 and must be between 1 and 100. The reply contains `hits` or an `error` code.
Search includes BM25 with the host's fusion weight. The host selects the store at startup.
Separate active stores use separate processes. Both chat searches and hook requests reset
the idle timer.

## Full text and fusion

`index` also writes `<store>/.memfind/memfind.db` (SQLite, WAL). It holds an FTS5 index over the memories
(title, description and index hook, plus the whole note body, which the vectors never see) and the chat
chunks (whole text, not the 300-character preview). A query runs the model's cosine ranking and the BM25
ranking and fuses them with RRF (k = 60; the BM25 leg weighted by `--fts-weight`, default 0.25). An exact
identifier, item number or section number (`submissionAuthorityInd`, `75870`, `127A`) is then found even
when no vector ranks it. With full text, the score column is the fused score, and `--json` carries
`models` with an `fts` leg. `--no-fts` gives the old vector-only search. The prompt hook uses full text
only with `context-hook --fts`. There the BM25 leg only reorders hits; every hit still needs a model
cosine above its floor. Each full-text row is keyed by its memory or chat row and written in the same
transaction as the vector, so the two indexes always hold the same items.

The tokenizer is `unicode61 remove_diacritics 2`, without stemming. A query word with inner punctuation
(`MN.1.1`, `GK_COMMENTS`) becomes a phrase of its parts. Every term is quoted, so FTS5 syntax in a query
has no effect. Common English stopwords are dropped.

Run `memfind index` after upgrading to populate each selected corpus. Searches reuse those indexes across sessions.

## Document collections

```sh
memfind collection add medicare C:\Git\docs\medicare\official\md
memfind index --collection medicare --gpu
memfind submissionAuthorityInd --collection medicare -k 5          # vectors plus BM25
memfind how long must an assignment agreement be kept --docs --json
memfind show C:\Git\docs\medicare\official\md\law\act-c138-v2-health-insurance-act-1973.md:2391 -c 1
```

Files are split at Markdown headings. Each section is then packed into passages of at most 1,600 cleaned
characters; a section shorter than 300 characters runs on into the next. A table longer than one passage
is cut between rows (pipe tables at each row, HTML tables at `</tr>`). Every piece repeats the header
row(s). Each passage keeps its heading path and its 1-based line range. The text that is embedded,
indexed and returned has HTML tags, entities, Markdown escapes and `**` removed. The YAML front matter is
read: `title`, `publisher`, `source_url`, `captured`, `last_updated`, `source_page`, `source_file`,
`topic`. There is no cap on hits per file. The vector and BM25 legs each rank at least 60 candidates before
the fusion.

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
transaction. Reuse requires the same title, heading and passage text. To repair vectors from
an older build after a title change, run `memfind index --collection <name> --rebuild`.
Vectors are embedded afterwards in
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

With full text (the default) the score column is the fused score and the first line ends with the legs
that produced it, for example `[gemma #1 0.592 fts #1 7.310]`.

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

With full text a hit's `score` is the fused score and it carries `models`, one object per
contributing leg: `{model, score, rank}` — the model's cosine or the `fts` BM25 score, and the 1-based rank.
`stats` carries `models`, one object for the store's model: `{key, memories, memoryBytes,
memoryModel, chatItems, transcripts, chatModel, vecBytes}`, the same values as the top-level fields.

`line` is the 1-based line of the message's JSONL record in `file`; `uuid` is that record's
top-level `uuid`. A long message is split into chunks that share `line` and `uuid` and differ by
`chunk` (0-based).

## On disk

The store keeps its databases under `<store>/.memfind/`.

| File | Contents |
| --- | --- |
| `memfind.db` | Memory and chat vectors of the store's one model with their full-text rows, chat source anchors and checkpoints, document collections, passages and vectors, and the settings that name the model. SQLite uses WAL mode. |
| `hits.db` | Durable observations of displays and confirmed opens. Rebuilding the search index preserves the observations. |
| `index.lock` | Coordinates concurrent indexers for this store. |

The first command that opens a schema 3, 4 or 5 search database for writing upgrades it to schema 6 in one transaction, then compacts a schema 3 or 4 one. Gemma's vectors, the full text and the chat checkpoints are kept, so nothing is embedded again; vectors of other models are dropped. A transcript whose full text and vectors disagree is dropped and read again by the next `index`. Older databases are rebuilt by `index`; registered collections survive. The memory indexer can reuse legacy JSON vectors when the model, dimension and source text hash match. The chat indexer publishes vectors, full text, metadata and resume offsets together. Old chat sidecars can be retained for rollback.

Vectors are int8 BLOBs, one byte per dimension. SQLite Vector performs exact cosine search inside SQLite. Chat search scans `chat_prefix`, the first 256 bytes of each chat vector, for 200 candidates, then ranks them by the full vector. A store whose prefix rows do not match its chat rows uses the full scan. A collection filter applies before the top-k limit. Hits carry their original source anchors. In `stats --json`, `memoryBytes` and `vecBytes` count vector payload bytes. `dbBytes` is the main database file size. The legacy `metaBytes` and `stateBytes` fields are zero because SQLite now owns that storage.

## Models

| Key | Model | Dim | Files in the OS local application data directory under `memfind/<model>/` |
| --- | --- | --- | --- |
| `gemma` (default) | embeddinggemma-300m, int8 | 768 | `model_quantized.onnx`, `model_quantized.onnx_data`, `tokenizer.model` |

Downloaded from huggingface.co on first use; `show` never loads a model. gemma's weights are
external to the graph, so both `.onnx` files must keep their published names and sit together.
The model prefixes what it embeds (`task: search result | query: ` and `title: none | text: `),
with 512/256 token caps.

### CPU query host and optional Gather-first graph

On CPUs with AVX2 and FMA the host tries GemmaCpu first. Set `MEMFIND_QUERY_ENGINE=ort`
to use ONNX Runtime. Indexing still uses ONNX Runtime. The host keeps a copy of the
256-dimensional chat prefixes in memory. A change to the SQLite chat version makes the
host use SQL while it refreshes that copy in the background.

GemmaCpu accepts both the original model and the optional Gather-first layout.
In the [supported export](https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/tree/5090578d9565bb06545b4552f76e6bc2c93e4a66)
one scale and zero point apply to the entire token table. Gathering int8 rows first lets
ONNX Runtime dequantize just those rows. The default download stays unchanged.

To try this with Python 3.11+ between indexing jobs, stop the host and run

```powershell
python -m pip install onnx
$model = "$env:LOCALAPPDATA\memfind\embeddinggemma-300m-int8\model_quantized.onnx"
python tools/gemma_gather_first.py $model
# To undo the change
python tools/gemma_gather_first.py $model --restore
```

The tool checks the graph and external weight hashes, saves a backup next to the graph
and verifies the new graph before replacement. New sessions load the selected graph.

### `--gpu`

`index --gpu` tries CUDA auto-detection on Windows and reports CPU fallback elsewhere. Windows builds include the CUDA provider from `Microsoft.ML.OnnxRuntime.Gpu`.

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

## Historical hit data

`backfill-hits --store <memory directory>` reads the original transcripts, including subagents and archived Codex rollouts.
The default destination is `<store>/.memfind/hits.db`. An optional database path allows a separate trial.
Use `--sources claude` or `--sources codex` to import one provider. Replaying the same observations is idempotent.

Each `events` row identifies the provider, session, turn (when available), UTC time in .NET ticks, and action.
For `shown`, the ordered `hits` contain the paths and scores printed by the hook at the time. For `opened`,
the hit identifies a confirmed tool read. Both use the same `sources` table. Historical note types and
unrecorded scores remain NULL. The database stores source references and event metadata without chat text.

```sql
SELECT e.provider, e.action, count(DISTINCT e.id) AS events, count(*) AS hits
FROM events e JOIN hits h ON h.event_id = e.id
GROUP BY e.provider, e.action;
```

An open is evidence that the tool retrieved content. Shell commands must identify an individual source and
have a successful result. Compound commands with ambiguous output are skipped. To measure opens following
a display, match provider, session, known turn, source, and time order. For a particular chat passage,
also match the line anchor. A turn with no recorded display has unknown exposure.

## Prompt context hook (Claude Code and Codex)

`memfind context-hook` is the `UserPromptSubmit` hook for both Claude Code and
Codex. It reads the hook event on stdin and asks the resident host to search the
existing memory and chat indexes. On a cold start it starts the host and runs
the search locally. A successful match writes one JSON object,
`{"hookSpecificOutput":{"hookEventName":"UserPromptSubmit","additionalContext":...}}`.
It uses the `--model` value given on its command line, `gemma`, the default.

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

The similarity floor is on the model's cosine: gemma 0.38 (an initial local probe
setting), not a calibrated confidence probability. Memories keep their search-score order
(RRF when fused with full text, otherwise cosine). The hook retrieves 64 candidates per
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

### Windows x64 fast hook

The small Rust client sends the event directly to the resident host over a
same-user named pipe. When the host is absent, the client passes stdin to
`memfind context-hook`. The host still exits after 30 idle minutes by default.
A stalled host or an incomplete reply leaves the prompt unchanged.

From the repository root with the Rust MSVC toolchain installed, publish to a
writable directory and configure the hook as the user who will run it.

```powershell
dotnet publish dotnet/memfind.csproj -c Release -r win-x64 -o .\bin\memfind
cargo build --manifest-path rust/Cargo.toml --locked --release
Copy-Item .\rust\target\release\memfind-hook.exe .\bin\memfind\
.\bin\memfind\memfind.exe configure-hook --store "C:\path to\memory" --model gemma --threads 4
```

Use the absolute path to `memfind-hook.exe` as the hook command above with no
arguments. Keep both executables and `memfind-hook.bin` together. Each directory
holds one profile. Run `configure-hook` again after updating the CLI or model
files, switching users or changing hook options. A missing profile produces
no output. `MEMFIND_HOOK_HOST=off` or a custom `--fts-weight` routes requests
through the CLI.

Run the Windows integration tests against the published pair with
`dotnet run -c Release --project tests/HookContracts -- --cli .\bin\memfind\memfind.exe`.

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
