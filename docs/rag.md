# memfind as the retrieval half of RAG

Status 2026-12-02: merged into `main` and installed to `~\bin\memfind`. bge is removed; see the 2026-12-02
section below. The live store has `memfind.db` (98 MB, memories and chats full text). The Claude and Codex
hooks pass `--model gemma`.

## What changed

- **Document collections.** `memfind collection add <name> <folder>` registers a folder of `*.md` files,
  read recursively. A file is split at its headings and packed into passages of at most 1,600
  characters. A longer table is cut between rows, and each piece repeats the header row. Every hit
  carries `collection`, the heading path, the line range, `source_url` and `captured` from the front
  matter, in columns and in `--json`. Re-indexing works per file; unchanged passage text keeps its
  vectors. A plain `memfind index` (SessionStart) refreshes the text but embeds no documents.
- **Full text.** SQLite FTS5 with BM25 covers passages, memories (including note bodies) and chat
  chunks. RRF (k = 60) fuses it with the vector legs; the BM25 leg's default weight is now 0.25, and the
  document numbers on this page were measured at weight 1. Each document leg ranks at least 60
  candidates. **The CLI default changed:** BM25 is on, so the score column is RRF, and `models` appears in
  single-model `--json`. `--no-fts` gives the old output.
- **Models.** `--model gemma2` (EmbeddingGemma 2); `--model a,b` fuses any set. `--docs` without `--model`
  uses every model the collection has vectors for. `memfind serve --model <key> [--gpu]` hosts any Gemma
  model.
- **GPU.** CUDA batches hold 16 sequences: at 64, the 8 GB card overflowed and fell from 69 to 16.5
  passages/s. A failed `--gpu` prints `WARNING:` with every missing DLL, then indexes on the CPU, much
  more slowly.
- **Hook:** SQLite vector search by default. On 2026-11-26, with `bge` + `gemma`, 256 of 256
  replayed outputs were byte-identical to the baseline exe. `context-hook --fts` adds the BM25 leg as a
  reordering only; every hit still needs its model cosine above the floor.

Usage: README, "Document collections". In short:

```
memfind collection add medicare <folder>
memfind index --collection medicare --model gemma,gemma2 --gpu
memfind <query> --collection medicare
```

## Storage

Schema v3 stores normalized float32 memory, chat and document vectors in the store's `.memfind/memfind.db`.
SQLite Vector performs exact cosine search, and SQLite FTS5 supplies BM25. Chat rows carry the transcript anchor
and reference their source checkpoint. A transaction publishes a model's updated vectors, anchors and checkpoints together.

The FTS tokenizer is `unicode61 remove_diacritics 2`. With BM25 alone, a correct passage reached the top 10
for 8 of the 10 queries; with porter for 7; with trigram for 6, at 6.6 times the index size.

Run `memfind index` to upgrade an existing store. The v2 migration preserves registered collections and document vectors.
Memory vectors with matching hashes are reusable. Rebuilding chat vectors from source gives each embedding a verified anchor.
To switch models, build the new model with `memfind index --model gemma2 --gpu`, then change the hook's model once the build completes.

## The model decision

**EmbeddingGemma 2** is `google/embeddinggemma-2`, Apache-2.0, not gated, released on 6 October 2026. The
27–28 October commits added the technical report (arXiv 2610.37364) and corrected scores. Text path
270M parameters (744M in total), 768 dimensions (MRL 512/256/128), 8,192 tokens. Google publishes no ONNX
or GGUF build.

memfind pins the onnx-community int8 build, approved by the owner and checked by SHA-256 on download:

- `onnx-community/embeddinggemma-2-ONNX` @ `daa72c51243991dfcaf9f9137d2c573d8f7790c0`
  - `onnx/model_quantized.onnx`: `d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953`
  - `onnx/model_quantized.onnx_data`: `278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b`
- `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`
  - `tokenizer.model`: `e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03`

The image, video and audio inputs are fed empty. With EOS appended, the token ids equal those of the
owner's GGUF Q8 under llama.cpp on 10 of 10 strings, and the vectors agree at cosine 0.9999 (0.95
without EOS). The ten-query ranks were identical with GGUF query vectors, so the two builds can be mixed.

**Decision of 2026-11-26.** The bge parts are superseded by the 2026-12-02 section.

- **Documents:** index bge and gemma2 and search with both plus FTS. That is the best arm below.
- **Hook:** keep bge + gemma. Without the gate, `bge,gemma2`+FTS against `both`+FTS on the memory replay
  is 0.375 against 0.368, within noise, and switching costs re-embedding the chats.
- **gemma2 floor:** 0.74, its null p99.5 (memories 0.744, chats 0.733), because its cosines sit high.
- **Query embedding** stays on a CPU host. A CUDA host saves about 0.25 s a prompt but holds about 0.95 GB
  of the shared 8 GB card for as long as it runs (gemma: 1.9 GB). `context-hook --gpu` turns it on.

### 2026-12-02

- bge is removed. The default model is gemma (EmbeddingGemma 300m); the default full-text weight is 0.25.
- 256 labelled prompts, memories only, nDCG@10: gemma vectors 0.350; bge + gemma vectors 0.312 (−0.038,
  95% CI [−0.060, −0.014]); bge vectors 0.238; gemma + full text at weight 0.25 / 0.5 / 1 / 2 =
  0.357 / 0.347 / 0.332 / 0.310; gemma2 vectors 0.315 on a copy of the memories (−0.034 [−0.060, −0.006]
  against gemma 0.349).
- Hook p50, warm: 512 ms with gemma against 759 ms with bge + gemma.
- Document collections now default to gemma. The "bge and gemma2" document arm in the table below can no
  longer be reproduced.

## Numbers

Ten queries: the rank of the first correct passage for q1–q10, then how many at rank 1 / in the top 3 /
in the top 10, then MRR@10.

| Run | q1–q10 | 1/3/10 | MRR |
| --- | --- | --- | --- |
| Before: workaround index, bge, 148 files | – – 2 – – 8 – 1 2 8 | 1/3/5 | 0.225 |
| After: bge,gemma2+FTS, final build, 3,177 files, 40,697 passages | 1 7 1 – – 7 – 1 2 7 | 3/4/7 | 0.393 |
| After, same corpus: bge+FTS / gemma2+FTS / gemma2 vectors only / BM25 only | | 2/4/5, 2/4/6, 1/3/6, 2/3/5 | |

- The corpus grew 21-fold between the before and after runs.
- One of four runs of the winning arm scored 3/3/7; the cause is not found.
- q2 (`75870`) is missed by BM25 alone too: short incentive-table passages outrank the item row.
- A CLI query takes about 0.8 s cold.
- SEARCH-OPTIONS.md, on its first 34 documents: own FTS 6/10, own bge hybrid 6/9 (top 3 / top 10).

Memory replay: 256 prompts, nDCG@10. Baseline `both` 0.344. New `both`+FTS 0.368 (+0.024, CI
[+0.005, +0.043]). `bge,gemma2`+FTS 0.375 (+0.031, CI [+0.009, +0.055]). Through the hook, memory
hit@3 was 0.379 for the baseline and 0.398 with `--fts`. `--fts` changed 242 of 256 outputs, chat order
included, and chats cannot be judged.

Hook p50, warm / cold:

| Hook | Warm | Cold |
| --- | --- | --- |
| baseline | 629 ms | 1,103 ms |
| new | 578 ms | 1,091 ms |
| new `--fts` | 662 ms | 1,162 ms |

- The BM25 leg costs about 120 ms on prompts of 40 words or more.
- One query in process, cold: bge 158 ms, gemma 719 ms, gemma2 707 ms.
- gemma2 host, CPU against CUDA: hook p50 538–608 ms against 329–336 ms. The CUDA host's pipe is ready
  after 1.14 s, and its first call takes 597 ms, served by the host.
- llama-server on the GPU: 34 ms a query over HTTP.

Indexing on the RTX 5060 (CUDA 13.2, cuDNN 9.26):

| Job | bge | gemma | gemma2 |
| --- | --- | --- | --- |
| Chats, 96.4k chunks | 996 s | 391 s | 579 s |
| Memories, 758 items | 22.5 s | 20.5 s | 19.0 s |
| Medicare, 40.7k passages | 573 s | 143/s, measured on 20.6k | 381 s |

The gold set and the scripts are in `tests\rag\`.

## Not done

- Chat ranking: only 2 prompts have labels.
- The replay recovered 256 of 325 prompts and runs against today's store.
- Gold caveats: q7 and q9 are judged per file, q8 by a regex.
- Documents are not in the hook.
- Not built: a client for llama-server (costed only), EmbeddingGemma 2 at 512 or 256 dimensions, and its
  8K context (memfind caps at 512 tokens).
- The bge and gemma floors (0.70 and 0.38) are unchanged. On this prompt set their p99.5 is 0.716 and 0.490.
