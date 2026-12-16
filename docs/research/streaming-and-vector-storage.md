# Memfind retrieval and vector storage measurements

Measured on 4 December 2026 on Windows x64, AMD Threadripper PRO 5955WX. The code baseline is `c8dc507`. All runs used scratch stores or read-only copies. Model inference, FTS, metadata resolution and startup are included only in the end-to-end table.

## Streaming transcript ingestion

The C# harness calls `TranscriptIndexing.ParseFile` with the full-text indexing arguments. The private manifest contained 39 plain Claude transcripts and 37 zstd Codex transcripts. Both implementations consumed 85,432,402 logical bytes, counted 27,597 physical lines and emitted 3,226 chunks. SHA-256 matched across every emitted field including full text, anchor, session, role and timestamp, plus counts and resume offsets. The hash includes machine-specific paths. The benchmark does not measure inference, disk-cold reads or whole-store indexing.

| Warm pass, eight alternating pairs | Baseline | Streaming |
|---|---:|---:|
| Median elapsed | 608.8 ms | 515.3 ms |
| Managed bytes allocated | 483.3 MB | 191.3 MB |
| Logical throughput | 134 MiB/s | 158 MiB/s |

Use the same Release-built runner and manifest on both revisions. The runner warms the files, fingerprints them, then measures a fresh parse without hashing. Elapsed times varied across runs. Allocation totals were consistent.

```powershell
dotnet tests/HookContracts/bin/Release/net10.0/MemFind.HookContracts.dll --bench-transcripts <manifest-file>
```

## End-to-end CLI comparison

Windows x64 NativeAOT executables, two fixed prompts, eight order-balanced rounds, 16 measured pairs per mode. All 80 measured stdout pairs matched byte for byte. The comparison used the existing frozen benchmark store. Its historical chat sidecar counts disagree, so this comparison establishes identical behavior on that snapshot and measures latency. It cannot establish relevance. The isolated functional suite separately builds and searches freshly indexed data.

| Mode | Baseline median | Candidate median | Baseline p95 | Candidate p95 |
|---|---:|---:|---:|---:|
| Prompt hook | 322.2 ms | 325.0 ms | 421.9 ms | 456.1 ms |
| Memories | 687.2 ms | 678.6 ms | 735.5 ms | 722.5 ms |
| Chats | 816.2 ms | 767.2 ms | 893.4 ms | 820.2 ms |
| Combined | 804.7 ms | 781.5 ms | 909.5 ms | 836.1 ms |
| Documents | 690.4 ms | 691.9 ms | 766.4 ms | 757.6 ms |

## Database-side vector search

The input was a hash-verified scratch copy of the saved Gemma vector file, 57,264 rows by 768 float32 values. Row alignment with text is unnecessary for comparing vector scores. Each path ranked the same vectors for six saved-vector probes at k=64. Measurements used pre-opened warm connections and files. Twenty timed observations per path were rotated with controls. Median/p95 values from different runs include normal host variation. SQLite mmap was set to 1 GiB for the named mmap paths. SQLite was 3.53.3 for the common driver.

| Method | Median | p95 |
|---|---:|---:|
| Existing mmap + .NET SIMD dot, initial comparison | 7.4 ms | 8.6 ms |
| sqlite-vec v0.1.9 vec0 cosine, default database mmap disabled | 69.7 ms | 82.2 ms |
| sqlite-vec v0.1.9 vec0 cosine, database mmap enabled | 39.7 ms | 45.1 ms |
| SQLite project Vec1 v0.8 flat cosine, SQLite mmap | 52.4 ms | 59.9 ms |
| SQLite AI sqlite-vector 1.2.0, ordinary BLOBs, normalized cosine top-k | 23.7 ms | 24.3 ms |
| SQLite AI sqlite-vector 1.2.0, streaming with model filter | 31.5 ms | 32.5 ms |
| SQLite AI sqlite-vector 1.2.0, full cosine top-k | 25.0 ms | 25.8 ms |
| SQLitePCLRaw registered .NET SIMD dot, SQL sort/limit, database mmap | 31.7 ms | 33.3 ms |
| Native SIMD unit-dot scalar, SQL sort/limit, database mmap | 23.9 ms | 25.0 ms |
| Native SIMD top-k per 256-vector block, SQL merge, database mmap | 17.7 ms | 21.6 ms |

The raw vectors occupied 175.9 MB, the experimental block database 176.4 MB, the vec0 database 178.1 MB and the ordinary per-vector BLOB database 190.9 MB, excluding independently stored text. Memfind normalizes embeddings and queries, so their dot product is cosine similarity. The managed scalar matched the canonical score bits and row IDs at all 384 positions. The experimental native kernels matched canonical top-k membership on these six queries. The largest score difference was 1.79e-7. Vec0 exchanged one genuinely tied cutoff ID in four of six queries. Specify tie behavior before comparing hooks or replaying rankings.

The block prototype depends on a custom Windows AVX2/FMA build and its own update policy. The managed scalar has no extra native sidecar. Neither is installed. Production selection also depends on filtered retrieval, checkpoint transactions, index updates, packaging and host startup.

The SQLite AI 1.2.0 Windows x64 release loaded with AVX2. It needed a one-time writable initialization of the extension schema in the scratch database, then reopened read-only. Filtered streaming matched all 384 canonical result positions. With extension-level global top-k, two probes substituted a tied cutoff ID. Filtering a global shortlist afterwards loses eligible results. Streaming lets SQL filter before the final limit, although the extension still scores the whole physical vector table. The driver must initialize schema before a read-only hook first opens it. [API](https://github.com/sqliteai/sqlite-vector/blob/1.2.0/API.md)

## Rebuild and history

A three-message synthetic fixture reproduced an interrupted chat append in the baseline. After a retry, four vectors remained alongside three metadata rows. The last metadata row referred to a different message from the vector at that position. The vector and metadata writer call sites are separate from the checkpoint save in `ChatIndex.Build`. Rebuild from original transcripts when alignment is unknown. Keep authoritative collection registrations and `hits.db` during any derived index rebuild.

## SQLite release and extension landscape

The release chronology checked on 4 December listed SQLite 3.54.1 (16 October) as the latest core release. The October 3.54.0 release brought planner and Windows mutex improvements. The 3.54 source distribution includes the SQLite project's own Vec1 v0.8 as a separately buildable extension. Our Windows harness loaded that extension into the SQLite 3.53.3 library already used for the comparison. The engine, shell and extensions have different version numbers. [SQLite chronology](https://sqlite.org/chronology.html) · [3.54.0 notes](https://sqlite.org/releaselog/3_54_0.html) · [3.54.1 notes](https://sqlite.org/releaselog/3_54_1.html) · [Vec1 build and release](https://sqlite.org/vec1.html)

| Project | Relevant choice for memfind |
|---|---|
| SQLite Vec1 | Exact float32 cosine search including packed flat storage, or trained IVF with optional quantization. SQL can fetch extra ANN candidates and rerank against the original vector. Its published benchmarks include a 768-dimensional cosine dataset. [Manual](https://sqlite.org/vec1doc.html) · [Upstream benchmarks](https://sqlite.org/vec1bench.html) |
| sqlite-vec | Independent extension. Stable v0.1.9 implements exact cosine search with a vec0 virtual table or scalar functions on ordinary tables. The latest tagged stable release fixes a delete bug involving text metadata. [KNN guide](https://alexgarcia.xyz/sqlite-vec/features/knn.html) · [v0.1.9 release](https://github.com/asg017/sqlite-vec/releases/tag/v0.1.9) |
| SQLite Vector by SQLite AI | An independent Apache-2.0 extension over ordinary BLOB columns. Offers SIMD full scans, streaming queries with filters, and separately built quantized scans. The upstream 1.2.0 release also includes correctness and memory-safety fixes. [Project](https://github.com/sqliteai/sqlite-vector) · [1.2.0 release](https://github.com/sqliteai/sqlite-vector/releases/tag/1.2.0) |
| Vectorlite | HNSW graph search as an extension. Upstream lists Linux x64, Windows x64 and macOS Arm64. An evaluation for memfind must cover recall, index updates and target architectures. [Project](https://github.com/1yefuwang1/vectorlite) |
| libSQL | Vector columns, cosine and a DiskANN graph index are engine features. Adopting it changes the SQLite implementation memfind distributes. [Turso documentation](https://docs.turso.tech/features/ai-and-embeddings) |

A bug reported against Vec1 v0.8 affected trained binary-quantized cosine search with a particular transform. The SQLite maintainer linked a fix on 18 October, after the 3.54.1 core release. Our exact float32 flat benchmark does not exercise this configuration. [SQLite bug and fix](https://sqlite.org/bugs/forumpost/689b4f8a7b)

## Trained Vec1 on saved chat embeddings

A separate scratch database used Vec1 v0.8 with 128 IVF buckets and full float32 vectors. Training used 16,384 sampled vectors. Thirty-six different saved vectors supplied the query set. Each query excluded its own row and reranked 65 candidates using the original embeddings. Training took 0.74 s, inserting took 0.61 s, and rebuilding took 0.94 s on this machine. The database occupied 188.3 MB.

| Buckets searched | Median | p95 | Exact top-10 IDs recovered | Worst query | Queries with all ten |
|---|---:|---:|---:|---:|---:|
| 7 of 128 | 6.6 ms | 9.6 ms | 88.6% | 3/10 | 26/36 |
| 32 of 128 | 15.0 ms | 20.2 ms | 99.2% | 8/10 | 34/36 |

Nineteen queries had equal scores at the cutoff. Crediting equally scoring replacements raises the first row to 89.4% and leaves the second row at 99.2%. These are warm same-corpus nearest-neighbor probes. Prompt embeddings, filtered document collections, and the hook's fusion and score thresholds need their own evaluation before applying this result to retrieval quality.

Upstream reports a separate trained test on 760,757 768-dimensional image embeddings using Vec1 v0.7. Probing 32 of 1,024 buckets and reranking 100 candidates gave 96.4% recall@10 and 1,579 queries/s on their hardware. This illustrates the range of the tuning parameters. [SQLite benchmark and test conditions](https://sqlite.org/vec1bench.html)

## Installed SQLite migration

The deployed Windows x64 NativeAOT CLI uses SQLite 3.54.1 and SQLite AI's sqlite-vector 1.2.0. All three corpora use exact database-side cosine search. On the live default Gemma model, rebuilding from 3,008 Claude and Codex transcripts produced 77,884 chat vectors in 375 s. A subsequent incremental pass added 30 chunks. The 1,145 existing memory vectors were reusable.

At verification, 77,914 chat vectors matched 77,914 FTS source anchors on file, line and chunk in both directions. Per-file vector counts matched each checkpoint. SQLite integrity and foreign key checks passed. Three real semantic search results resolved through the CLI to their original line and message identifier. The installed hook returned context after archiving the legacy sidecars. All pre-upgrade rows in the three durable observation tables survived.

For the end-to-end A/B, the legacy chat metadata and vector sidecars were reconstructed from the same 77,884-row SQLite snapshot used by the new CLI. Two prompts ran six times each in alternating order on Windows. Startup, model inference and exact chat-vector search were included. With `--chats --no-fts -k 5`, the median was 865.4 ms before and 870.9 ms after. All measured queries returned identical ordered top-five source IDs, payloads and displayed scores. Top-ten probes had identical membership, with tie-order changes and a maximum displayed score difference of 0.0001. These 12 pairs do not measure cold storage, interactive hook latency, FTS or general ranking quality.
