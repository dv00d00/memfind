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
