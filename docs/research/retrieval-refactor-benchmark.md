# Retrieval before and after the project split

On 4 December 2026 the Windows x64 NativeAOT builds returned byte-identical output in all 120 measured pairs. The baseline was `a424b7c`. Both binaries used the same frozen store with 1,144 memory entries, 37,435 chat entries and a sample collection of 56 Markdown files containing 88 passages.

| Query mode | Median before / after (ms) | p95 before / after (ms) | Median paired change (ms) |
| --- | ---: | ---: | ---: |
| Prompt hook | 330.5 / 329.6 | 462.4 / 463.8 | −3.0 |
| Memories | 673.1 / 679.8 | 750.4 / 774.2 | +9.2 |
| Chats | 796.6 / 800.0 | 828.9 / 832.6 | +4.8 |
| Combined | 796.3 / 803.4 | 835.9 / 853.3 | +11.9 |
| Documents | 686.7 / 677.0 | 730.1 / 732.1 | +1.6 |

Each mode ran two fixed prompts over 12 rounds on the same machine, with four inference threads and offline mode. Elapsed time includes process startup. Both binaries warmed up on each prompt and alternated execution order. The last column is the median of the individual paired differences. The two prompts and small document collection limit what these timings say about other workloads or tail latency.

To repeat with two published binaries and a copy of an indexed store, run this from the repository root. Supply the name of a document collection in that store.

```sh
python tests/rag/bench_retrieval.py path/to/baseline path/to/candidate --store path/to/snapshot --collection sample --rounds 12
```
