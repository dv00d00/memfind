# memfind-rs

Historical Rust query prototype for BGE int8 indexes. It supports `--chats`, `--all`, `-k`,
`--json`, `--store`, `--threads` and `--timings`. Current Gemma indexes require the .NET CLI in
[`../dotnet/`](../dotnet/). Exit codes: 0 ok, 1 missing or outdated index, 2 bad arguments.

## Build

```powershell
cargo build --release    # target\release\memfind-rs.exe
```

## Runtime files

- `onnxruntime.dll`: `%ORT_DYLIB_PATH%` if set, else `%USERPROFILE%\bin\memfind\onnxruntime.dll`
  (the one beside the installed C# memfind.exe).
- Model and vocab: `%LOCALAPPDATA%\memfind\bge-small-en-v1.5-int8\`, from a legacy BGE installation.
- On first use, ONNX Runtime's optimised graph is saved there as `model.optimized.onnx` with a
  `model.optimized.key`. It is rebuilt when the model file or the ONNX Runtime build changes.
  Delete both files to force a rebuild.

## Differences from the C# search

- One model session serves `--all`, loaded on a thread while the indexes open.
- The tokenizer follows the C# one only where that changes rankings (see `src/tokenizer.rs`).
- Hits with equal scores may come out in either order.
- A query that starts with `-` needs `--` before it.
