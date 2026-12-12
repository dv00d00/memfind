"""Move the EmbeddingGemma INT8 table lookup ahead of dequantization."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import onnx


ORIGINAL = "172efde319fe1542dc41f31be6154910b05b78f7a861c265c4600eec906bd6d8"
PATCHED = "61b87b83956d4915386f701222e231fe09aa7f5c90c0962e95c832567b0c8a40"
WEIGHTS = "705626e28e4c23c82ade34566b4197d97f534c12275fa406dfb71e9937d388c0"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rewrite(data):
    # The pinned graph has one scalar scale and zero point for the entire
    # table. A per-row or per-channel export would need a separate review.
    graph_model = onnx.load_model_from_string(data)
    graph = graph_model.graph
    nodes = {node.name: node for node in graph.node}
    dq = nodes["model.embed_tokens.weight_dequantized_node"]
    lookup = nodes["/model/embed_tokens/Gather"]
    old = dq.output[0]
    intermediate = "memfind_gathered_int8"
    lookup.input[0] = dq.input[0]
    dq.input[0] = intermediate
    dq.output[0] = lookup.output[0]
    lookup.output[0] = intermediate
    # Restore topological order and discard the old FP32 table's shape.
    temporary = onnx.NodeProto()
    temporary.CopyFrom(dq)
    dq.CopyFrom(lookup)
    lookup.CopyFrom(temporary)
    graph.value_info.remove(next(v for v in graph.value_info if v.name == old))
    result = graph_model.SerializeToString()
    if digest(result) != PATCHED:
        raise ValueError("Unexpected output graph. Original left intact.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Path to model_quantized.onnx")
    parser.add_argument("--restore", action="store_true", help="Restore the verified backup")
    args = parser.parse_args()
    path = args.model.resolve(strict=True)
    backup = path.with_name(path.name + ".original-" + ORIGINAL[:12])
    original = path.read_bytes()
    current = digest(original)
    if current not in (ORIGINAL, PATCHED):
        parser.error("Unknown ONNX graph. This patch only supports the pinned Gemma export.")
    if current == (ORIGINAL if args.restore else PATCHED):
        print("Already restored." if args.restore else "Already patched.")
        return
    if args.restore:
        result = backup.read_bytes()
        if digest(result) != ORIGINAL:
            parser.error("Backup checksum mismatch.")
    else:
        with path.with_name("model_quantized.onnx_data").open("rb") as weights:
            if hashlib.file_digest(weights, "sha256").hexdigest() != WEIGHTS:
                parser.error("External weights checksum mismatch.")
        result = rewrite(original)
        if not backup.exists():
            with backup.open("xb") as out:
                out.write(original)
        if digest(backup.read_bytes()) != ORIGINAL:
            parser.error("Existing backup checksum mismatch.")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        staged = Path(out.name)
        out.write(result)
    try:
        if path.read_bytes() != original:
            parser.error("Model changed while patching.")
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    print(f"{path}  SHA-256 {digest(result)}")


if __name__ == "__main__":
    main()
