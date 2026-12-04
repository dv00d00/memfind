"""Compare two published memfind executables on one store. Times include process startup."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import subprocess
import time


def run(exe, args, stdin):
    start = time.perf_counter_ns()
    result = subprocess.run([exe, *args], input=stdin, capture_output=True, timeout=40, check=True)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    if not result.stdout.strip():
        raise RuntimeError(f"{exe} returned no results for {args}")
    return elapsed_ms, sha256(result.stdout).digest()


def benchmark(a):
    # Each query gets equal runs with either binary first.
    prompts = ["what did we decide about deployment", "memfind ranking and retrieval"]
    modes = {"hook": ["context-hook"], "memories": ["--memories", "--json"],
             "chats": ["--chats", "--json"], "combined": ["--json"]}
    if a.collection:
        modes["documents"] = ["--collection", a.collection, "--json"]
    cases = {}
    for mode, flags in modes.items():
        for i, query in enumerate(prompts):
            args = [*flags, "--store", a.store, "--offline", "--threads", "4"]
            stdin = None
            if mode == "hook":
                stdin = json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": query,
                                    "session_id": "retrieval-benchmark"}).encode()
            else:
                args.append(query)
            cases[mode, i] = args, stdin

    bins = (a.baseline, a.candidate)
    samples = {mode: ([], []) for mode in modes}
    for r in range(-1, a.rounds):  # warm up both executables before retaining times
        for (mode, i), (args, stdin) in cases.items():
            results = {}
            for which in ((0, 1) if (r + i) % 2 == 0 else (1, 0)):
                results[which] = run(bins[which], args, stdin)
            if results[0][1] != results[1][1]:
                raise ValueError(f"retrieval output differs: mode={mode}, query={prompts[i]!r}, round={r}")
            if r >= 0:
                for which in (0, 1):
                    samples[mode][which].append(results[which][0])
    for mode, (old, new) in samples.items():
        def p95(times):
            return sorted(times)[math.ceil(.95 * len(times)) - 1]
        print(f"{mode:10} n={len(old):3}  median {statistics.median(old):7.1f} -> {statistics.median(new):7.1f} ms"
              f"  p95 {p95(old):7.1f} -> {p95(new):7.1f} ms"
              f"  median paired delta {statistics.median(after - before for before, after in zip(old, new)):+.1f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--store", required=True)
    parser.add_argument("--collection")
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    if args.rounds <= 0 or args.rounds % 2:
        parser.error("--rounds must be a positive even number for balanced execution order")
    benchmark(args)
