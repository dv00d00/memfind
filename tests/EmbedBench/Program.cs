using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using EmbedBench;
using MemFind.Search;
using MemFind.Search.Llama;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

// embedbench run <prompts.json> <model.gguf> <outdir> <rounds> <arm:threads>...
// embedbench child <arm:threads> <prompts.json> <model.gguf> <result.txt>
// embedbench vectors <prompts.json> <model.gguf> <llama threads>
// Arms: llama, llama-eos, ort (Embedder.Load as shipped), ort-folded (same plus session.disable_quant_qdq=1).
// Never prints prompt text.
CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
return args[0] switch
{
    "run" => Bench.Run(args[1], args[2], args[3], int.Parse(args[4]), args[5..]),
    "child" => Bench.Child(args[1], args[2], args[3], args[4]),
    "vectors" => Bench.Vectors(args[1], args[2], int.Parse(args[3])),
    _ => 2,
};

namespace EmbedBench
{
    internal interface IArm : IDisposable
    {
        int[] Tokenize(string text);
        float[] Embed(int[] ids);
        float[] EmbedQuery(string query);
    }

    internal sealed class LlamaArm(LlamaEmbedder embedder) : IArm
    {
        public int[] Tokenize(string text) => embedder.Tokenize(text);

        public float[] Embed(int[] ids) => embedder.Embed(ids);

        public float[] EmbedQuery(string query) => embedder.EmbedQuery(query);

        public void Dispose() => embedder.Dispose();
    }

    internal sealed class ShippedArm(Embedder embedder) : IArm
    {
        public int[] Tokenize(string text) => embedder.Encode(text, embedder.Spec.MaxTokens);

        public float[] Embed(int[] ids)
        {
            var vector = new float[embedder.Dim];
            embedder.EmbedMany([ids], vector);
            return vector;
        }

        public float[] EmbedQuery(string query) => embedder.EmbedQuery(query);

        public void Dispose() => embedder.Dispose();
    }

    /// <summary>Embedder.Load's query session and tokenizer, plus session.disable_quant_qdq=1.</summary>
    internal sealed class FoldedArm : IArm
    {
        private readonly InferenceSession _session;
        private readonly ModelSpec _spec;
        private readonly SentencePieceTokenizer _tokenizer;

        public FoldedArm(ModelSpec spec, int threads)
        {
            _spec = spec;
            var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "memfind", spec.Name);
            using var options = new SessionOptions();
            options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
            options.IntraOpNumThreads = threads;
            options.InterOpNumThreads = 1;
            options.AddSessionConfigEntry("session.disable_prepacking", "1");
            options.AddSessionConfigEntry("session.disable_quant_qdq", "1");
            _session = new InferenceSession(Path.Combine(dir, spec.ModelFile), options);
            using var stream = File.OpenRead(Path.Combine(dir, spec.TokenizerFile));
            _tokenizer = SentencePieceTokenizer.Create(stream, true, spec.AddEos);
        }

        public int[] Tokenize(string text)
        {
            var ids = _tokenizer.EncodeToIds(text, _spec.MaxTokens, out _, out var consumed).ToArray();
            if (ids.Length == _spec.MaxTokens && consumed < text.Length)
            {
                ids[^1] = _spec.SepId;
            }

            return ids;
        }

        public float[] Embed(int[] ids)
        {
            var input = new long[ids.Length];
            var mask = new long[ids.Length];
            for (var i = 0; i < ids.Length; i++)
            {
                input[i] = ids[i];
                mask[i] = 1;
            }

            int[] dims = [1, ids.Length];
            using var results = _session.Run(
                [
                    NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(input, dims)),
                    NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(mask, dims)),
                ],
                [_spec.OutputName]
            );
            var vector = results.First().AsTensor<float>().ToArray();
            Bench.Normalize(vector);
            return vector;
        }

        public float[] EmbedQuery(string query) => Embed(Tokenize(_spec.QueryPrefix + query));

        public void Dispose() => _session.Dispose();
    }

    internal static class Bench
    {
        private static readonly int[] Lengths = [23, 256, 512];
        private const int FixedRepeats = 10;
        private static readonly ModelSpec Spec = ModelSpec.Gemma;

        private static string[] Prompts(string path) => JsonDocument.Parse(File.ReadAllText(path)).RootElement.EnumerateArray().Select(e => e.GetString()!).ToArray();

        private static IArm Open(string kind, int threads, string gguf) =>
            kind switch
            {
                "llama" => new LlamaArm(LlamaEmbedder.Load(Spec, gguf, threads, false)),
                "llama-eos" => new LlamaArm(LlamaEmbedder.Load(Spec, gguf, threads, true)),
                "ort" => Shipped(threads),
                "ort-folded" => new FoldedArm(Spec, threads),
                _ => throw new ArgumentException(kind),
            };

        private static ShippedArm Shipped(int threads)
        {
            Embedder.Threads = threads;
            return new ShippedArm(Embedder.Load(Spec, query: true));
        }

        public static void Normalize(float[] v)
        {
            double sum = 0;
            foreach (var x in v)
            {
                sum += (double)x * x;
            }

            var norm = Math.Sqrt(sum);
            for (var i = 0; i < v.Length; i++)
            {
                v[i] = (float)(v[i] / norm);
            }
        }

        private static int[] FixedIds(IArm arm, string text, int length)
        {
            var ids = arm.Tokenize(Spec.QueryPrefix + text);
            if (ids.Length < length)
            {
                throw new InvalidOperationException($"text has only {ids.Length} tokens");
            }

            ids = ids[..length];
            ids[^1] = Spec.SepId;
            return ids;
        }

        private static (double Private, double WorkingSet, double PeakWorkingSet) Memory()
        {
            using var process = Process.GetCurrentProcess();
            const double mib = 1 << 20;
            return (process.PrivateMemorySize64 / mib, process.WorkingSet64 / mib, process.PeakWorkingSet64 / mib);
        }

        public static int Child(string armSpec, string promptsPath, string gguf, string resultPath)
        {
            var parts = armSpec.Split(':');
            var prompts = Prompts(promptsPath);
            var text = string.Join(' ', prompts);
            var watch = Stopwatch.StartNew();
            using var arm = Open(parts[0], int.Parse(parts[1]), gguf);
            var loadMs = watch.Elapsed.TotalMilliseconds;
            var loaded = Memory();

            watch.Restart();
            arm.EmbedQuery("the first query after the model loads");
            var firstMs = watch.Elapsed.TotalMilliseconds;

            var fixedIds = Lengths.ToDictionary(n => n, n => FixedIds(arm, text, n));
            for (var i = 0; i < 3; i++)
            {
                foreach (var ids in fixedIds.Values)
                {
                    arm.Embed(ids);
                }

                arm.EmbedQuery($"warm up query number {i}");
            }

            var promptMs = new List<double>();
            foreach (var prompt in prompts)
            {
                watch.Restart();
                arm.EmbedQuery(prompt);
                promptMs.Add(watch.Elapsed.TotalMilliseconds);
            }

            var fixedMs = Lengths.ToDictionary(n => n, _ => new List<double>());
            for (var r = 0; r < FixedRepeats; r++)
            {
                foreach (var n in Lengths)
                {
                    watch.Restart();
                    arm.Embed(fixedIds[n]);
                    fixedMs[n].Add(watch.Elapsed.TotalMilliseconds);
                }
            }

            var after = Memory();
            var lines = new List<string>
            {
                $"load_ms {loadMs}",
                $"first_ms {firstMs}",
                $"prompt_ms {string.Join(' ', promptMs)}",
                $"private_loaded_mib {loaded.Private}",
                $"ws_loaded_mib {loaded.WorkingSet}",
                $"private_mib {after.Private}",
                $"ws_mib {after.WorkingSet}",
                $"peak_ws_mib {after.PeakWorkingSet}",
            };
            lines.AddRange(Lengths.Select(n => $"fixed{n}_ms {string.Join(' ', fixedMs[n])}"));
            File.WriteAllLines(resultPath, lines);
            return 0;
        }

        private static Dictionary<string, double[]> Parse(string path) =>
            File.ReadAllLines(path).Select(line => line.Split(' ')).ToDictionary(p => p[0], p => p[1..].Select(double.Parse).ToArray());

        private static double Percentile(IEnumerable<double> values, double p)
        {
            var sorted = values.Order().ToArray();
            return sorted[Math.Max(0, (int)Math.Ceiling(p * sorted.Length) - 1)];
        }

        public static int Run(string promptsPath, string gguf, string outDir, int rounds, string[] arms)
        {
            Directory.CreateDirectory(outDir);
            var results = arms.ToDictionary(a => a, _ => new List<Dictionary<string, double[]>>());
            for (var round = 0; round < rounds; round++)
            {
                // Rotate the order each round so no arm always runs first or last.
                foreach (var arm in arms.Skip(round % arms.Length).Concat(arms.Take(round % arms.Length)))
                {
                    var file = Path.Combine(outDir, $"{arm.Replace(':', '@')}-r{round}.txt");
                    using var child = Process.Start(new ProcessStartInfo(Environment.ProcessPath!, ["child", arm, promptsPath, gguf, file]))!;
                    child.WaitForExit();
                    if (child.ExitCode != 0)
                    {
                        throw new InvalidOperationException($"{arm} round {round} exited {child.ExitCode}");
                    }

                    results[arm].Add(Parse(file));
                    Console.Error.WriteLine($"round {round} {arm} done");
                }
            }

            var report = new StringBuilder();
            report.AppendLine($"rounds {rounds}; each child: load, 1 cold query, warm-up, 50 prompts once, then {FixedRepeats}x each fixed length");
            report.AppendLine();
            report.AppendLine("| arm | prompts n | p50 ms | p90 ms | 23 tok p50/p90 | 256 tok p50/p90 | 512 tok p50/p90 |");
            report.AppendLine("|---|---|---|---|---|---|---|");
            foreach (var arm in arms)
            {
                var all = results[arm];
                var prompts = all.SelectMany(r => r["prompt_ms"]).ToArray();
                report.Append($"| {arm} | {prompts.Length} | {Percentile(prompts, .5):F1} | {Percentile(prompts, .9):F1} |");
                foreach (var n in Lengths)
                {
                    var f = all.SelectMany(r => r[$"fixed{n}_ms"]).ToArray();
                    report.Append($" {Percentile(f, .5):F1} / {Percentile(f, .9):F1} (n {f.Length}) |");
                }

                report.AppendLine();
            }

            report.AppendLine();
            report.AppendLine("| arm | load ms (min-max) | first query ms | private MiB loaded | private MiB after | WS MiB after | peak WS MiB |");
            report.AppendLine("|---|---|---|---|---|---|---|");
            foreach (var arm in arms)
            {
                var all = results[arm];
                string Range(string key) => $"{all.Min(r => r[key][0]):F0}-{all.Max(r => r[key][0]):F0}";
                report.AppendLine(
                    $"| {arm} | {Range("load_ms")} | {Range("first_ms")} | {Range("private_loaded_mib")} | {Range("private_mib")} | {Range("ws_mib")} | {Range("peak_ws_mib")} |"
                );
            }

            Console.Write(report);
            File.WriteAllText(Path.Combine(outDir, "report.md"), report.ToString());
            return 0;
        }

        private static double Cosine(float[] a, float[] b)
        {
            double dot = 0,
                na = 0,
                nb = 0;
            for (var i = 0; i < a.Length; i++)
            {
                dot += (double)a[i] * b[i];
                na += (double)a[i] * a[i];
                nb += (double)b[i] * b[i];
            }

            return dot / Math.Sqrt(na * nb);
        }

        public static int Vectors(string promptsPath, string gguf, int threads)
        {
            CheckLayout();
            var prompts = Prompts(promptsPath);
            using var ort = (ShippedArm)Open("ort", 4, gguf);
            using var folded = Open("ort-folded", 4, gguf);
            using var llama = Open("llama", threads, gguf);
            using var llamaEos = Open("llama-eos", threads, gguf);

            var rows = new Dictionary<string, List<double>>();
            void Add(string key, double value) => (rows.TryGetValue(key, out var list) ? list : rows[key] = []).Add(value);
            var sameIds = 0;
            var ortTokens = new List<double>();
            foreach (var prompt in prompts)
            {
                var text = Spec.QueryPrefix + prompt;
                var ortIds = ort.Tokenize(text);
                var llamaIds = llama.Tokenize(text);
                ortTokens.Add(ortIds.Length);
                sameIds += ortIds.SequenceEqual(llamaIds) ? 1 : 0;

                var memfind = ort.EmbedQuery(prompt).ToArray();
                var memfindEos = ort.Embed([.. ortIds, 1]);
                Add("llama no EOS vs memfind ORT (no EOS)", Cosine(llama.EmbedQuery(prompt), memfind));
                Add("llama EOS vs memfind ORT (no EOS)", Cosine(llamaEos.EmbedQuery(prompt), memfind));
                Add("llama EOS vs ORT with EOS appended", Cosine(llamaEos.EmbedQuery(prompt), memfindEos));
                Add("llama on ORT's token ids vs memfind ORT", Cosine(llama.Embed(ortIds), memfind));
                Add("ORT folded vs memfind ORT", Cosine(folded.EmbedQuery(prompt), memfind));
            }

            Console.WriteLine($"prompts {prompts.Length}; ORT tokens with prefix p50 {Percentile(ortTokens, .5)} p90 {Percentile(ortTokens, .9)} max {ortTokens.Max()}");
            Console.WriteLine($"llama.cpp token ids equal to memfind's (no EOS): {sameIds}/{prompts.Length}");
            Console.WriteLine();
            Console.WriteLine("| pair | min | p10 | p50 | mean |");
            Console.WriteLine("|---|---|---|---|---|");
            foreach (var (key, values) in rows)
            {
                Console.WriteLine($"| {key} | {values.Min():F4} | {Percentile(values, .1):F4} | {Percentile(values, .5):F4} | {values.Average():F4} |");
            }

            return 0;
        }

        /// <summary>Reads b13095's defaults back through the declared structs; a shifted field shows here.</summary>
        private static void CheckLayout()
        {
            var m = LlamaNative.llama_model_default_params();
            var c = LlamaNative.llama_context_default_params();
            var ok =
                m is { NGpuLayers: -1, SplitMode: 1, LoadMode: -1, LazyMode: 1, MainGpu: 0, UseExtraBufts: 1, LoadMtp: 0, KvOverrides: 0 }
                && c
                    is {
                        NCtx: 512,
                        NBatch: 2048,
                        NUbatch: 512,
                        NSeqMax: 1,
                        NOutputsMaxPerSeq: 1,
                        CtxType: 0,
                        RopeScalingType: -1,
                        PoolingType: -1,
                        AttentionType: -1,
                        FlashAttnType: -1
                    }
                && c
                    is {
                        YarnExtFactor: -1f,
                        YarnAttnFactor: -1f,
                        YarnBetaFast: -1f,
                        YarnBetaSlow: -1f,
                        YarnOrigCtx: 0,
                        TypeK: 1,
                        TypeV: 1,
                        MoeCacheSize: 0,
                        MoeCacheCpuShare: 0f
                    }
                && c is { Embeddings: 0, OffloadKqv: 1, NoPerf: 1, OpOffload: 1, SwaFull: 1, KvUnified: 0, Samplers: 0, NSamplers: 0, CtxOther: 0 };
            Console.WriteLine($"struct layout check against b13095 defaults: {(ok ? "ok" : "MISMATCH")}");
        }
    }
}
