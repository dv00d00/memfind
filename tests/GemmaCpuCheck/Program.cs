using System.Diagnostics;
using GemmaCpu;
using GemmaCpuCheck;

// check                      graph checks and weight value ranges
// verify [threads]           GemmaCpuEngine vs ONNX Runtime (query session options), per input
// verify-ref [count]         scalar reference vs ONNX Runtime (slow)
// selftest [dir]             the engine's guards, no ORT; writes tampered graphs and a weights copy to dir
// topology                   physical cores, L3 domains and the pinning plans
// bench <rounds> <this dll> <AOT exe of this tool> <out.json>
// report <out.json>
// arm <name>                 one bench child
// Prompts: GEMMA_PROMPTS (a JSON list of strings), else built-in synthetic sentences.
var command = args.Length > 0 ? args[0] : "check";
switch (command)
{
    case "check":
        Check();
        break;
    case "verify-ref":
        VerifyReference(args.Length > 1 ? int.Parse(args[1]) : 50);
        break;
    case "verify":
        return Verify(args.Length > 1 ? int.Parse(args[1]) : 8);
    case "selftest":
        return SelfTest.Run(args.Length > 1 ? args[1] : Path.Combine(Path.GetTempPath(), "gemma-selftest"));
    case "topology":
        Console.WriteLine("cores: " + string.Join(" ", Topology.Cores().Select(c => $"{c:X}")));
        Console.WriteLine("L3:    " + string.Join(" ", Topology.L3().Select(c => $"{c:X}")));
        Console.WriteLine("compact: " + string.Join(",", Topology.Plan(8, "compact")) + "  spread: " + string.Join(",", Topology.Plan(8, "spread")));
        break;
    case "bench":
        Harness.Parent(int.Parse(args[1]), args[2], args[3], args[4]);
        break;
    case "report":
        Harness.Report(System.Text.Json.JsonSerializer.Deserialize(File.ReadAllText(args[1]), HarnessJson.Default.ListArmResult)!);
        break;
    case "arm":
        Harness.Child(args[1]);
        break;
    default:
        Console.Error.WriteLine($"unknown command {command}");
        return 2;
}

return 0;

static void Check()
{
    var sw = Stopwatch.StartNew();
    using var m = GemmaModel.Load(Inputs.OnnxPath);
    Console.WriteLine($"loaded in {sw.Elapsed.TotalMilliseconds:F1} ms");
    foreach (var c in m.Checks)
    {
        Console.WriteLine("  " + c);
    }

    // The value range of every weight matrix: the int8 x int8 path needs to know whether -128 occurs.
    unsafe
    {
        var all = m.Layers.SelectMany(l => new[] { l.Q, l.K, l.V, l.O, l.Gate, l.Up, l.Down }).Append(m.Dense1).Append(m.Dense2);
        int lo = 127, hi = -128;
        long minus128 = 0, total = 0;
        foreach (var w in all)
        {
            long n = (long)w.K * w.N;
            for (long i = 0; i < n; i++)
            {
                int v = w.Data[i];
                lo = Math.Min(lo, v);
                hi = Math.Max(hi, v);
                minus128 += v == -128 ? 1 : 0;
            }

            total += n;
        }

        Console.WriteLine($"  matmul weights: {total:N0} values in [{lo}, {hi}], {minus128:N0} equal -128");
        Console.WriteLine($"  norm sample: input_layernorm[0][0..4] = {m.Layers[0].InputNorm[0]:F4} {m.Layers[0].InputNorm[1]:F4} {m.Layers[0].InputNorm[2]:F4} {m.Layers[0].InputNorm[3]:F4}");
    }
}

static List<(string Name, int[] Ids)> Cases()
{
    var cases = Inputs.Prompts().Select((ids, i) => ($"p{i:D2}", ids)).ToList();
    cases.AddRange(Inputs.FixedLengths.Select(n => ($"rand{n}", Inputs.RandomIds(n))));
    return cases;
}

static void VerifyReference(int count)
{
    using var m = GemmaModel.Load(Inputs.OnnxPath);
    var cases = Cases().Where(c => !c.Name.StartsWith('p') || int.Parse(c.Name[1..]) < count).ToList();
    using var shipped = new Oracle(Inputs.OnnxPath, 8, folded: false);
    var refs = new float[cases.Count][];
    var sw = Stopwatch.StartNew();
    Parallel.For(0, cases.Count, new ParallelOptions { MaxDegreeOfParallelism = 16 }, i => refs[i] = Reference.Embed(m, cases[i].Ids));
    Console.WriteLine($"reference: {sw.Elapsed.TotalSeconds:F1} s for {cases.Count} inputs");
    foreach (var (i, (name, ids)) in cases.Index())
    {
        var (cos, abs) = Inputs.Compare(refs[i], shipped.Run(ids));
        Console.WriteLine($"  {name,-8} tokens {ids.Length,3}: 1-cos {1 - cos:E2} maxabs {abs:E2}");
    }
}

static int Verify(int threads)
{
    using var e = GemmaCpuEngine.Open(Inputs.OnnxPath, threads);
    var path = FusedEngine.Int8 ? "int8" : FusedEngine.Int16 ? "int16" : "float";
    Console.WriteLine($"{GemmaCpuEngine.Version}: {path} path, {threads} threads, GEMMA_PIN {Workers.PinMode}; ORT query session (shipped options)");
    using var shipped = new Oracle(Inputs.OnnxPath, 8, folded: false);
    double worst = 0, maxAbs = 0;
    foreach (var (name, ids) in Cases())
    {
        var (cos, abs) = Inputs.Compare(e.Embed(ids), shipped.Run(ids));
        worst = Math.Max(worst, 1 - cos);
        maxAbs = Math.Max(maxAbs, abs);
        Console.WriteLine($"  {name,-8} tokens {ids.Length,3}: 1-cos {1 - cos:E2} maxabs {abs:E2}");
    }

    var pass = path != "float" || worst <= 1e-9;
    Console.WriteLine($"worst 1-cos {worst:E2}, max abs diff {maxAbs:E2}{(path == "float" ? pass ? ": PASS (<= 1e-9)" : ": FAIL (> 1e-9)" : "")}");
    return pass ? 0 : 1;
}
