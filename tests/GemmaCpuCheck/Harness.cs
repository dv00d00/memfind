using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using GemmaCpu;

namespace GemmaCpuCheck;

/// <summary>One arm's measurements from one child process.</summary>
internal sealed class ArmResult
{
    public string Arm { get; set; } = "";
    public double LoadMs { get; set; }
    public double FirstMs { get; set; }
    public List<double> Prompts { get; set; } = [];
    public Dictionary<string, List<double>> Fixed { get; set; } = [];
    public long PrivateBytes { get; set; }
    public long WorkingSet { get; set; }
    public long PeakWorkingSet { get; set; }
    public List<double> Warm { get; set; } = []; // latency of each synthetic 23-token query right after load
    public List<long> WarmJit { get; set; } = []; // methods the JIT had compiled after each of them
}

[JsonSerializable(typeof(ArmResult))]
[JsonSerializable(typeof(List<ArmResult>))]
internal sealed partial class HarnessJson : JsonSerializerContext;

/// <summary>
///     Milestone 6. The parent starts one child process per arm per round, rotating the arm order each round;
///     every child loads its model, warms up for at least two seconds, measures, reports memory and exits.
/// </summary>
internal static class Harness
{
    public const int Threads = 8;
    public static readonly int WarmQueries = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_WARM"), out var w) ? w : 400;
    private static readonly int[] FixedReps = [10, 5, 3];

    /// <summary>arm name: how to start it. ENGINE runs this binary (JIT dll or AOT exe), ORT arms run in the AOT exe.</summary>
    public static (string File, string Args, Dictionary<string, string> Env)[] Arms(string dll, string aot) =>
        [
            (aot, "arm baseline", new()),
            ("dotnet", $"\"{dll}\" arm engine-jit", new() { ["GEMMA_PIN"] = "compact" }),
            (aot, "arm engine-aot", new() { ["GEMMA_PIN"] = "compact" }),
            (aot, "arm engine-aot-i16", new() { ["GEMMA_PIN"] = "compact", ["GEMMA_INT16"] = "1" }),
            (aot, "arm ort-shipped", new()),
            (aot, "arm ort-folded", new()),
            (aot, "arm ort-folded-pinned", new()),
        ];

    public static void Parent(int rounds, string dll, string aot, string outPath)
    {
        Parent(rounds, Arms(dll, aot), outPath);
    }

    public static void Parent(int rounds, (string File, string Args, Dictionary<string, string> Env)[] arms, string outPath)
    {
        var results = new List<ArmResult>();
        var idsPath = Path.ChangeExtension(outPath, ".ids.json");
        File.WriteAllText(idsPath, JsonSerializer.Serialize(Inputs.Prompts(), PromptJson.Default.ListInt32Array));
        for (var round = 0; round < rounds; round++)
        {
            for (var i = 0; i < arms.Length; i++)
            {
                var (file, args, env) = arms[(i + round) % arms.Length];
                var psi = new ProcessStartInfo(file, args) { RedirectStandardOutput = true, UseShellExecute = false };
                psi.Environment["GEMMA_IDS"] = idsPath;
                foreach (var (k, v) in env)
                {
                    psi.Environment[k] = v;
                }

                var sw = Stopwatch.StartNew();
                using var p = Process.Start(psi)!;
                var output = p.StandardOutput.ReadToEnd();
                p.WaitForExit();
                var line = output.Split('\n').Last(l => l.StartsWith('{'));
                var r = JsonSerializer.Deserialize(line, HarnessJson.Default.ArmResult)!;
                results.Add(r);
                var p50 = r.Prompts.Count > 0 ? Bench.Percentile(r.Prompts, 0.5) : 0;
                Console.WriteLine(
                    $"round {round + 1} {r.Arm, -34} {sw.Elapsed.TotalSeconds, 5:F1} s  prompts p50 {p50, 7:F2} ms  load {r.LoadMs:F0} ms  first {r.FirstMs:F0} ms  private {r.PrivateBytes / 1e6:F0} MB  ws {r.WorkingSet / 1e6:F0} MB"
                );
            }
        }

        File.WriteAllText(outPath, JsonSerializer.Serialize(results, HarnessJson.Default.ListArmResult));
        Report(results);
    }

    public static void Report(List<ArmResult> results)
    {
        Console.WriteLine();
        Console.WriteLine($"{"arm", -34} {"input", -11} {"n", 4} {"p50 ms", 8} {"p90 ms", 8}");
        foreach (var arm in results.Select(r => r.Arm).Distinct())
        {
            var rs = results.Where(r => r.Arm == arm).ToList();
            var prompts = rs.SelectMany(r => r.Prompts).ToList();
            if (prompts.Count == 0)
            {
                continue;
            }

            Console.WriteLine($"{arm, -34} {"prompts", -11} {prompts.Count, 4} {Bench.Percentile(prompts, 0.5), 8:F2} {Bench.Percentile(prompts, 0.9), 8:F2}");
            foreach (var n in Inputs.FixedLengths)
            {
                var xs = rs.SelectMany(r => r.Fixed[n.ToString()]).ToList();
                Console.WriteLine($"{arm, -34} {n + " tokens", -11} {xs.Count, 4} {Bench.Percentile(xs, 0.5), 8:F2} {Bench.Percentile(xs, 0.9), 8:F2}");
            }
        }

        if (results.Any(r => r.Warm.Count > 20))
        {
            Console.WriteLine();
            Console.WriteLine(
                $"{"arm", -34} {"settled after", 14} {"ms spent", 9} {"JIT last grew", 14} {"q1 ms", 7} {"q2-10", 7} {"q11-30", 7} {"q31-100", 8} {"steady", 7}   (median over rounds)"
            );
            foreach (var arm in results.Select(r => r.Arm).Distinct())
            {
                var rs = results.Where(r => r.Arm == arm && r.Warm.Count > 20).ToList();
                if (rs.Count == 0)
                {
                    continue;
                }

                var settle = new List<double>();
                var spent = new List<double>();
                var jit = new List<double>();
                foreach (var r in rs)
                {
                    var w = r.Warm;
                    var steady = Bench.Percentile(w.Skip(w.Count - 100).ToList(), 0.5);
                    var q = 0;
                    while (q + 10 <= w.Count && Bench.Percentile(w.Skip(q).Take(10).ToList(), 0.5) > 1.05 * steady)
                    {
                        q++;
                    }

                    settle.Add(q);
                    spent.Add(w.Take(q).Sum());
                    var last = 0;
                    for (var i = 1; i < r.WarmJit.Count; i++)
                    {
                        if (r.WarmJit[i] > r.WarmJit[i - 1])
                        {
                            last = i;
                        }
                    }

                    jit.Add(last);
                }

                double Seg(int from, int to) => Bench.Percentile(rs.SelectMany(r => r.Warm.Skip(from).Take(to - from)).ToList(), 0.5);
                var steadyAll = Bench.Percentile(rs.SelectMany(r => r.Warm.Skip(r.Warm.Count - 100)).ToList(), 0.5);
                Console.WriteLine(
                    $"{arm, -34} {Bench.Percentile(settle, 0.5), 10:F0} qry {Bench.Percentile(spent, 0.5), 9:F0} {Bench.Percentile(jit, 0.5), 10:F0} qry {Seg(0, 1), 7:F1} {Seg(1, 10), 7:F1} {Seg(10, 30), 7:F1} {Seg(30, 100), 8:F1} {steadyAll, 7:F2}"
                );
            }
        }

        Console.WriteLine();
        Console.WriteLine($"{"arm", -34} {"load ms", 8} {"first ms", 9} {"private MB", 11} {"ws MB", 7} {"peak ws MB", 11}   (median over rounds)");
        foreach (var arm in results.Select(r => r.Arm).Distinct())
        {
            var rs = results.Where(r => r.Arm == arm).ToList();
            double Med(Func<ArmResult, double> f) => Bench.Percentile(rs.Select(f).ToList(), 0.5);
            Console.WriteLine(
                $"{arm, -34} {Med(r => r.LoadMs), 8:F0} {Med(r => r.FirstMs), 9:F0} {Med(r => r.PrivateBytes / 1e6), 11:F0} {Med(r => r.WorkingSet / 1e6), 7:F0} {Med(r => r.PeakWorkingSet / 1e6), 11:F0}"
            );
        }
    }

    /// <summary>The child: one arm, measured in this process.</summary>
    public static void Child(string arm)
    {
        var prompts = Inputs.Prompts();
        var fixedIds = Inputs.FixedLengths.ToDictionary(n => n, Inputs.RandomIds);
        var sw = Stopwatch.StartNew();
        Func<int[], float[]> embed;
        IDisposable owner;
        if (arm.StartsWith("baseline"))
        {
            // The runtime and the ids alone: what every other arm's memory includes.
            using var me = Process.GetCurrentProcess();
            Console.WriteLine(
                JsonSerializer.Serialize(
                    new ArmResult
                    {
                        Arm = arm,
                        PrivateBytes = me.PrivateMemorySize64,
                        WorkingSet = me.WorkingSet64,
                        PeakWorkingSet = me.PeakWorkingSet64,
                    },
                    HarnessJson.Default.ArmResult
                )
            );
            return;
        }

        if (arm.StartsWith("engine"))
        {
            var engine = GemmaCpuEngine.Open(Inputs.OnnxPath, Threads);
            embed = ids => engine.Embed(ids);
            owner = engine;
        }
        else
        {
            if (arm == "ort-folded-pinned")
            {
                Topology.Pin(Topology.Plan(Threads, "compact")[0]);
            }

            var oracle = new Oracle(Inputs.OnnxPath, Threads, folded: arm != "ort-shipped", pinned: arm == "ort-folded-pinned");
            embed = ids => oracle.Run(ids);
            owner = oracle;
        }

        var result = new ArmResult { Arm = arm, LoadMs = sw.Elapsed.TotalMilliseconds };

        // Synthetic queries right after load: how many it takes until the JIT has settled.
        var synthetic = Inputs.RandomIds(23);
        for (var q = 0; q < WarmQueries; q++)
        {
            var t0 = Stopwatch.GetTimestamp();
            embed(synthetic);
            result.Warm.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
            result.WarmJit.Add(System.Runtime.JitInfo.GetCompiledMethodCount());
        }

        result.FirstMs = result.Warm[0];

        // Warm-up: every input at least twice and two seconds at least, so tiered JIT code has reached tier 1.
        var warm = Stopwatch.StartNew();
        for (var pass = 0; pass < 2 || warm.Elapsed.TotalSeconds < 2; pass++)
        {
            foreach (var ids in prompts)
            {
                embed(ids);
            }

            foreach (var ids in fixedIds.Values)
            {
                embed(ids);
            }
        }

        foreach (var ids in prompts)
        {
            var t0 = Stopwatch.GetTimestamp();
            embed(ids);
            result.Prompts.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
        }

        for (var i = 0; i < Inputs.FixedLengths.Length; i++)
        {
            var n = Inputs.FixedLengths[i];
            var xs = new List<double>();
            for (var r = 0; r < FixedReps[i]; r++)
            {
                var t0 = Stopwatch.GetTimestamp();
                embed(fixedIds[n]);
                xs.Add(Stopwatch.GetElapsedTime(t0).TotalMilliseconds);
            }

            result.Fixed[n.ToString()] = xs;
        }

        using var self = Process.GetCurrentProcess();
        result.PrivateBytes = self.PrivateMemorySize64;
        result.WorkingSet = self.WorkingSet64;
        result.PeakWorkingSet = self.PeakWorkingSet64;
        Console.WriteLine(JsonSerializer.Serialize(result, HarnessJson.Default.ArmResult));
        owner.Dispose();
    }
}
