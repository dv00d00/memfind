using System.Diagnostics;

namespace GemmaCpu;

/// <summary>Per-phase wall time, collected only when GEMMA_PROFILE=1.</summary>
internal static class Profile
{
    public static readonly bool On = Environment.GetEnvironmentVariable("GEMMA_PROFILE") == "1";
    private static readonly Dictionary<string, long> Ticks = [];

    public static long Start() => On ? Stopwatch.GetTimestamp() : 0;

    public static long Lap(long start, string phase)
    {
        if (!On)
        {
            return 0;
        }

        var now = Stopwatch.GetTimestamp();
        Ticks[phase] = Ticks.GetValueOrDefault(phase) + now - start;
        return now;
    }

    public static void Reset() => Ticks.Clear();

    public static string Report(int calls)
    {
        var total = Ticks.Values.Sum();
        return string.Join("  ", Ticks.OrderByDescending(kv => kv.Value)
            .Select(kv => $"{kv.Key} {kv.Value * 1000.0 / Stopwatch.Frequency / calls:F2}"))
            + $"  (sum {total * 1000.0 / Stopwatch.Frequency / calls:F2} ms per call)";
    }
}
