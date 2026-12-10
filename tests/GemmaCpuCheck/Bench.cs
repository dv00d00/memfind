namespace GemmaCpuCheck;

internal static class Bench
{
    public static double Percentile(List<double> xs, double p)
    {
        var s = xs.Order().ToList();
        var i = (int)Math.Ceiling(p * s.Count) - 1;
        return s[Math.Clamp(i, 0, s.Count - 1)];
    }
}
