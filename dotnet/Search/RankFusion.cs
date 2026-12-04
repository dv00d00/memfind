using System.Runtime.InteropServices;

namespace MemFind.Search;

internal static class RankFusion
{
    /// <summary>Rank-fusion constant; the models' cosines are on different scales, so only ranks fuse.</summary>
    public const float RrfK = 60f;

    /// <summary>RRF weight of the BM25 (full-text) leg; vector legs weigh 1.</summary>
    public static float LexicalWeight { get; set; } = 0.25f;

    internal static string Describe(List<Leg> legs)
    {
        return string.Join(' ', legs.Select(l => $"{l.Model} #{l.Rank} {l.Score:F3}"));
    }

    internal readonly record struct Leg(string Model, float Score, int Rank);
}

internal sealed class RankFusion<TKey, TItem>
    where TKey : notnull
{
    private readonly Dictionary<
        TKey,
        (TItem Item, float Score, List<RankFusion.Leg> Legs)
    > _entries = new();

    public IEnumerable<(TItem Item, float Score, List<RankFusion.Leg> Legs)> Values =>
        _entries.Values;

    public void Add(TKey key, in TItem item, string model, float score, int rank, float weight)
    {
        ref var entry = ref CollectionsMarshal.GetValueRefOrAddDefault(
            _entries,
            key,
            out var exists
        );
        if (!exists)
            entry = (item, 0f, []);
        entry.Legs.Add(new RankFusion.Leg(model, score, rank));
        entry.Score += weight / (RankFusion.RrfK + rank);
    }
}
