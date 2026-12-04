using System.Runtime.InteropServices;

namespace MemFind;

internal sealed class RankFusion<TKey, TItem> where TKey : notnull
{
    private readonly Dictionary<TKey, (TItem Item, float Score, List<Index.Leg> Legs)> _entries = new();

    public IEnumerable<(TItem Item, float Score, List<Index.Leg> Legs)> Values => _entries.Values;

    public void Add(TKey key, in TItem item, string model, float score, int rank, float weight)
    {
        ref var entry = ref CollectionsMarshal.GetValueRefOrAddDefault(_entries, key, out var exists);
        if (!exists)
            entry = (item, 0f, []);
        entry.Legs.Add(new Index.Leg(model, score, rank));
        entry.Score += weight / (Index.RrfK + rank);
    }
}
