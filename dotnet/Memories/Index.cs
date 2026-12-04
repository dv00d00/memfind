using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Memories;

internal static class Index
{
    /// <summary>Legacy JSON, read only by an indexing run that migrates this model.</summary>
    public static string PathFor(string root, ModelSpec spec)
    {
        return Path.Combine(root, ".memfind", $"index{spec.Suffix}.json");
    }

    public static bool Ready(string root, ModelSpec spec)
    {
        if (!SearchDatabase.Exists(root))
        {
            return false;
        }

        using var db = SearchDatabase.Open(root, false, 200);
        return Ready(db, spec);
    }

    public static bool Ready(SqliteConnection db, ModelSpec spec)
    {
        return SearchDatabase.Ready(db) && MemoryVectors.Ready(db, spec);
    }

    public static (int Count, string Model, long VectorBytes) Stats(string root, ModelSpec spec)
    {
        if (!SearchDatabase.Exists(root))
        {
            return (0, "(none)", 0);
        }

        using var db = SearchDatabase.Open(root, false, 200);
        return SearchDatabase.Ready(db) ? MemoryVectors.Stats(db, spec) : (0, "(none)", 0);
    }

    public static int Build(string root, ModelSpec spec, bool gpu, TranscriptSources sources)
    {
        if (!Directory.Exists(root))
        {
            Console.Error.WriteLine($"store not found: {root}");
            return 1;
        }

        var sw = Stopwatch.StartNew();
        var docs = Store.Parse(root, sources);

        var path = SearchDatabase.PathFor(root);
        using var db = SearchDatabase.Open(root, true);
        var persisted = MemoryVectors.Load(db, spec);
        var reusable = BuildReusable(persisted ?? LoadLegacy(PathFor(root, spec)), spec);

        var items = new List<IndexItem>(docs.Count);
        var pending = new List<(int Index, string Text)>();

        foreach (var doc in docs)
        {
            var hash = HashText(doc.Text);
            var item = new IndexItem
            {
                File = doc.File,
                Line = doc.Line,
                Timestamp = doc.Timestamp,
                Theme = doc.Theme,
                Title = doc.Title,
                Description = doc.Description,
                TextHash = hash,
            };

            if (reusable is not null && reusable.TryGetValue((doc.File, hash), out var reused))
            {
                item.Vec = reused.Vec;
            }
            else
            {
                pending.Add((items.Count, doc.Text));
            }

            items.Add(item);
        }

        if (pending.Count > 0)
        {
            using var embedder = Embedder.Load(spec, gpu);
            var embed = Stopwatch.StartNew();
            var reportedAt = TimeSpan.Zero;
            long characters = 0;
            long reportedCharacters = 0;
            var embedded = 0;
            foreach (var (i, text) in pending)
            {
                items[i].Vec = embedder.EmbedDocument(text);
                characters += text.Length;
                embedded++;
                if (
                    embed.Elapsed - reportedAt >= TimeSpan.FromSeconds(10)
                    || embedded == pending.Count
                )
                {
                    var rate =
                        (characters - reportedCharacters)
                        / Math.Max((embed.Elapsed - reportedAt).TotalSeconds, 0.001);
                    Console.Error.WriteLine(
                        $"  memories: embedded {embedded} / {pending.Count}, {rate:F0} chars/s "
                            + $"(average {characters / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0})"
                    );
                    reportedAt = embed.Elapsed;
                    reportedCharacters = characters;
                }
            }
        }

        if (pending.Count == 0 && persisted is not null && SameItems(persisted.Items, items))
        {
            sw.Stop();
            Console.Error.WriteLine($"memories unchanged ({items.Count}) -> {path}");
            return 0;
        }

        var index = new IndexFile
        {
            Model = spec.Name,
            Dim = spec.Dim,
            BuiltAt = DateTime.UtcNow.ToString("o"),
            Items = items,
        };

        MemoryVectors.Replace(db, spec, index);

        sw.Stop();
        Console.Error.WriteLine(
            $"indexed {items.Count} memories ({pending.Count} embedded, {items.Count - pending.Count} reused) in {sw.Elapsed.TotalSeconds:F1} s -> {path}"
        );
        return 0;
    }

    private static IndexFile? LoadLegacy(string path)
    {
        if (!File.Exists(path))
        {
            return null;
        }

        try
        {
            return JsonSerializer.Deserialize(File.ReadAllText(path), Ctx.Default.IndexFile);
        }
        catch
        {
            return null;
        }
    }

    /// <summary>Old items keyed by (File, TextHash); items missing textHash (old format) never match.</summary>
    private static Dictionary<(string File, string Hash), IndexItem>? BuildReusable(
        IndexFile? old,
        ModelSpec spec
    )
    {
        if (old is null || old.Model != spec.Name || old.Dim != spec.Dim)
        {
            return null;
        }

        var map = new Dictionary<(string, string), IndexItem>();
        foreach (var item in old.Items)
        {
            if (item.TextHash.Length > 0 && item.Vec.Length == spec.Dim)
            {
                map.TryAdd((item.File, item.TextHash), item);
            }
        }

        return map;
    }

    private static bool SameItems(List<IndexItem> a, List<IndexItem> b)
    {
        if (a.Count != b.Count)
        {
            return false;
        }

        for (var i = 0; i < a.Count; i++)
        {
            var x = a[i];
            var y = b[i];
            if (
                x.File != y.File
                || x.Line != y.Line
                || x.Timestamp != y.Timestamp
                || x.Theme != y.Theme
                || x.Title != y.Title
                || x.Description != y.Description
                || x.TextHash != y.TextHash
            )
            {
                return false;
            }
        }

        return true;
    }

    private static string HashText(string text)
    {
        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    }

    private static List<(IndexItem Item, float Score)>? Rank(
        SqliteConnection? db,
        ModelSpec spec,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        if (db is null || !Ready(db, spec))
        {
            Console.Error.WriteLine($"no {spec.Key} index — run: memfind index --model {spec.Key}");
            return null;
        }

        Embedder.Preload(embedders, spec);
        var vector = Embedder.QueryVector(embedders, spec, query);
        return MemoryVectors.Rank(db, spec, vector, k);
    }

    public static int Search(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        bool json,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        Stream stdout,
        bool lexical = false
    )
    {
        var hits = Hits(root, specs, query, k, embedders, lexical);
        if (hits is null)
        {
            return 1;
        }

        if (json)
        {
            foreach (var (item, score, legs) in hits)
            {
                var hit = new MemoryHit(
                    "memory",
                    Math.Round(score, 4),
                    item.File,
                    item.Line,
                    item.Timestamp,
                    item.Theme,
                    item.Title,
                    item.Description,
                    HitLeg.From(legs)
                );
                JsonSerializer.Serialize(stdout, hit, Ctx.Default.MemoryHit);
                stdout.WriteByte((byte)'\n');
            }

            return 0;
        }

        var themeWidth = hits.Count == 0 ? 0 : hits.Max(h => h.Item.Theme.Length);
        var fileWidth = hits.Count == 0 ? 0 : hits.Max(h => h.Item.File.Length);

        foreach (var (item, score, legs) in hits)
        {
            Console.WriteLine(
                $"{score:F3}  memory  {item.Theme.PadRight(themeWidth)}   {item.File.PadRight(fileWidth)}{(item.Line > 0 ? $":{item.Line}" : "")}   {item.Title}"
                    + (legs is null ? "" : $"   [{RankFusion.Describe(legs)}]")
            );
            Console.WriteLine($"       {Truncate(item.Description, 160)}");
        }

        return 0;
    }

    /// <summary>
    ///     The top k memories: one model's cosines, or the RRF fusion of each leg's top 3k (with legs). With
    ///     <paramref name="lexical" /> the BM25 ranking of title, description, hook and body is one more leg.
    /// </summary>
    public static List<(IndexItem Item, float Score, List<RankFusion.Leg>? Legs)>? Hits(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        bool lexical = false
    )
    {
        var text = lexical ? MemoryTextIndex.Search(root, query, 3 * k) : [];
        using var db = SearchDatabase.Exists(root) ? SearchDatabase.Open(root, false, 200) : null;
        using var transaction = db?.BeginTransaction(deferred: true);
        if (specs.Length == 1 && text.Count == 0)
        {
            return Rank(db, specs[0], query, k, embedders)
                ?.Select(h => (h.Item, h.Score, (List<RankFusion.Leg>?)null))
                .ToList();
        }

        var fused = new RankFusion<(string File, int Line, string Hash), IndexItem>();
        var legs = 0;

        foreach (var spec in specs)
        {
            var hits = Rank(db, spec, query, 3 * k, embedders);
            if (hits is null)
            {
                continue;
            }

            legs++;

            for (var rank = 1; rank <= hits.Count; rank++)
            {
                var (item, score) = hits[rank - 1];
                var key = (item.File, item.Line, item.TextHash);
                fused.Add(key, item, spec.Key, score, rank, 1f);
            }
        }

        if (legs == 0)
        {
            return null;
        }

        if (text.Count > 0)
        {
            // A full-text hit joins the fusion through the vector index's own item for that file and line.
            for (var rank = 1; rank <= text.Count; rank++)
            {
                var (file, line, score) = text[rank - 1];
                if (MemoryVectors.Find(db!, specs, file, line) is not { } item)
                {
                    continue;
                }

                var key = (item.File, item.Line, item.TextHash);
                fused.Add(key, item, "fts", score, rank, RankFusion.LexicalWeight);
            }
        }

        return fused
            .Values.OrderByDescending(h => h.Score)
            .ThenBy(h => h.Item.File, StringComparer.Ordinal)
            .Take(k)
            .Select(h => (h.Item, h.Score, (List<RankFusion.Leg>?)h.Legs))
            .ToList();
    }

    private static string Truncate(string s, int max)
    {
        s = s.Replace('\n', ' ').Replace('\r', ' ').Trim();
        return s.Length <= max ? s : s[..max] + "...";
    }
}
