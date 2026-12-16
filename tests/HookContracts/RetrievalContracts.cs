using System.Runtime.InteropServices;
using MemFind;
using MemFind.Chats;
using MemFind.Documents;
using MemFind.Memories;
using MemFind.Search;
using Index = MemFind.Memories.Index;

namespace HookContracts;

internal static class RetrievalContracts
{
    public static void Run(string root)
    {
        var spec = ModelSpec.Gemma;
        Embedder.QueryVectors.Add(spec, Vector(spec, 1f));
        try
        {
            var embedders = new Dictionary<ModelSpec, Task<Embedder>>();
            Memories(Path.Combine(root, "retrieval-memories"), spec, embedders);
            Chats(Path.Combine(root, "retrieval-chats"), spec, embedders);
            Documents(Path.Combine(root, "retrieval-docs"), spec, embedders);
        }
        finally
        {
            Embedder.QueryVectors.Remove(spec);
        }
    }

    private static void Memories(string root, ModelSpec spec, Dictionary<ModelSpec, Task<Embedder>> embedders)
    {
        Write([("first title", ""), ("old title", "claimdate")], Item("z.md", "same", "first title", .9f), Item("m.md", "old", "old title", .8f));

        var single = Index.Hits(root, spec, "claimdate", 1, embedders)!.Single();
        Check(single.Item.File == "z.md" && MathF.Abs(single.Score - Cosine(spec, .9f)) < 1e-6f && single.Legs is null, "one memory vector reports its cosine");
        var hits = Index.Hits(root, spec, "claimdate", 2, embedders, true)!;
        Check(hits.Select(hit => hit.Item.TextHash).SequenceEqual(new[] { "old", "same" }), "memory fusion uses file, line and hash");
        var both = hits[0];
        Check(
            both.Item.Title == "old title"
                && both.Score == 1f / 62f + RankFusion.LexicalWeight / 61f
                && both.Legs is [var dense, var lexical]
                && dense.Model == spec.Key
                && dense.Rank == 2
                && MathF.Abs(dense.Score - Cosine(spec, .8f)) < 1e-6f
                && lexical.Model == "fts"
                && lexical.Rank == 1,
            "memory fusion keeps the vector payload and ordered leg scores"
        );

        using (var db = SearchDatabase.Open(root, true))
        {
            var hash = SearchDatabase.MemoryFtsHash(db);
            var ids = MemoryVectors.Ids(db);
            using (var transaction = db.BeginTransaction())
            {
                MemoryTextIndex.Write(db, [ids[1], ids[0]], [("first title", ""), ("old title", "claimdate")]);
                Check(ClaimRow() == ids[0], "same text follows the reassigned memory ids");
                transaction.Rollback();
            }

            Check(ClaimRow() == ids[1] && SearchDatabase.MemoryFtsHash(db) == hash, "FTS and its fingerprint roll back together");

            long ClaimRow() => (long)Db.Scalar(db, "SELECT rowid FROM memory_fts WHERE memory_fts MATCH 'claimdate'")!;
        }

        Write(null, Item("z.md", "same", "first stored", .9f), Item("a.md", "tie", "second stored", .9f));
        Check(
            Index.Hits(root, spec, "claimdate", 1, embedders)!.Single().Item.File == "z.md" && Index.Stats(root, spec) == (2, spec.Name, 2L * spec.Dim),
            "memory vector replacement preserves tie order and stats"
        );
        Check(Index.Hits(root, spec, "claimdate", 2, embedders, true)!.All(hit => hit.Legs is null), "memory replacement without full text leaves no stale full-text rows");

        using (var db = SearchDatabase.Open(root, true))
        {
            Db.Exec(
                db,
                """
                CREATE TRIGGER reject_memory_replacement BEFORE INSERT ON memories
                WHEN NEW.file = 'reject.md'
                BEGIN
                    SELECT RAISE(ABORT, 'reject memory row');
                END
                """
            );
        }

        var rejected = false;
        try
        {
            Write(
                [("transient", "claimdate"), ("rejected", "claimdate")],
                Item("transient.md", "transient", "must roll back", 1f),
                Item("reject.md", "reject", "rejected insert", 1f)
            );
        }
        catch (Microsoft.Data.Sqlite.SqliteException e) when (e.SqliteErrorCode == 19)
        {
            rejected = true;
        }

        Check(
            rejected
                && Index
                    .Hits(root, spec, "claimdate", 2, embedders, true)!
                    .Select(hit => (hit.Item.File, hit.Legs))
                    .SequenceEqual(new[] { ("z.md", (List<RankFusion.Leg>?)null), ("a.md", null) }),
            "a failed memory replacement rolls back its partial insert and its full text"
        );

        void Write(List<(string Title, string Body)>? text, params IndexItem[] items)
        {
            using var db = SearchDatabase.Open(root, true);
            MemoryVectors.Replace(db, spec, items, text);
        }

        IndexItem Item(string file, string hash, string title, float score)
        {
            var vector = Vector(spec, score);
            vector[1] = MathF.Sqrt(1 - score * score);
            return new IndexItem
            {
                File = file,
                Line = 7,
                Title = title,
                TextHash = hash,
                Vec = SqliteVectors.Quantize(vector),
            };
        }
    }

    private static void Chats(string root, ModelSpec spec, Dictionary<ModelSpec, Task<Embedder>> embedders)
    {
        using (var db = SearchDatabase.Open(root, true))
        {
            var items = new (int Line, int Chunk, string Preview, float Score, string Text)[]
            {
                (20, 1, "first twenty", .9f, ""),
                (10, 1, "first ten", .8f, ""),
                (20, 2, "lexical preview", .1f, "claimdate"),
            };
            var rows = new List<ChatItem>();
            var vectors = new float[items.Length * spec.Dim];
            for (var i = 0; i < items.Length; i++)
            {
                var (line, chunk, preview, score, text) = items[i];
                vectors[i * spec.Dim] = score;
                vectors[i * spec.Dim + 1] = MathF.Sqrt(1 - score * score);
                rows.Add(
                    new ChatItem
                    {
                        Line = line,
                        Chunk = chunk,
                        Preview = preview,
                        Text = text,
                    }
                );
            }

            var work = new ChatIndex.ChatFileWork("chat.jsonl", null, 0, 0, 0, "", false);
            var file = new ChatIndex.PreparedChatFile(work, 0, 0, [], rows);
            ChatIndex.Publish(db, spec, true, TranscriptSources.All, false, [], [file], vectors);
        }

        var single = ChatIndex.Hits(root, spec, "claimdate", 1, embedders)!.Single();
        Check(
            single.Row.Line == 20 && single.Row.Chunk == 1 && MathF.Abs(single.Score - Cosine(spec, .9f)) < 1e-6f && single.Legs is null,
            "one chat vector reports its cosine"
        );
        var hits = ChatIndex.Hits(root, spec, "claimdate", 3, embedders, true)!;
        Check(hits.Select(hit => (hit.Row.Line, hit.Row.Chunk)).SequenceEqual(new[] { (20L, 2), (20L, 1), (10L, 1) }), "chat fusion keys chunks of one line apart");
        Check(
            hits[0].Row.Text == "lexical preview"
                && hits[0].Score == 1f / 63f + RankFusion.LexicalWeight / 61f
                && hits[0].Legs is [{ Rank: 3 } dense, { Model: "fts", Rank: 1 }]
                && dense.Model == spec.Key
                && MathF.Abs(dense.Score - Cosine(spec, .1f)) < 1e-6f
                && hits[1].Legs!.Single() is { Rank: 1 } top
                && top.Model == spec.Key,
            "chat FTS lifts its own chunk with ordered leg scores"
        );
    }

    private static void Documents(string root, ModelSpec spec, Dictionary<ModelSpec, Task<Embedder>> embedders)
    {
        Directory.CreateDirectory(root);
        using (var db = SearchDatabase.Open(root, true))
        {
            for (var id = 1; id <= 5; id++)
            {
                var text = id == 5 ? "claimdate" : "other";
                Db.Exec(db, "INSERT INTO doc_passages VALUES ($id, 1, 'spec', 1, 2, '', $text, '')", ("$id", id), ("$text", text));
                Db.Exec(db, "INSERT INTO doc_fts(rowid, heading, text) VALUES ($id, '', $text)", ("$id", id), ("$text", text));
            }
        }

        var single = DocIndex.Hits(root, spec, "claimdate", 1, "spec", true, embedders)!.Single();
        Check(single.Id == 5 && single.Score > 0f && single.Legs is null, "one document FTS leg reports BM25");

        using (var db = SearchDatabase.Open(root, true))
        {
            SearchDatabase.UseModel(db, spec);
            for (var id = 1; id <= 5; id++)
            {
                Db.Exec(db, "INSERT INTO doc_vec(passage_id, v) VALUES ($id, $v)", ("$id", id), ("$v", SqliteVectors.Quantize(Vector(spec, 1f / id))));
            }

            // A global top-60 followed by a collection filter would lose the fifth eligible passage.
            var closer = SqliteVectors.Quantize(Vector(spec, 1f));
            for (var id = 100; id < 165; id++)
            {
                Db.Exec(
                    db,
                    """
                    INSERT INTO doc_passages VALUES($id, 2, 'other', 1, 1, '', 'other', '');
                    INSERT INTO doc_vec(passage_id, v) VALUES($id, $v)
                    """,
                    ("$id", id),
                    ("$v", closer)
                );
            }
        }

        var hit = DocIndex.Hits(root, spec, "claimdate", 1, "spec", true, embedders)!.Single();
        Check(
            hit.Id == 5
                && hit.Score == 1f / 65f + RankFusion.LexicalWeight / 61f
                && hit.Legs is [var dense, var lexical]
                && dense.Model == spec.Key
                && dense.Rank == 5
                && Math.Abs(dense.Score - Cosine(spec, .2f)) < 0.000001f
                && lexical == new RankFusion.Leg("fts", single.Score, 1),
            $"expected document 5 with vector rank 5 and FTS rank 1, got {hit.Id}, {hit.Score}, {string.Join(',', hit.Legs ?? [])}"
        );
        var all = DocIndex.Hits(root, spec, "claimdate", 1, null, false, embedders)!.Single();
        Check(all.Score > .99f && all.Legs is null, "a search across collections keeps the closest vectors");
    }

    private static float[] Vector(ModelSpec spec, float first)
    {
        var vector = new float[spec.Dim];
        vector[0] = first;
        vector[1] = MathF.Sqrt(MathF.Max(0f, 1f - first * first));
        return vector;
    }

    /// <summary>The cosine an int8 scan reports for <see cref="Vector" /> against the (1, 0, ...) query.</summary>
    private static float Cosine(ModelSpec spec, float first)
    {
        var stored = MemoryMarshal.Cast<byte, sbyte>(SqliteVectors.Quantize(Vector(spec, first)));
        return stored[0] / MathF.Sqrt(stored[0] * stored[0] + stored[1] * stored[1]);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
