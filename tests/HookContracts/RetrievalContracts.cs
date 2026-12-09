using System.Runtime.InteropServices;
using System.Text.Json;
using MemFind;
using MemFind.Chats;
using MemFind.Documents;
using MemFind.Memories;
using MemFind.Search;
using Index = MemFind.Memories.Index;

internal static class RetrievalContracts
{
    public static void Run(string root)
    {
        var first = ModelSpec.Gemma;
        var second = ModelSpec.Gemma2;
        Embedder.QueryVectors.Add(first, Vector(first, 1f));
        Embedder.QueryVectors.Add(second, Vector(second, 1f));
        try
        {
            var embedders = new Dictionary<ModelSpec, Task<Embedder>>();
            Memories(Path.Combine(root, "retrieval-memories"), first, second, embedders);
            Chats(Path.Combine(root, "retrieval-chats"), first, second, embedders);
            Documents(Path.Combine(root, "retrieval-docs"), first, embedders);
        }
        finally
        {
            Embedder.QueryVectors.Remove(first);
            Embedder.QueryVectors.Remove(second);
        }
    }

    private static void Memories(
        string root,
        ModelSpec first,
        ModelSpec second,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        Write(
            first,
            Item("z.md", "same", "first title", .9f),
            Item("m.md", "old", "old title", .8f)
        );
        Write(
            second,
            Item("m.md", "new", "new title", .95f),
            Item("z.md", "same", "second title", .8f)
        );
        using (var db = SearchDatabase.Open(root, true))
        {
            Db.Exec(
                db,
                "INSERT INTO memory_rows(id, file, line) VALUES (1, 'stale.md', 7), (2, 'm.md', 7)"
            );
            Db.Exec(
                db,
                "INSERT INTO memory_fts(rowid, title, body) VALUES (1, 'claimdate', ''), (2, '', 'claimdate')"
            );
        }

        var single = Index.Hits(root, [first], "claimdate", 1, embedders)!.Single();
        Check(
            single.Item.File == "z.md" && MathF.Abs(single.Score - Cosine(first, .9f)) < 1e-6f && single.Legs is null,
            "one memory vector reports its cosine"
        );
        var hits = Index.Hits(root, [first, second], "claimdate", 4, embedders, true)!;
        Check(
            hits.Select(hit => hit.Item.TextHash).SequenceEqual(new[] { "same", "old", "new" }),
            "memory fusion uses file, line and hash"
        );
        var both = hits[0];
        Check(
            both.Item.Title == "first title"
                && both.Score == 1f / 61f + 1f / 62f
                && both.Legs is [var firstLeg, var secondLeg]
                && firstLeg.Model == first.Key && firstLeg.Rank == 1 && MathF.Abs(firstLeg.Score - Cosine(first, .9f)) < 1e-6f
                && secondLeg.Model == second.Key && secondLeg.Rank == 2 && MathF.Abs(secondLeg.Score - Cosine(second, .8f)) < 1e-6f,
            "memory fusion keeps the first payload and ordered leg scores"
        );
        var lexical = hits[1];
        Check(
            lexical.Score == 1f / 62f + RankFusion.LexicalWeight / 62f
                && lexical.Legs![1] is { Model: "fts", Rank: 2 },
            "unresolved memory FTS hits leave their original ranks"
        );

        Write(
            first,
            Item("z.md", "same", "first stored", .9f),
            Item("a.md", "tie", "second stored", .9f)
        );
        Check(
            Index.Hits(root, [first], "claimdate", 1, embedders)!.Single().Item.File == "z.md"
                && Index.Stats(root, first) == (2, first.Name, 2L * first.Dim),
            "memory vector replacement preserves tie order and per-model stats"
        );

        using (var db = SearchDatabase.Open(root, true))
        {
            Db.Exec(
                db,
                """
                CREATE TRIGGER reject_memory_replacement BEFORE INSERT ON memory_vectors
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
                first,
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
                && Index.Hits(root, [first], "claimdate", 2, embedders)!.Select(hit => hit.Item.File)
                    .SequenceEqual(new[] { "z.md", "a.md" })
                && Index.Stats(root, second).Count == 2,
            "a failed memory replacement rolls back its partial insert and leaves the other model alone"
        );

        void Write(ModelSpec spec, params IndexItem[] items)
        {
            foreach (var item in items)
            {
                var score = item.Vec[0];
                item.Vec = Vector(spec, score);
                item.Vec[1] = MathF.Sqrt(1 - score * score);
            }

            using var db = SearchDatabase.Open(root, true);
            MemoryVectors.Replace(
                db,
                spec,
                new IndexFile { Model = spec.Name, Dim = spec.Dim, Items = [.. items] }
            );
        }

        static IndexItem Item(string file, string hash, string title, float score)
        {
            return new IndexItem
            {
                File = file,
                Line = 7,
                Title = title,
                TextHash = hash,
                Vec = [score],
            };
        }
    }

    private static void Chats(
        string root,
        ModelSpec first,
        ModelSpec second,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        Write(first, (20, 1, "first twenty", .9f), (10, 1, "first ten", .8f));
        Write(second, (10, 1, "second ten", .9f), (20, 1, "second twenty", .8f));
        using (var db = SearchDatabase.Open(root, true))
        {
            Db.Exec(
                db,
                "INSERT INTO chat_rows VALUES (1, 'chat.jsonl', 20, 2, 'codex', 'session', '', 'user', '', 'uuid', 'lexical preview')"
            );
            Db.Exec(db, "INSERT INTO chat_fts(rowid, text) VALUES (1, 'claimdate')");
        }

        var single = ChatIndex.Hits(root, [first], "claimdate", 1, embedders)!.Single();
        Check(
            single.Row.Line == 20 && MathF.Abs(single.Score - Cosine(first, .9f)) < 1e-6f && single.Legs is null,
            "one chat vector reports its cosine"
        );
        var hits = ChatIndex.Hits(root, [first, second], "claimdate", 3, embedders, true)!;
        Check(
            hits.Select(hit => (hit.Row.Line, hit.Row.Chunk))
                .SequenceEqual(new[] { (10L, 1), (20L, 1), (20L, 2) }),
            "chat ties use path and line and lexical-only chunks retain their identity"
        );
        Check(
            hits[0].Row.Text == "first ten"
                && hits[0].Score == hits[1].Score
                && hits[0].Legs is [{ Rank: 2 } firstLeg, { Rank: 1 } secondLeg]
                && firstLeg.Model == first.Key && MathF.Abs(firstLeg.Score - Cosine(first, .8f)) < 1e-6f
                && secondLeg.Model == second.Key && MathF.Abs(secondLeg.Score - Cosine(second, .9f)) < 1e-6f,
            "chat fusion keeps the first payload and ordered leg scores"
        );
        Check(
            hits[2].Legs!.Single() is { Model: "fts", Rank: 1 }
                && hits[2].Row.Text == "lexical preview",
            "chat FTS can contribute a distinct chunk"
        );

        void Write(ModelSpec spec, params (int Line, int Chunk, string Text, float Score)[] items)
        {
            using var db = SearchDatabase.Open(root, true);
            var rows = new List<ChatItem>();
            var vectors = new float[items.Length * spec.Dim];
            for (var i = 0; i < items.Length; i++)
            {
                var (line, chunk, text, score) = items[i];
                vectors[i * spec.Dim] = score;
                vectors[i * spec.Dim + 1] = MathF.Sqrt(1 - score * score);
                rows.Add(new ChatItem { Line = line, Chunk = chunk, Preview = text });
            }

            var work = new ChatIndex.ChatFileWork("chat.jsonl", null, 0, 0, 0, "", false);
            var file = new ChatIndex.PreparedChatFile(work, 0, 0, [], rows);
            ChatIndex.Publish(db, spec, true, TranscriptSources.All, false, [], [file], vectors);
        }
    }

    private static void Documents(
        string root,
        ModelSpec spec,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        Directory.CreateDirectory(root);
        using (var db = SearchDatabase.Open(root, true))
        {
            for (var id = 1; id <= 5; id++)
            {
                var text = id == 5 ? "claimdate" : "other";
                Db.Exec(
                    db,
                    "INSERT INTO doc_passages VALUES ($id, 1, 'spec', 1, 2, '', $text, '')",
                    ("$id", id),
                    ("$text", text)
                );
                Db.Exec(
                    db,
                    "INSERT INTO doc_fts(rowid, heading, text) VALUES ($id, '', $text)",
                    ("$id", id),
                    ("$text", text)
                );
                var v = SqliteVectors.Quantize(Vector(spec, 1f / id));
                Db.Exec(
                    db,
                    "INSERT INTO doc_vec(model, passage_id, v) VALUES ($m, $id, $v)",
                    ("$m", spec.Name),
                    ("$id", id),
                    ("$v", v)
                );
            }
            // A global top-60 followed by a collection filter would lose the fifth eligible passage.
            var closer = SqliteVectors.Quantize(Vector(spec, 1f));
            for (var id = 100; id < 165; id++)
            {
                Db.Exec(db, """
                    INSERT INTO doc_passages VALUES($id, 2, 'other', 1, 1, '', 'other', '');
                    INSERT INTO doc_vec(model,passage_id,v) VALUES($m,$id,$v)
                    """, ("$id",id), ("$m",spec.Name), ("$v",closer));
            }
        }

        var single = DocIndex.Hits(root, [], "claimdate", 1, "spec", true, embedders)!.Single();
        Check(
            single.Id == 5 && single.Score > 0f && single.Legs is null,
            "one document FTS leg reports BM25"
        );
        var hit = DocIndex.Hits(root, [spec], "claimdate", 1, "spec", true, embedders)!.Single();
        Check(
            hit.Id == 5
                && hit.Score == 1f / 65f + RankFusion.LexicalWeight / 61f
                && hit.Legs is [var dense, var lexical] && dense.Model == spec.Key && dense.Rank == 5
                && Math.Abs(dense.Score - Cosine(spec, .2f)) < 0.000001f
                && lexical == new RankFusion.Leg("fts", single.Score, 1),
            $"expected document 5 with vector rank 5 and FTS rank 1, got {hit.Id}, {hit.Score}, {string.Join(',',hit.Legs ?? [])}"
        );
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
