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
        Directory.CreateDirectory(Path.GetDirectoryName(Index.PathFor(root, first))!);
        Write(
            first,
            Item("z.md", "same", "first title", .9f),
            Item("m.md", "old", "old title", .8f)
        );
        Write(
            second,
            Item("m.md", "new", "new title", .9f),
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
            single.Item.File == "z.md" && single.Score == .9f && single.Legs is null,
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
                && both.Legs!.SequenceEqual(
                    new[]
                    {
                        new RankFusion.Leg(first.Key, .9f, 1),
                        new RankFusion.Leg(second.Key, .8f, 2),
                    }
                ),
            "memory fusion keeps the first payload and ordered leg scores"
        );
        var lexical = hits[1];
        Check(
            lexical.Score == 1f / 62f + RankFusion.LexicalWeight / 62f
                && lexical.Legs![1] is { Model: "fts", Rank: 2 },
            "unresolved memory FTS hits leave their original ranks"
        );

        void Write(ModelSpec spec, params IndexItem[] items)
        {
            File.WriteAllText(
                Index.PathFor(root, spec),
                JsonSerializer.Serialize(
                    new IndexFile
                    {
                        Model = spec.Name,
                        Dim = spec.Dim,
                        Items = [.. items],
                    },
                    Ctx.Default.IndexFile
                )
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
        Directory.CreateDirectory(ChatIndex.Dir(root));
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
            single.Row.Line == 20 && single.Score == .9f && single.Legs is null,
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
                && hits[0]
                    .Legs!.SequenceEqual(
                        new[]
                        {
                            new RankFusion.Leg(first.Key, .8f, 2),
                            new RankFusion.Leg(second.Key, .9f, 1),
                        }
                    ),
            "chat fusion keeps the first payload and ordered leg scores"
        );
        Check(
            hits[2].Legs!.Single() is { Model: "fts", Rank: 1 }
                && hits[2].Row.Text == "lexical preview",
            "chat FTS can contribute a distinct chunk"
        );

        void Write(ModelSpec spec, params (int Line, int Chunk, string Text, float Score)[] items)
        {
            using var vec = File.Create(ChatIndex.VecPath(root, spec));
            using var meta = new StreamWriter(ChatIndex.MetaPath(root, spec));
            File.WriteAllText(
                ChatIndex.StatePath(root, spec),
                JsonSerializer.Serialize(
                    new ChatState
                    {
                        Model = spec.Name,
                        Dim = spec.Dim,
                        MetaVersion = ChatIndex.MetaVersion,
                    },
                    Ctx.Default.ChatState
                )
            );
            for (var i = 0; i < items.Length; i++)
            {
                var (line, chunk, text, score) = items[i];
                vec.Write(MemoryMarshal.AsBytes(Vector(spec, score).AsSpan()));
                meta.WriteLine(
                    JsonSerializer.Serialize(
                        new
                        {
                            i,
                            line,
                            chunk,
                            text,
                            file = "chat.jsonl",
                        }
                    )
                );
            }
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
                var v = MemoryMarshal.AsBytes(Vector(spec, 1f / id).AsSpan()).ToArray();
                Db.Exec(
                    db,
                    "INSERT INTO doc_vec(model, passage_id, v) VALUES ($m, $id, $v)",
                    ("$m", spec.Name),
                    ("$id", id),
                    ("$v", v)
                );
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
                && hit.Legs!.SequenceEqual(
                    new[]
                    {
                        new RankFusion.Leg(spec.Key, .2f, 5),
                        new RankFusion.Leg("fts", single.Score, 1),
                    }
                ),
            "document fusion includes vector candidates beyond three times k"
        );
    }

    private static float[] Vector(ModelSpec spec, float first)
    {
        var vector = new float[spec.Dim];
        vector[0] = first;
        return vector;
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
