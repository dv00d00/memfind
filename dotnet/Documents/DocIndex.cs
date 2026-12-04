using System.Diagnostics;
using System.Globalization;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MemFind.Search;
using Microsoft.Data.Sqlite;
using SQLitePCL;

namespace MemFind.Documents;

/// <summary>
///     Document collections: folders of Markdown registered by name in the store's memfind.db, split into passages
///     (Docs), indexed for full text (FTS5, BM25) and embedded per model. Search fuses the legs with RRF.
/// </summary>
internal static class DocIndex
{
    public static int Add(string root, string name, string folder)
    {
        if (!NameOk(name))
        {
            Console.Error.WriteLine("a collection name is letters, digits, '-' or '_'");
            return 2;
        }

        var path = Paths.Expand(folder);
        if (!Directory.Exists(path))
        {
            Console.Error.WriteLine($"folder not found: {path}");
            return 1;
        }

        Directory.CreateDirectory(root);
        using var c = SearchDatabase.Open(root, true);
        Db.Exec(
            c,
            "INSERT INTO collections(name, root, added) VALUES($n, $r, $a) ON CONFLICT(name) DO UPDATE SET root = $r",
            ("$n", name),
            ("$r", path),
            ("$a", DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture))
        );
        Console.Error.WriteLine(
            $"collection {name} -> {path}; build it with: memfind index --collection {name}"
        );
        return 0;
    }

    public static int Remove(string root, string name)
    {
        if (!SearchDatabase.Exists(root))
        {
            Console.Error.WriteLine($"no collection {name}");
            return 1;
        }

        using var c = SearchDatabase.Open(root, true);
        using var tx = c.BeginTransaction();
        var ids = Ids(c, "SELECT id FROM doc_files WHERE collection = $c", name);
        foreach (var id in ids)
        {
            DropFile(c, id);
        }

        var removed = Db.Exec(c, "DELETE FROM collections WHERE name = $c", ("$c", name));
        tx.Commit();
        if (removed == 0)
        {
            Console.Error.WriteLine($"no collection {name}");
            return 1;
        }

        Console.Error.WriteLine($"removed collection {name} ({ids.Count} files)");
        return 0;
    }

    public static int List(string root, bool json, Stream stdout)
    {
        var rows = Collections(root, null);
        if (json)
        {
            foreach (var r in rows)
            {
                JsonSerializer.Serialize(stdout, r, Ctx.Default.CollectionInfo);
                stdout.WriteByte((byte)'\n');
            }

            return 0;
        }

        foreach (var r in rows)
        {
            Console.WriteLine(
                $"{r.Name, -16} {r.Files, 5} files {r.Passages, 7} passages  {string.Join(',', r.Models)}  {r.Root}"
            );
        }

        if (rows.Count == 0)
        {
            Console.Error.WriteLine(
                "no collections — add one: memfind collection add <name> <folder>"
            );
        }

        return 0;
    }

    internal static List<CollectionInfo> Collections(string root, string? only)
    {
        var list = new List<CollectionInfo>();
        if (!SearchDatabase.Exists(root))
        {
            return list;
        }

        using var c = SearchDatabase.Open(root, false);
        if (!SearchDatabase.Ready(c))
        {
            return list;
        }

        using var command = Db.Command(
            c,
            """
            SELECT name, root,
              (SELECT count(*) FROM doc_files f WHERE f.collection = name),
              (SELECT count(*) FROM doc_passages p WHERE p.collection = name)
            FROM collections WHERE $only IS NULL OR name = $only ORDER BY name
            """,
            ("$only", only)
        );
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                list.Add(
                    new CollectionInfo(
                        reader.GetString(0),
                        reader.GetString(1),
                        reader.GetInt32(2),
                        reader.GetInt32(3),
                        []
                    )
                );
            }
        }

        foreach (var info in list)
        {
            using var models = Db.Command(
                c,
                "SELECT DISTINCT v.model FROM doc_vec v JOIN doc_passages p ON p.id = v.passage_id WHERE p.collection = $c",
                ("$c", info.Name)
            );
            using var reader = models.ExecuteReader();
            while (reader.Read())
            {
                info.Models.Add(ModelSpec.ByName(reader.GetString(0))?.Key ?? reader.GetString(0));
            }
        }

        return list;
    }

    /// <summary>The models with document vectors in this store (one collection or all), gemma when there are none.</summary>
    internal static ModelSpec[] Models(string root, string? collection)
    {
        var keys = Collections(root, collection).SelectMany(c => c.Models).ToHashSet();
        var models = ModelSpec.All.Where(m => keys.Contains(m.Key)).ToArray();
        return models.Length == 0 ? [ModelSpec.Default] : models;
    }

    private static bool NameOk(string name)
    {
        return name.Length is > 0 and <= 64
            && name.All(ch => char.IsAsciiLetterOrDigit(ch) || ch is '-' or '_');
    }

    private static List<long> Ids(SqliteConnection c, string sql, string collection)
    {
        var ids = new List<long>();
        using var command = Db.Command(c, sql, ("$c", collection));
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            ids.Add(reader.GetInt64(0));
        }

        return ids;
    }

    /// <summary>
    ///     Indexes every registered collection, or the one named; incremental by file size, time and hash. Without
    ///     <paramref name="embed" /> (a plain `memfind index`, e.g. from SessionStart) only passages and full text are
    ///     brought up to date and missing vectors are reported: embedding documents is left to `index --docs`.
    /// </summary>
    public static int Build(
        string root,
        string? only,
        ModelSpec[] specs,
        bool gpu,
        bool rebuild,
        bool embed = true
    )
    {
        if (!SearchDatabase.Exists(root))
        {
            if (only is not null)
            {
                Console.Error.WriteLine(
                    $"no collection {only} — add it: memfind collection add {only} <folder>"
                );
            }

            return only is null ? 0 : 1;
        }

        using var c = SearchDatabase.Open(root, true);
        var collections = new List<(string Name, string Root)>();
        using (
            var command = Db.Command(
                c,
                "SELECT name, root FROM collections WHERE $o IS NULL OR name = $o ORDER BY name",
                ("$o", only)
            )
        )
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                collections.Add((reader.GetString(0), reader.GetString(1)));
            }
        }

        if (collections.Count == 0)
        {
            if (only is not null)
            {
                Console.Error.WriteLine(
                    $"no collection {only} — add it: memfind collection add {only} <folder>"
                );
            }

            return only is null ? 0 : 1;
        }

        foreach (var (name, folder) in collections)
        {
            if (!Directory.Exists(folder))
            {
                Console.Error.WriteLine(
                    $"collection {name}: folder not found: {folder} (index kept)"
                );
                continue;
            }

            Sync(c, name, folder, rebuild);
        }

        var embedders = new Dictionary<ModelSpec, Embedder>();
        try
        {
            foreach (var spec in specs)
            foreach (var (name, _) in collections)
            {
                if (embed)
                {
                    Embed(c, name, spec, gpu, embedders);
                }
                else if (Missing(c, name, spec) is > 0 and var missing)
                {
                    Console.Error.WriteLine(
                        $"collection {name}: {missing} passages without {spec.Key} vectors "
                        + $"(full text is current) — run: memfind index --collection {name} --model {spec.Key} --gpu"
                    );
                }
            }
        }
        finally
        {
            foreach (var embedder in embedders.Values)
            {
                embedder.Dispose();
            }
        }

        Db.Exec(c, "PRAGMA wal_checkpoint(TRUNCATE)");
        return 0;
    }

    /// <summary>Brings passages and full text in line with the folder; vectors of unchanged passage text are kept.</summary>
    private static void Sync(SqliteConnection c, string name, string folder, bool rebuild)
    {
        var sw = Stopwatch.StartNew();
        var known = new Dictionary<string, (long Id, long Length, string LastWrite, string Sha)>(
            Paths.Comparer
        );
        using (
            var command = Db.Command(
                c,
                "SELECT id, path, length, last_write, sha256 FROM doc_files WHERE collection = $c",
                ("$c", name)
            )
        )
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                known[reader.GetString(1)] = (
                    reader.GetInt64(0),
                    reader.GetInt64(2),
                    reader.GetString(3),
                    reader.GetString(4)
                );
            }
        }

        var present = new HashSet<string>(Paths.Comparer);
        int changed = 0,
            unchanged = 0,
            passages = 0;
        foreach (var file in Discover(folder))
        {
            var relative = Path.GetRelativePath(folder, file).Replace('\\', '/');
            present.Add(relative);
            var info = new FileInfo(file);
            var lastWrite = info.LastWriteTimeUtc.ToString("o", CultureInfo.InvariantCulture);
            known.TryGetValue(relative, out var old);
            if (!rebuild && old.Id != 0 && old.Length == info.Length && old.LastWrite == lastWrite)
            {
                unchanged++;
                continue;
            }

            var bytes = File.ReadAllBytes(file);
            var sha = Convert.ToHexStringLower(SHA256.HashData(bytes));
            if (!rebuild && old.Id != 0 && old.Sha == sha)
            {
                Db.Exec(
                    c,
                    "UPDATE doc_files SET length = $l, last_write = $w WHERE id = $id",
                    ("$l", info.Length),
                    ("$w", lastWrite),
                    ("$id", old.Id)
                );
                unchanged++;
                continue;
            }

            var parsed = Docs.Parse(Encoding.UTF8.GetString(bytes));
            using var tx = c.BeginTransaction();
            // Vectors of passages whose text survives the edit are carried over to the new rows.
            var reuse = new Dictionary<(string Model, string Hash), byte[]>();
            if (old.Id != 0)
            {
                using (
                    var command = Db.Command(
                        c,
                        "SELECT p.hash, v.model, v.v FROM doc_passages p JOIN doc_vec v ON v.passage_id = p.id WHERE p.file_id = $f",
                        ("$f", old.Id)
                    )
                )
                using (var reader = command.ExecuteReader())
                {
                    while (reader.Read())
                    {
                        reuse.TryAdd(
                            (reader.GetString(1), reader.GetString(0)),
                            (byte[])reader.GetValue(2)
                        );
                    }
                }

                DropFile(c, old.Id);
            }

            var fileId = (long)
                Db.Scalar(
                    c,
                    """
                    INSERT INTO doc_files(collection, path, length, last_write, sha256, title, publisher, source_url,
                        captured, last_updated, source_page, source_file, topic)
                    VALUES($c, $p, $l, $w, $s, $title, $pub, $url, $cap, $upd, $page, $src, $topic) RETURNING id
                    """,
                    ("$c", name),
                    ("$p", relative),
                    ("$l", info.Length),
                    ("$w", lastWrite),
                    ("$s", sha),
                    (
                        "$title",
                        parsed.Get("title") is { Length: > 0 } t
                            ? t
                            : Path.GetFileNameWithoutExtension(file)
                    ),
                    ("$pub", parsed.Get("publisher")),
                    ("$url", parsed.Get("source_url")),
                    ("$cap", parsed.Get("captured")),
                    ("$upd", parsed.Get("last_updated")),
                    ("$page", parsed.Get("source_page")),
                    ("$src", parsed.Get("source_file")),
                    ("$topic", parsed.Get("topic"))
                )!;

            using var insert = Db.Command(
                c,
                """
                INSERT INTO doc_passages(file_id, collection, line_from, line_to, heading, text, hash)
                VALUES($f, $c, $a, $b, $h, $t, $x) RETURNING id
                """,
                ("$f", fileId),
                ("$c", name),
                ("$a", 0),
                ("$b", 0),
                ("$h", ""),
                ("$t", ""),
                ("$x", "")
            );
            using var fts = Db.Command(
                c,
                "INSERT INTO doc_fts(rowid, heading, text) VALUES($id, $h, $t)",
                ("$id", 0L),
                ("$h", ""),
                ("$t", "")
            );
            using var vec = Db.Command(
                c,
                "INSERT INTO doc_vec(model, passage_id, v) VALUES($m, $id, $v)",
                ("$m", ""),
                ("$id", 0L),
                ("$v", Array.Empty<byte>())
            );
            var title = (string)
                Db.Scalar(c, "SELECT title FROM doc_files WHERE id = $id", ("$id", fileId))!;
            foreach (var passage in parsed.Passages)
            {
                var hash = Hash(passage);
                insert.Parameters["$a"].Value = passage.LineFrom;
                insert.Parameters["$b"].Value = passage.LineTo;
                insert.Parameters["$h"].Value = passage.Heading;
                insert.Parameters["$t"].Value = passage.Text;
                insert.Parameters["$x"].Value = hash;
                var id = (long)insert.ExecuteScalar()!;
                fts.Parameters["$id"].Value = id;
                fts.Parameters["$h"].Value = Heading(title, passage.Heading);
                fts.Parameters["$t"].Value = passage.Text;
                fts.ExecuteNonQuery();
                foreach (var ((model, h), blob) in reuse)
                {
                    if (h != hash)
                    {
                        continue;
                    }

                    vec.Parameters["$m"].Value = model;
                    vec.Parameters["$id"].Value = id;
                    vec.Parameters["$v"].Value = blob;
                    vec.ExecuteNonQuery();
                }
            }

            tx.Commit();
            changed++;
            passages += parsed.Passages.Count;
        }

        var removed = 0;
        foreach (var (path, old) in known)
        {
            if (present.Contains(path))
            {
                continue;
            }

            using var tx = c.BeginTransaction();
            DropFile(c, old.Id);
            tx.Commit();
            removed++;
        }

        Console.Error.WriteLine(
            $"collection {name}: {changed} file(s) split into {passages} passages, {unchanged} unchanged, "
                + $"{removed} removed in {sw.Elapsed.TotalSeconds:F1} s"
        );
    }

    private static IEnumerable<string> Discover(string folder)
    {
        var options = new EnumerationOptions
        {
            RecurseSubdirectories = true,
            AttributesToSkip = FileAttributes.Hidden | FileAttributes.System,
        };
        return Directory
            .EnumerateFiles(folder, "*.md", options)
            .Where(f =>
                !Path.GetRelativePath(folder, f)
                    .Split(Path.DirectorySeparatorChar)
                    .Any(part => part.StartsWith('.'))
            )
            .OrderBy(f => f, Paths.Comparer);
    }

    private static string Hash(DocPassage p)
    {
        return Convert.ToHexStringLower(
            SHA256.HashData(Encoding.UTF8.GetBytes(p.Heading + "\n" + p.Text))
        );
    }

    internal static string Heading(string title, string heading)
    {
        return heading.Length == 0 ? title : title + " > " + heading;
    }

    private static void DropFile(SqliteConnection c, long fileId)
    {
        Db.Exec(
            c,
            "INSERT INTO doc_fts(doc_fts, rowid, heading, text) "
                + "SELECT 'delete', p.id, f.title || CASE WHEN p.heading = '' THEN '' ELSE ' > ' || p.heading END, p.text "
                + "FROM doc_passages p JOIN doc_files f ON f.id = p.file_id WHERE p.file_id = $f",
            ("$f", fileId)
        );
        Db.Exec(
            c,
            "DELETE FROM doc_vec WHERE passage_id IN (SELECT id FROM doc_passages WHERE file_id = $f)",
            ("$f", fileId)
        );
        Db.Exec(c, "DELETE FROM doc_passages WHERE file_id = $f", ("$f", fileId));
        Db.Exec(c, "DELETE FROM doc_files WHERE id = $f", ("$f", fileId));
    }

    private static long Missing(SqliteConnection c, string name, ModelSpec spec)
    {
        return Convert.ToInt64(
            Db.Scalar(
                c,
                """
                SELECT count(*) FROM doc_passages p WHERE p.collection = $c
                AND NOT EXISTS (SELECT 1 FROM doc_vec v WHERE v.model = $m AND v.passage_id = p.id)
                """,
                ("$c", name),
                ("$m", spec.Name)
            ),
            CultureInfo.InvariantCulture
        );
    }

    /// <summary>Embeds every passage of the collection that has no vector for this model, committing per slice.</summary>
    private static void Embed(
        SqliteConnection c,
        string name,
        ModelSpec spec,
        bool gpu,
        Dictionary<ModelSpec, Embedder> embedders
    )
    {
        var pending = new List<(long Id, string Text, int Characters)>();
        using (
            var command = Db.Command(
                c,
                """
                SELECT p.id, f.title, p.heading, p.text FROM doc_passages p JOIN doc_files f ON f.id = p.file_id
                WHERE p.collection = $c AND NOT EXISTS (SELECT 1 FROM doc_vec v WHERE v.model = $m AND v.passage_id = p.id)
                ORDER BY p.id
                """,
                ("$c", name),
                ("$m", spec.Name)
            )
        )
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                var text = reader.GetString(3);
                pending.Add(
                    (
                        reader.GetInt64(0),
                        spec.Document(text, Heading(reader.GetString(1), reader.GetString(2))),
                        text.Length
                    )
                );
            }
        }

        if (pending.Count == 0)
        {
            Console.Error.WriteLine($"collection {name}: {spec.Key} vectors up to date");
            return;
        }

        if (!embedders.TryGetValue(spec, out var embedder))
        {
            embedders[spec] = embedder = Embedder.Load(spec, gpu);
        }

        var sw = Stopwatch.StartNew();
        const int slice = 1024;
        var done = 0;
        long characters = 0;
        for (var from = 0; from < pending.Count; from += slice)
        {
            var part = pending.GetRange(from, Math.Min(slice, pending.Count - from));
            var tokens = new int[part.Count][];
            Parallel.For(
                0,
                part.Count,
                new ParallelOptions { MaxDegreeOfParallelism = Embedder.Threads },
                i => tokens[i] = embedder.Encode(part[i].Text, spec.MaxTokens)
            );
            var vectors = new float[part.Count * spec.Dim];
            embedder.EmbedMany(tokens, vectors);

            using var tx = c.BeginTransaction();
            using var insert = Db.Command(
                c,
                "INSERT OR REPLACE INTO doc_vec(model, passage_id, v) VALUES($m, $id, $v)",
                ("$m", spec.Name),
                ("$id", 0L),
                ("$v", Array.Empty<byte>())
            );
            for (var i = 0; i < part.Count; i++)
            {
                insert.Parameters["$id"].Value = part[i].Id;
                insert.Parameters["$v"].Value = MemoryMarshal
                    .AsBytes(vectors.AsSpan(i * spec.Dim, spec.Dim))
                    .ToArray();
                insert.ExecuteNonQuery();
            }

            tx.Commit();
            done += part.Count;
            characters += part.Sum(p => (long)p.Characters);
            Console.Error.WriteLine(
                $"  {name} {spec.Key}: embedded {done} / {pending.Count} in {sw.Elapsed.TotalSeconds:F0} s, "
                    + $"{done / Math.Max(sw.Elapsed.TotalSeconds, 0.001):F1} passages/s, "
                    + $"{characters / Math.Max(sw.Elapsed.TotalSeconds, 0.001):F0} chars/s"
            );
        }

        Console.Error.WriteLine(
            $"collection {name}: {spec.Key} embedded {pending.Count} passages in {sw.Elapsed.TotalSeconds:F1} s"
        );
    }

    /// <summary>
    ///     Top k passages of one collection or all: each model's cosine ranking and the BM25 ranking, fused by RRF
    ///     over each leg's top max(3k, 60) (the BM25 leg weighted by RankFusion.LexicalWeight). Null when nothing is indexed.
    /// </summary>
    public static List<Hit>? Hits(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        string? collection,
        bool lexical,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        if (!SearchDatabase.Exists(root))
        {
            Console.Error.WriteLine(
                "no document collections — run: memfind collection add <name> <folder>, then memfind index --docs"
            );
            return null;
        }

        using var c = SearchDatabase.Open(root, false);
        if (
            !SearchDatabase.Ready(c)
            || Convert.ToInt64(
                Db.Scalar(
                    c,
                    "SELECT count(*) FROM doc_passages WHERE $c IS NULL OR collection = $c",
                    ("$c", collection)
                ),
                CultureInfo.InvariantCulture
            ) == 0
        )
        {
            Console.Error.WriteLine(
                collection is null
                    ? "no document passages — run: memfind index --docs"
                    : $"no passages in collection {collection} — run: memfind index --collection {collection}"
            );
            return null;
        }

        // Each leg ranks at least 60 candidates: with only 3k, a passage that one leg places first could lose to
        // any passage two legs both list near the bottom, and the result changed with -k.
        var pool = Math.Max(3 * k, 60);
        var legs = new List<(string Name, float Weight, List<(long Id, float Score)> Ranked)>();
        foreach (var spec in specs)
        {
            var count = Convert.ToInt64(
                Db.Scalar(c, "SELECT count(*) FROM doc_vec WHERE model = $m", ("$m", spec.Name)),
                CultureInfo.InvariantCulture
            );
            if (count == 0)
            {
                Console.Error.WriteLine(
                    $"no {spec.Key} vectors for documents — run: memfind index --docs --model {spec.Key}"
                );
                continue;
            }

            Embedder.Preload(embedders, spec);
        }

        foreach (var spec in specs)
        {
            if (!embedders.ContainsKey(spec) && !Embedder.QueryVectors.ContainsKey(spec))
            {
                continue;
            }

            var q = Embedder.QueryVector(embedders, spec, query);
            legs.Add((spec.Key, 1f, Scan(c, spec, q, collection, pool)));
        }

        if (lexical && SearchDatabase.Match(query) is { } match)
        {
            legs.Add(("fts", RankFusion.LexicalWeight, Lexical(c, match, collection, pool)));
        }

        if (legs.Count == 0)
        {
            return null;
        }

        if (legs.Count == 1)
        {
            return legs[0].Ranked.Take(k).Select(r => new Hit(r.Id, r.Score, null)).ToList();
        }

        var fused = new RankFusion<long, long>();
        foreach (var (name, weight, ranked) in legs)
        {
            for (var rank = 1; rank <= ranked.Count; rank++)
            {
                var (id, score) = ranked[rank - 1];
                fused.Add(id, id, name, score, rank, weight);
            }
        }

        return fused
            .Values.OrderByDescending(h => h.Score)
            .ThenBy(h => h.Item)
            .Take(k)
            .Select(h => new Hit(h.Item, h.Score, h.Legs))
            .ToList();
    }

    /// <summary>Cosine top n over the model's passage vectors, read straight from SQLite's page cache.</summary>
    private static List<(long Id, float Score)> Scan(
        SqliteConnection c,
        ModelSpec spec,
        float[] q,
        string? collection,
        int n
    )
    {
        var sql = collection is null
            ? "SELECT passage_id, v FROM doc_vec WHERE model = ?1"
            : "SELECT v.passage_id, v.v FROM doc_vec v JOIN doc_passages p ON p.id = v.passage_id WHERE v.model = ?1 AND p.collection = ?2";
        var db = c.Handle!;
        if (raw.sqlite3_prepare_v2(db, sql, out var stmt) != raw.SQLITE_OK)
        {
            throw new InvalidOperationException(raw.sqlite3_errmsg(db).utf8_to_string());
        }

        var top = new PriorityQueue<long, float>();
        try
        {
            raw.sqlite3_bind_text(stmt, 1, spec.Name);
            if (collection is not null)
            {
                raw.sqlite3_bind_text(stmt, 2, collection);
            }

            while (raw.sqlite3_step(stmt) == raw.SQLITE_ROW)
            {
                var blob = raw.sqlite3_column_blob(stmt, 1);
                if (blob.Length != spec.Dim * sizeof(float))
                {
                    continue;
                }

                var score = TensorPrimitives.Dot(q.AsSpan(), MemoryMarshal.Cast<byte, float>(blob));
                if (top.Count < n)
                {
                    top.Enqueue(raw.sqlite3_column_int64(stmt, 0), score);
                }
                else if (top.TryPeek(out _, out var lowest) && score > lowest)
                {
                    top.EnqueueDequeue(raw.sqlite3_column_int64(stmt, 0), score);
                }
            }
        }
        finally
        {
            raw.sqlite3_finalize(stmt);
        }

        var list = new List<(long, float)>(top.Count);
        while (top.TryDequeue(out var id, out var score))
        {
            list.Add((id, score));
        }

        list.Reverse();
        return list;
    }

    /// <summary>BM25 top n; the heading column (title and heading path) weighs twice the body.</summary>
    private static List<(long Id, float Score)> Lexical(
        SqliteConnection c,
        string match,
        string? collection,
        int n
    )
    {
        var list = new List<(long, float)>();
        using var command = Db.Command(
            c,
            collection is null
                ? "SELECT rowid, bm25(doc_fts, 2.0, 1.0) AS s FROM doc_fts WHERE doc_fts MATCH $q ORDER BY s LIMIT $n"
                : """
                SELECT doc_fts.rowid, bm25(doc_fts, 2.0, 1.0) AS s FROM doc_fts JOIN doc_passages p ON p.id = doc_fts.rowid
                WHERE doc_fts MATCH $q AND p.collection = $c ORDER BY s LIMIT $n
                """,
            ("$q", match),
            ("$n", n),
            ("$c", collection)
        );
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            list.Add((reader.GetInt64(0), (float)-reader.GetDouble(1)));
        }

        return list;
    }

    public static int Search(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        string? collection,
        bool lexical,
        bool json,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        Stream stdout
    )
    {
        if (collection is not null && Collections(root, collection).Count == 0)
        {
            Console.Error.WriteLine($"no collection {collection} — see: memfind collection list");
            return 1;
        }

        var hits = Hits(root, specs, query, k, collection, lexical, embedders);
        if (hits is null)
        {
            return 1;
        }

        var rows = Rows(root, hits);
        if (json)
        {
            foreach (var row in rows)
            {
                JsonSerializer.Serialize(stdout, row, Ctx.Default.DocHit);
                stdout.WriteByte((byte)'\n');
            }

            return 0;
        }

        var nameWidth = rows.Count == 0 ? 0 : rows.Max(r => r.Collection.Length);
        foreach (var (row, hit) in rows.Zip(hits))
        {
            Console.WriteLine(
                $"{row.Score:F3}  doc     {row.Collection.PadRight(nameWidth)}   {row.Captured, -10}   {row.Title}"
                    + (hit.Legs is null ? "" : $"   [{RankFusion.Describe(hit.Legs)}]")
            );
            if (row.Heading.Length > 0)
            {
                Console.WriteLine($"       {Truncate(row.Heading, 160)}");
            }

            Console.WriteLine(
                $"       {row.File}:{row.LineFrom}   (lines {row.LineFrom}-{row.LineTo})"
            );
            if (row.SourceUrl.Length > 0)
            {
                Console.WriteLine($"       {row.SourceUrl}");
            }

            Console.WriteLine($"       {Truncate(row.Text, 160)}");
        }

        return 0;
    }

    internal static List<DocHit> Rows(string root, List<Hit> hits)
    {
        var rows = new List<DocHit>(hits.Count);
        using var c = SearchDatabase.Open(root, false);
        using var command = Db.Command(
            c,
            """
            SELECT p.collection, col.root, f.path, p.line_from, p.line_to, p.heading, p.text, f.title, f.publisher,
                   f.source_url, f.captured, f.last_updated, f.source_page, f.source_file, f.topic
            FROM doc_passages p JOIN doc_files f ON f.id = p.file_id JOIN collections col ON col.name = p.collection
            WHERE p.id = $id
            """,
            ("$id", 0L)
        );
        foreach (var hit in hits)
        {
            command.Parameters["$id"].Value = hit.Id;
            using var reader = command.ExecuteReader();
            if (!reader.Read())
            {
                continue;
            }

            string S(int i)
            {
                return reader.GetString(i);
            }

            rows.Add(
                new DocHit(
                    "doc",
                    Math.Round(hit.Score, 4),
                    S(0),
                    Path.GetFullPath(Path.Combine(S(1), S(2))),
                    S(2),
                    reader.GetInt32(3),
                    reader.GetInt32(3),
                    reader.GetInt32(4),
                    S(5),
                    S(7),
                    S(8),
                    S(9),
                    S(10),
                    Null(S(11)),
                    Null(S(12)),
                    Null(S(13)),
                    Null(S(14)),
                    S(6),
                    HitLeg.From(hit.Legs)
                )
            );
        }

        return rows;
    }

    private static string? Null(string s)
    {
        return s.Length == 0 ? null : s;
    }

    /// <summary>`memfind show` for a document anchor: the passage holding that line, with c passages either side.</summary>
    public static int Show(
        string root,
        string path,
        long line,
        int context,
        bool json,
        Stream stdout
    )
    {
        if (!SearchDatabase.Exists(root))
        {
            Console.Error.WriteLine($"{path} is not in an indexed collection");
            return 1;
        }

        var full = Path.GetFullPath(path);
        using var c = SearchDatabase.Open(root, false);
        long fileId = 0;
        string relative = "",
            title = "",
            url = "",
            captured = "",
            file = "";
        using (
            var command = Db.Command(
                c,
                "SELECT f.id, col.root, f.path, f.title, f.source_url, f.captured FROM doc_files f JOIN collections col ON col.name = f.collection"
            )
        )
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                var candidate = Path.GetFullPath(
                    Path.Combine(reader.GetString(1), reader.GetString(2))
                );
                if (!Paths.Comparer.Equals(candidate, full))
                {
                    continue;
                }

                (fileId, relative, title, url, captured, file) = (
                    reader.GetInt64(0),
                    reader.GetString(2),
                    reader.GetString(3),
                    reader.GetString(4),
                    reader.GetString(5),
                    candidate
                );
                break;
            }
        }

        if (fileId == 0)
        {
            Console.Error.WriteLine($"{path} is not in an indexed collection");
            return 1;
        }

        var passages = new List<(int From, int To, string Heading)>();
        using (
            var command = Db.Command(
                c,
                "SELECT line_from, line_to, heading FROM doc_passages WHERE file_id = $f ORDER BY line_from",
                ("$f", fileId)
            )
        )
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                passages.Add((reader.GetInt32(0), reader.GetInt32(1), reader.GetString(2)));
            }
        }

        var at = passages.FindIndex(p => p.From <= line && line <= p.To);
        if (at < 0)
        {
            Console.Error.WriteLine($"line {line} of {path} is not in an indexed passage");
            return 1;
        }

        var lines = File.Exists(file) ? File.ReadAllLines(file) : [];
        var from = Math.Max(0, at - context);
        var to = Math.Min(passages.Count - 1, at + context);
        if (!json)
        {
            Console.WriteLine($"{title}   captured {captured}   {url}");
        }

        for (var i = from; i <= to; i++)
        {
            var (a, b, heading) = passages[i];
            var text = string.Join('\n', lines.Skip(a - 1).Take(b - a + 1));
            if (json)
            {
                JsonSerializer.Serialize(
                    stdout,
                    new ShownPassage(relative, a, b, heading, i == at, text),
                    Ctx.Default.ShownPassage
                );
                stdout.WriteByte((byte)'\n');
                continue;
            }

            Console.WriteLine();
            Console.WriteLine($"{(i == at ? ">>>" : "---")} lines {a}-{b}  {heading}");
            Console.WriteLine(text);
        }

        return 0;
    }

    private static string Truncate(string s, int max)
    {
        s = string.Join(' ', s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
        return s.Length <= max
            ? s
            : s[..(char.IsHighSurrogate(s[max - 1]) ? max - 1 : max)] + "...";
    }

    internal sealed record Hit(long Id, float Score, List<RankFusion.Leg>? Legs);
}
