using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Chats;

internal static class ChatIndex
{
    private const int ReaderBusyMs = 200;
    private const int HashBytes = 32;

    public static ChatState LoadState(string root, ModelSpec spec)
    {
        if (!SearchDatabase.Exists(root))
        {
            return new ChatState();
        }

        using var db = SearchDatabase.Open(root, false, ReaderBusyMs);
        return SearchDatabase.Ready(db) ? LoadState(db, spec) : new ChatState();
    }

    private static ChatState LoadState(SqliteConnection db, ModelSpec spec)
    {
        ChatState state;
        using (var command = Db.Command(db, """
            SELECT dim, include_agents, sources FROM chat_vector_models WHERE model = $model
            """, ("$model", spec.Name)))
        using (var reader = command.ExecuteReader())
        {
            if (!reader.Read())
            {
                return new ChatState();
            }

            state = new ChatState
            {
                Model = spec.Name,
                Dim = reader.GetInt32(0),
                IncludeAgents = reader.GetBoolean(1),
                Sources = (TranscriptSources)reader.GetInt32(2),
            };
        }

        using var files = Db.Command(db, """
            SELECT id, path, file_size, length, lines, last_write, prefix_hash, items_count
            FROM chat_vector_files WHERE model = $model ORDER BY id
            """, ("$model", spec.Name));
        using var rows = files.ExecuteReader();
        while (rows.Read())
        {
            state.Files.Add(new ChatFileState(
                rows.GetInt64(0),
                rows.GetString(1),
                rows.GetInt64(2),
                rows.GetInt64(3),
                rows.GetInt64(4),
                rows.GetString(5),
                (byte[])rows.GetValue(6),
                rows.GetInt32(7)
            ));
        }

        return state;
    }

    public static bool Ready(string root, ModelSpec spec)
    {
        if (!SearchDatabase.Exists(root))
        {
            return false;
        }

        using var db = SearchDatabase.Open(root, false, ReaderBusyMs);
        return Ready(db, spec);
    }

    public static bool Ready(SqliteConnection db, ModelSpec spec)
    {
        return SearchDatabase.Ready(db) && (long)Db.Scalar(db, """
            SELECT EXISTS (
                SELECT 1 FROM chat_vector_files f
                JOIN chat_vector_models m ON m.model = f.model
                WHERE f.model = $model AND m.dim = $dim AND f.items_count > 0
            )
            """, ("$model", spec.Name), ("$dim", spec.Dim))! != 0;
    }

    public static (long Items, long VectorBytes) Stats(string root, ModelSpec spec)
    {
        if (!SearchDatabase.Exists(root))
        {
            return (0, 0);
        }

        using var db = SearchDatabase.Open(root, false, ReaderBusyMs);
        if (!SearchDatabase.Ready(db))
        {
            return (0, 0);
        }

        var items = (long)Db.Scalar(db, """
            SELECT COALESCE(SUM(f.items_count), 0) FROM chat_vector_files f
            JOIN chat_vector_models m ON m.model = f.model
            WHERE f.model = $model AND m.dim = $dim
            """, ("$model", spec.Name), ("$dim", spec.Dim))!;
        return (items, items * spec.Dim * sizeof(float));
    }

    public static int Build(
        string root,
        bool rebuild,
        bool includeAgents,
        TranscriptSources sources,
        ModelSpec spec,
        bool gpu
    )
    {
        var roots = new List<string>();
        if (sources.HasFlag(TranscriptSources.Claude))
        {
            roots.Add(Paths.ClaudeProjects);
        }

        if (sources.HasFlag(TranscriptSources.Codex))
        {
            roots.Add(Paths.CodexSessions);
        }

        if (!roots.Any(Directory.Exists))
        {
            Console.Error.WriteLine($"transcripts not found: {string.Join(", ", roots)}");
            return 1;
        }

        var total = Stopwatch.StartNew();
        using var db = SearchDatabase.Open(root, true);
        var state = LoadState(db, spec);
        if (state.Model.Length > 0 && (state.Dim != spec.Dim
            || state.IncludeAgents != includeAgents || state.Sources != sources))
        {
            Console.Error.WriteLine(
                $"chats index was built with model={state.Model} includeAgents={state.IncludeAgents} "
                    + $"sources={state.Sources} — rebuilding"
            );
            rebuild = true;
        }

        var known = rebuild
            ? new Dictionary<string, ChatFileState>(Paths.Comparer)
            : state.Files.ToDictionary(file => file.Path, Paths.Comparer);
        var files = roots
            .SelectMany(path => TranscriptFiles.Discover(path, includeAgents))
            .Select(Path.GetFullPath)
            .Distinct(Paths.Comparer)
            .Where(path => includeAgents || !Transcript.Inspect(path).Agent)
            .OrderBy(path => path, Paths.Comparer);
        var work = new List<ChatFileWork>();
        var present = new HashSet<string>(Paths.Comparer);
        var skipped = 0;

        foreach (var path in files)
        {
            present.Add(path);
            var item = PlanFile(path, known.GetValueOrDefault(path));
            if (item is null)
            {
                skipped++;
                continue;
            }

            work.Add(item);
        }

        var removed = known.Values.Where(file => !present.Contains(file.Path)).Select(file => file.Id).ToList();
        using var embedder = work.Count > 0 ? Embedder.Load(spec, gpu) : null;
        var parse = Stopwatch.StartNew();
        var prepared = new PreparedChatFile?[work.Count];
        Parallel.For(
            0,
            work.Count,
            new ParallelOptions { MaxDegreeOfParallelism = Embedder.Threads },
            i => prepared[i] = PrepareFile(work[i], embedder, includeAgents)
        );
        parse.Stop();
        for (var i = 0; i < work.Count; i++)
        {
            if (prepared[i] is null)
            {
                Console.Error.WriteLine($"transcript changed while indexing: {work[i].Path} — will retry next index");
            }
        }

        var results = prepared.OfType<PreparedChatFile>().ToArray();
        var replaced = results.Count(file => file.Work.Old != null && file.Work.From == 0);
        if (removed.Count + replaced > 0)
        {
            Console.Error.WriteLine($"re-indexing {removed.Count + replaced} changed/removed transcript(s)");
        }

        var items = results.SelectMany(result => result.Items).ToList();
        var users = items.Count(i => i.Role == "user");
        Console.Error.WriteLine(
            $"read {results.Length} file(s) ({skipped} unchanged), {results.Sum(result => result.Lines - result.Work.FromLine)} lines, kept {items.Count} items "
                + $"(user {users}, assistant {items.Count - users}) — parse+tokenize {parse.Elapsed.TotalSeconds:F1} s"
        );
        float[] vectors = [];
        if (items.Count > 0)
        {
            vectors = Embed(embedder!, spec, items);
        }

        if (rebuild || state.Model.Length == 0 || results.Length > 0 || removed.Count > 0)
        {
            Publish(db, spec, includeAgents, sources, rebuild, removed, results, vectors);
        }

        var totalItems = (rebuild ? 0 : known.Values.Where(file => present.Contains(file.Path)).Sum(file => (long)file.ItemsCount))
            - results.Where(file => file.Work.Old != null && file.Work.From == 0).Sum(file => (long)file.Work.Old!.ItemsCount)
            + items.Count;
        var recordCount = (rebuild ? 0 : known.Values.Count(file => present.Contains(file.Path)))
            + results.Count(file => file.Work.Old == null);
        Console.Error.WriteLine(
            $"chats: {totalItems} items, {recordCount} file record(s), "
                + $"{totalItems * spec.Dim * sizeof(float) / 1048576} MB vectors in {total.Elapsed.TotalSeconds:F1} s"
        );
        return 0;
    }

    internal static ChatFileWork? PlanFile(string path, ChatFileState? old)
    {
        var info = new FileInfo(path);
        if (!info.Exists)
        {
            return null;
        }

        var size = info.Length;
        var lastWrite = info.LastWriteTimeUtc.ToString("o", CultureInfo.InvariantCulture);
        if (old?.FileSize == size && old.LastWriteUtc == lastWrite)
        {
            return null;
        }

        var compressed = TranscriptFiles.IsCompressed(path);
        var append = old is { Length: > 0, PrefixHash.Length: HashBytes }
            && size > old.FileSize
            && !compressed;
        return new ChatFileWork(path, old, append ? old!.Length : 0, append ? old!.Lines : 0, size, lastWrite, compressed);
    }

    internal static PreparedChatFile? PrepareFile(ChatFileWork work, Embedder? embedder, bool includeAgents)
    {
        if (!work.Compressed)
        {
            try
            {
                var before = Fingerprint(work.Path, work.From, work.Size);
                if (work.From > 0 && !before.Prefix.AsSpan().SequenceEqual(work.Old!.PrefixHash))
                {
                    work = work with { From = 0, FromLine = 0 };
                }

                var result = TranscriptIndexing.ParseFile(
                    work.Path, work.Path, work.From, work.FromLine, embedder, includeAgents, work.Size
                );
                var after = Fingerprint(work.Path, result.Consumed, work.Size);
                if (!before.Snapshot.AsSpan().SequenceEqual(after.Snapshot))
                {
                    return null;
                }

                return new PreparedChatFile(work, result.Consumed, work.FromLine + result.Lines, after.Prefix, result.Items);
            }
            catch (IOException exception) when (exception is FileNotFoundException or DirectoryNotFoundException or EndOfStreamException)
            {
                return null;
            }
        }

        for (var attempt = 0; attempt < 2; attempt++)
        {
            try
            {
                var result = TranscriptIndexing.ParseFile(work.Path, work.Path, 0, 0, embedder, includeAgents);
                if (!ChangedSincePlan(work))
                {
                    return new PreparedChatFile(work, work.Size, result.Lines, [], result.Items);
                }
            }
            catch (Exception exception) when ((exception is IOException or ZstdSharp.ZstdException) && ChangedSincePlan(work))
            {
                // An archive replaced while it was being read may fail decompression before EOF.
            }

            var retry = PlanFile(work.Path, work.Old);
            if (retry is null)
            {
                break;
            }

            work = retry;
        }

        return null;
    }

    private static bool ChangedSincePlan(ChatFileWork work)
    {
        var info = new FileInfo(work.Path);
        return !info.Exists || info.Length != work.Size
            || info.LastWriteTimeUtc.ToString("o", CultureInfo.InvariantCulture) != work.LastWrite;
    }

    private static (byte[] Prefix, byte[] Snapshot) Fingerprint(string path, long prefix, long size)
    {
        using var file = TranscriptFiles.Open(path);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = ArrayPool<byte>.Shared.Rent(1 << 16);
        try
        {
            Read(prefix);
            var prefixHash = hash.GetCurrentHash();
            if (prefix == size)
            {
                return (prefixHash, prefixHash);
            }

            Read(size - prefix);
            return (prefixHash, hash.GetHashAndReset());
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }

        void Read(long remaining)
        {
            while (remaining > 0)
            {
                var count = (int)Math.Min(remaining, buffer.Length);
                file.ReadExactly(buffer.AsSpan(0, count));
                hash.AppendData(buffer.AsSpan(0, count));
                remaining -= count;
            }
        }
    }

    private static float[] Embed(Embedder embedder, ModelSpec spec, List<ChatItem> items)
    {
        var tokens = items.Select(item => item.Tokens).ToArray();
        var vectors = new float[(long)items.Count * spec.Dim];
        var embed = Stopwatch.StartNew();
        var reportedAt = TimeSpan.Zero;
        long reportedCharacters = 0;
        var characters = items.Select(item => item.Characters).ToArray();
        embedder.EmbedMany(
            tokens,
            vectors,
            (done, chars) =>
            {
                if (embed.Elapsed - reportedAt < TimeSpan.FromSeconds(10) && done < items.Count)
                {
                    return;
                }

                var rate =
                    (chars - reportedCharacters)
                    / Math.Max((embed.Elapsed - reportedAt).TotalSeconds, 0.001);
                reportedAt = embed.Elapsed;
                reportedCharacters = chars;
                Console.Error.WriteLine(
                    $"  embedded {done} / {items.Count} in {embed.Elapsed.TotalSeconds:F0} s, "
                        + $"{rate:F0} chars/s (average {chars / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0} chars/s)"
                );
            },
            characters
        );
        embed.Stop();
        Console.Error.WriteLine(
            $"embedded {items.Count} items in {embed.Elapsed.TotalSeconds:F1} s "
                + $"({items.Count / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0} items/s, "
                + $"{characters.Sum(c => (long)c) / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0} chars/s, "
                + $"1 session x {embedder.IntraOpThreads} intra-op threads)"
        );
        return vectors;
    }

    internal sealed record ChatFileWork(
        string Path, ChatFileState? Old, long From, long FromLine, long Size, string LastWrite, bool Compressed
    );

    internal sealed record PreparedChatFile(
        ChatFileWork Work, long Length, long Lines, byte[] PrefixHash, List<ChatItem> Items
    );

    internal static void Publish(
        SqliteConnection db,
        ModelSpec spec,
        bool includeAgents,
        TranscriptSources sources,
        bool rebuild,
        IReadOnlyList<long> removed,
        IReadOnlyList<PreparedChatFile> files,
        ReadOnlySpan<float> vectors
    )
    {
        if (files.Sum(file => (long)file.Items.Count) * spec.Dim != vectors.Length)
        {
            throw new ArgumentException("Chat vector count differs from item count", nameof(vectors));
        }

        using var tx = db.BeginTransaction();
        if (rebuild)
        {
            Db.Exec(db, """
                DELETE FROM chat_vectors WHERE file_id IN (
                    SELECT id FROM chat_vector_files WHERE model = $model
                )
                """, ("$model", spec.Name));
            Db.Exec(db, "DELETE FROM chat_vector_files WHERE model = $model", ("$model", spec.Name));
        }

        foreach (var id in removed)
        {
            Db.Exec(db, "DELETE FROM chat_vectors WHERE file_id = $id", ("$id", id));
            Db.Exec(db, "DELETE FROM chat_vector_files WHERE id = $id", ("$id", id));
        }

        Db.Exec(db, """
            INSERT INTO chat_vector_models(model, dim, include_agents, sources) VALUES ($model, $dim, $agents, $sources)
            ON CONFLICT(model) DO UPDATE SET dim = excluded.dim, include_agents = excluded.include_agents, sources = excluded.sources
            """, ("$model", spec.Name), ("$dim", spec.Dim), ("$agents", includeAgents), ("$sources", (int)sources));

        using var insert = Db.Command(db, """
            INSERT INTO chat_vectors(file_id, line, chunk, source, session, cwd, role, ts, uuid, preview, vec)
            VALUES ($id, $line, $chunk, $source, $session, $cwd, $role, $ts, $uuid, $preview, $vec)
            """,
            ("$id", 0L), ("$line", 0L), ("$chunk", 0), ("$source", ""), ("$session", ""), ("$cwd", ""),
            ("$role", ""), ("$ts", ""), ("$uuid", ""), ("$preview", ""), ("$vec", Array.Empty<byte>()));
        insert.Transaction = tx;
        insert.Prepare();
        var bytes = new byte[spec.Dim * sizeof(float)];
        insert.Parameters["$vec"].Value = bytes;
        var offset = 0;

        foreach (var file in files)
        {
            var work = file.Work;
            var old = work.Old;
            if (old != null && work.From == 0)
            {
                Db.Exec(db, "DELETE FROM chat_vectors WHERE file_id = $id", ("$id", old.Id));
            }

            var count = file.Items.Count + (work.From > 0 ? old!.ItemsCount : 0);
            var id = (long)Db.Scalar(db, """
                INSERT INTO chat_vector_files(id, model, path, file_size, length, lines, last_write, prefix_hash, items_count)
                VALUES ($id, $model, $path, $size, $length, $lines, $stamp, $hash, $count)
                ON CONFLICT(id) DO UPDATE SET path = excluded.path, file_size = excluded.file_size, length = excluded.length,
                    lines = excluded.lines, last_write = excluded.last_write, prefix_hash = excluded.prefix_hash, items_count = excluded.items_count
                RETURNING id
                """, ("$id", old?.Id), ("$model", spec.Name), ("$path", work.Path), ("$size", work.Size),
                ("$length", file.Length), ("$lines", file.Lines), ("$stamp", work.LastWrite),
                ("$hash", file.PrefixHash), ("$count", count))!;
            insert.Parameters["$id"].Value = id;
            foreach (var item in file.Items)
            {
                insert.Parameters["$line"].Value = item.Line;
                insert.Parameters["$chunk"].Value = item.Chunk;
                insert.Parameters["$source"].Value = item.Source;
                insert.Parameters["$session"].Value = item.Session;
                insert.Parameters["$cwd"].Value = item.Cwd;
                insert.Parameters["$role"].Value = item.Role;
                insert.Parameters["$ts"].Value = item.Ts;
                insert.Parameters["$uuid"].Value = item.Uuid;
                insert.Parameters["$preview"].Value = item.Preview;
                MemoryMarshal.AsBytes(vectors.Slice(offset, spec.Dim)).CopyTo(bytes);
                insert.ExecuteNonQuery();
                offset += spec.Dim;
            }
        }

        tx.Commit();
    }

    private static List<Row>? Rows(
        string root,
        ModelSpec spec,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        if (!SearchDatabase.Exists(root))
        {
            Console.Error.WriteLine($"no {spec.Key} chat index — run: memfind index --model {spec.Key} --chats-only");
            return null;
        }

        using var db = SearchDatabase.Open(root, false, ReaderBusyMs);
        if (!Ready(db, spec))
        {
            Console.Error.WriteLine($"no {spec.Key} chat index — run: memfind index --model {spec.Key} --chats-only");
            return null;
        }

        Embedder.Preload(embedders, spec);
        var q = Embedder.QueryVector(embedders, spec, query);
        SqliteVectors.Initialize(db, "chat_vectors", "vec", spec.Dim);
        using var command = Db.Command(db, """
            SELECT v.distance, f.path, r.line, r.chunk, r.source, r.session, r.cwd, r.role, r.ts, r.uuid, r.preview
            FROM vector_full_scan('chat_vectors', 'vec', $q) v
            CROSS JOIN chat_vectors r ON r.id = v.rowid
            CROSS JOIN chat_vector_files f ON f.id = r.file_id
            WHERE f.model = $model
            ORDER BY v.distance, r.id
            LIMIT $k
            """, ("$q", MemoryMarshal.AsBytes(q.AsSpan()).ToArray()), ("$model", spec.Name), ("$k", k));
        using var reader = command.ExecuteReader();
        var rows = new List<Row>();
        while (reader.Read())
        {
            rows.Add(MakeRow(
                reader.GetString(4),
                (float)(1d - reader.GetDouble(0)),
                reader.GetString(1),
                reader.GetInt64(2),
                reader.GetString(9),
                reader.GetInt32(3),
                reader.GetString(5),
                reader.GetString(6),
                reader.GetString(7),
                reader.GetString(8),
                reader.GetString(10)
            ));
        }

        return rows;
    }

    internal static Row MakeRow(
        string source,
        float score,
        string file,
        long line,
        string uuid,
        int chunk,
        string session,
        string cwd,
        string role,
        string ts,
        string text
    )
    {
        var time = DateTimeOffset.TryParse(ts, out var parsed)
            ? parsed.ToLocalTime().ToString("yyyy-MM-dd HH:mm")
            : ts;
        return new Row(
            source,
            score,
            file,
            line,
            uuid,
            chunk,
            session,
            cwd,
            role,
            ts,
            Path.GetFileName(cwd),
            session.Length >= 8 ? session[..8] : session,
            time,
            text
        );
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
            foreach (var (row, score, legs) in hits)
            {
                var hit = new ChatHit(
                    row.Source,
                    Math.Round(score, 4),
                    row.Path,
                    row.Line,
                    row.Uuid,
                    row.Chunk,
                    row.Session,
                    row.Cwd,
                    row.Role,
                    row.Ts,
                    row.Text,
                    HitLeg.From(legs)
                );
                JsonSerializer.Serialize(stdout, hit, Ctx.Default.ChatHit);
                stdout.WriteByte((byte)'\n');
            }

            return 0;
        }

        Print(hits);
        return 0;
    }

    /// <summary>
    ///     The top k chat items: one model's cosines, or the RRF fusion of each leg's top 3k (with legs). With
    ///     <paramref name="lexical" /> the BM25 ranking of the full text is one more leg, weighted by
    ///     RankFusion.LexicalWeight.
    /// </summary>
    public static List<(Row Row, float Score, List<RankFusion.Leg>? Legs)>? Hits(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        bool lexical = false
    )
    {
        var text = lexical ? ChatTextIndex.Search(root, query, 3 * k) : [];
        if (specs.Length == 1 && text.Count == 0)
        {
            return Rows(root, specs[0], query, k, embedders)
                ?.Select(r => (r, r.Score, (List<RankFusion.Leg>?)null))
                .ToList();
        }

        var fused = new RankFusion<(string Path, long Line, int Chunk), Row>();
        var legs = 0;

        foreach (var spec in specs)
        {
            var rows = Rows(root, spec, query, 3 * k, embedders);
            if (rows is null)
            {
                continue;
            }

            legs++;

            for (var rank = 1; rank <= rows.Count; rank++)
            {
                var row = rows[rank - 1];
                var key = (row.Path, row.Line, row.Chunk);
                fused.Add(key, row, spec.Key, row.Score, rank, 1f);
            }
        }

        if (legs == 0)
        {
            return null;
        }

        for (var rank = 1; rank <= text.Count; rank++)
        {
            var row = text[rank - 1];
            var key = (row.Path, row.Line, row.Chunk);
            fused.Add(key, row, "fts", row.Score, rank, RankFusion.LexicalWeight);
        }

        return fused
            .Values.OrderByDescending(h => h.Score)
            .ThenBy(h => h.Item.Path, StringComparer.Ordinal)
            .ThenBy(h => h.Item.Line)
            .Take(k)
            .Select(h => (h.Item, h.Score, (List<RankFusion.Leg>?)h.Legs))
            .ToList();
    }

    private static void Print(List<(Row Row, float Score, List<RankFusion.Leg>? Legs)> hits)
    {
        var roleWidth = hits.Count == 0 ? 0 : hits.Max(h => h.Row.Role.Length);
        var slugWidth = hits.Count == 0 ? 0 : hits.Max(h => h.Row.Slug.Length);

        foreach (var (row, score, legs) in hits)
        {
            Console.WriteLine(
                $"{score:F3}  {row.Source, -6}  {row.Time}  {row.Role.PadRight(roleWidth)}   {row.Slug.PadRight(slugWidth)}   {row.ShortSession}"
                    + (legs is null ? "" : $"   [{RankFusion.Describe(legs)}]")
            );
            Console.WriteLine($"       {row.Path}:{row.Line}");
            Console.WriteLine($"       {Truncate(row.Text, 160)}");
        }
    }

    private static string Truncate(string s, int max)
    {
        s = s.Replace('\n', ' ').Replace('\r', ' ').Replace('\t', ' ').Trim();
        while (s.Contains("  ", StringComparison.Ordinal))
        {
            s = s.Replace("  ", " ", StringComparison.Ordinal);
        }

        return s.Length <= max ? s : s[..max] + "...";
    }

    internal readonly record struct Row(
        string Source,
        float Score,
        string Path,
        long Line,
        string Uuid,
        int Chunk,
        string Session,
        string Cwd,
        string Role,
        string Ts,
        string Slug,
        string ShortSession,
        string Time,
        string Text
    );
}
