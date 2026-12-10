using System.Buffers;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Chats;

internal static class ChatIndex
{
    private const int ReaderBusyMs = 200;
    private const int HashBytes = 32;

    /// <summary>Candidates the prefix scan passes to the full-vector ranking.</summary>
    private const int Candidates = 200;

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
        if (!SearchDatabase.HasModel(db, spec) || SearchDatabase.Setting(db, "include_agents") is not { } agents || SearchDatabase.Setting(db, "sources") is not { } sources)
        {
            return new ChatState();
        }

        var state = new ChatState
        {
            Model = spec.Name,
            Dim = spec.Dim,
            IncludeAgents = agents == "1",
            Sources = (TranscriptSources)int.Parse(sources),
        };
        using var files = Db.Command(
            db,
            """
            SELECT id, path, file_size, length, lines, last_write, prefix_hash, items_count
            FROM chat_files ORDER BY id
            """
        );
        using var rows = files.ExecuteReader();
        while (rows.Read())
        {
            state.Files.Add(
                new ChatFileState(
                    rows.GetInt64(0),
                    rows.GetString(1),
                    rows.GetInt64(2),
                    rows.GetInt64(3),
                    rows.GetInt64(4),
                    rows.GetString(5),
                    (byte[])rows.GetValue(6),
                    rows.GetInt32(7)
                )
            );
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
        return SearchDatabase.Ready(db) && SearchDatabase.HasModel(db, spec) && (long)Db.Scalar(db, "SELECT EXISTS (SELECT 1 FROM chat_files WHERE items_count > 0)")! != 0;
    }

    public static (long Items, long VectorBytes) Stats(string root, ModelSpec spec)
    {
        if (!SearchDatabase.Exists(root))
        {
            return (0, 0);
        }

        using var db = SearchDatabase.Open(root, false, ReaderBusyMs);
        if (!SearchDatabase.Ready(db) || !SearchDatabase.HasModel(db, spec))
        {
            return (0, 0);
        }

        var items = (long)Db.Scalar(db, "SELECT COALESCE(SUM(items_count), 0) FROM chat_files")!;
        return (items, items * spec.Dim);
    }

    public static int Build(string root, bool rebuild, bool includeAgents, TranscriptSources sources, ModelSpec spec, bool gpu)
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
        SearchDatabase.UseModel(db, spec);
        var state = LoadState(db, spec);
        if (state.Model.Length > 0 && (state.Dim != spec.Dim || state.IncludeAgents != includeAgents || state.Sources != sources))
        {
            Console.Error.WriteLine($"chats index was built with model={state.Model} includeAgents={state.IncludeAgents} " + $"sources={state.Sources} — rebuilding");
            rebuild = true;
        }

        var known = rebuild ? new Dictionary<string, ChatFileState>(Paths.Comparer) : state.Files.ToDictionary(file => file.Path, Paths.Comparer);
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
        Parallel.For(0, work.Count, new ParallelOptions { MaxDegreeOfParallelism = Embedder.Threads }, i => prepared[i] = PrepareFile(work[i], embedder, includeAgents));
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
            Db.Exec(db, "PRAGMA wal_checkpoint(TRUNCATE)");
        }

        var totalItems =
            (rebuild ? 0 : known.Values.Where(file => present.Contains(file.Path)).Sum(file => (long)file.ItemsCount))
            - results.Where(file => file.Work.Old != null && file.Work.From == 0).Sum(file => (long)file.Work.Old!.ItemsCount)
            + items.Count;
        var recordCount = (rebuild ? 0 : known.Values.Count(file => present.Contains(file.Path))) + results.Count(file => file.Work.Old == null);
        Console.Error.WriteLine(
            $"chats: {totalItems} items, {recordCount} file record(s), " + $"{totalItems * spec.Dim / 1048576} MB vectors in {total.Elapsed.TotalSeconds:F1} s"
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
        var lastWrite = info.LastWriteTimeUtc.ToString("o");
        if (old?.FileSize == size && old.LastWriteUtc == lastWrite)
        {
            return null;
        }

        var compressed = TranscriptFiles.IsCompressed(path);
        var append = old is { Length: > 0, PrefixHash.Length: HashBytes } && size > old.FileSize && !compressed;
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

                var result = TranscriptIndexing.ParseFile(work.Path, work.Path, work.From, work.FromLine, embedder, includeAgents, work.Size);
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
        return !info.Exists || info.Length != work.Size || info.LastWriteTimeUtc.ToString("o") != work.LastWrite;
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

                var rate = (chars - reportedCharacters) / Math.Max((embed.Elapsed - reportedAt).TotalSeconds, 0.001);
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

    internal sealed record ChatFileWork(string Path, ChatFileState? Old, long From, long FromLine, long Size, string LastWrite, bool Compressed);

    internal sealed record PreparedChatFile(ChatFileWork Work, long Length, long Lines, byte[] PrefixHash, List<ChatItem> Items);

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
        SearchDatabase.UseModel(db, spec);
        SearchDatabase.BumpChatStamp(db);
        if (rebuild)
        {
            Db.Exec(
                db,
                """
                INSERT INTO chat_fts(chat_fts) VALUES ('delete-all');
                DELETE FROM chats;
                DELETE FROM chat_prefix;
                DELETE FROM chat_files;
                """
            );
        }

        foreach (var id in removed)
        {
            Drop(db, id);
            Db.Exec(db, "DELETE FROM chat_files WHERE id = $id", ("$id", id));
        }

        SearchDatabase.Set(db, "include_agents", includeAgents ? "1" : "0");
        SearchDatabase.Set(db, "sources", ((int)sources).ToString());

        using var insert = Db.Command(
            db,
            """
            INSERT INTO chats(file_id, line, chunk, source, session, cwd, role, ts, uuid, preview, vec)
            VALUES ($id, $line, $chunk, $source, $session, $cwd, $role, $ts, $uuid, $preview, $vec)
            RETURNING id
            """,
            ("$id", 0L),
            ("$line", 0L),
            ("$chunk", 0),
            ("$source", ""),
            ("$session", ""),
            ("$cwd", ""),
            ("$role", ""),
            ("$ts", ""),
            ("$uuid", ""),
            ("$preview", ""),
            ("$vec", Array.Empty<byte>())
        );
        insert.Transaction = tx;
        insert.Prepare();
        using var fts = Db.Command(db, "INSERT INTO chat_fts(rowid, text) VALUES ($id, $text)", ("$id", 0L), ("$text", ""));
        fts.Transaction = tx;
        fts.Prepare();
        using var prefix = Db.Command(db, "INSERT INTO chat_prefix(id, vec) VALUES ($id, $vec)", ("$id", 0L), ("$vec", Array.Empty<byte>()));
        prefix.Transaction = tx;
        prefix.Prepare();
        var bytes = new byte[spec.Dim];
        insert.Parameters["$vec"].Value = bytes;
        var head = new byte[SearchDatabase.ChatPrefix];
        prefix.Parameters["$vec"].Value = head;
        var offset = 0;

        foreach (var file in files)
        {
            var work = file.Work;
            var old = work.Old;
            if (old != null && work.From == 0)
            {
                Drop(db, old.Id);
            }

            var count = file.Items.Count + (work.From > 0 ? old!.ItemsCount : 0);
            var id = (long)
                Db.Scalar(
                    db,
                    """
                    INSERT INTO chat_files(id, path, file_size, length, lines, last_write, prefix_hash, items_count)
                    VALUES ($id, $path, $size, $length, $lines, $stamp, $hash, $count)
                    ON CONFLICT(id) DO UPDATE SET path = excluded.path, file_size = excluded.file_size, length = excluded.length,
                        lines = excluded.lines, last_write = excluded.last_write, prefix_hash = excluded.prefix_hash, items_count = excluded.items_count
                    RETURNING id
                    """,
                    ("$id", old?.Id),
                    ("$path", work.Path),
                    ("$size", work.Size),
                    ("$length", file.Length),
                    ("$lines", file.Lines),
                    ("$stamp", work.LastWrite),
                    ("$hash", file.PrefixHash),
                    ("$count", count)
                )!;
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
                SqliteVectors.Quantize(vectors.Slice(offset, spec.Dim), bytes);
                var rowId = (long)insert.ExecuteScalar()!;
                bytes.AsSpan(0, head.Length).CopyTo(head);
                prefix.Parameters["$id"].Value = rowId;
                prefix.ExecuteNonQuery();
                fts.Parameters["$id"].Value = rowId;
                fts.Parameters["$text"].Value = item.Text;
                fts.ExecuteNonQuery();
                offset += spec.Dim;
            }
        }

        tx.Commit();
    }

    private static void Drop(SqliteConnection db, long fileId)
    {
        Db.Exec(db, "DELETE FROM chat_fts WHERE rowid IN (SELECT id FROM chats WHERE file_id = $id)", ("$id", fileId));
        Db.Exec(db, "DELETE FROM chat_prefix WHERE id IN (SELECT id FROM chats WHERE file_id = $id)", ("$id", fileId));
        Db.Exec(db, "DELETE FROM chats WHERE file_id = $id", ("$id", fileId));
    }

    private static List<Row>? Rows(string root, ModelSpec spec, string query, int k, Dictionary<ModelSpec, Task<Embedder>> embedders)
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
        var prefix = SqliteVectors.Quantize(SqliteVectors.Prefix(q, SearchDatabase.ChatPrefix));
        var n = Math.Max(Candidates, k);
        if (ChatPrefixMatrix.Top(root, db, prefix, n) is { } resident)
        {
            return Rerank(db, q, resident, k);
        }

        if (PrefixComplete(db))
        {
            return Rerank(db, q, ScanPrefix(db, prefix, n), k);
        }

        SqliteVectors.Initialize(db, "chats", "vec", spec.Dim);
        using var command = Db.Command(
            db,
            """
            SELECT v.distance, f.path, r.line, r.chunk, r.source, r.session, r.cwd, r.role, r.ts, r.uuid, r.preview
            FROM vector_full_scan('chats', 'vec', $q, $k) v
            CROSS JOIN chats r ON r.id = v.rowid
            CROSS JOIN chat_files f ON f.id = r.file_id
            ORDER BY v.distance, r.id
            LIMIT $k
            """,
            ("$q", SqliteVectors.Quantize(q)),
            ("$k", k)
        );
        using var reader = command.ExecuteReader();
        var rows = new List<Row>();
        while (reader.Read())
        {
            rows.Add(
                MakeRow(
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
                )
            );
        }

        return rows;
    }

    /// <summary>Whether every chats row has its chat_prefix row; rows written around Publish leave it false.</summary>
    private static bool PrefixComplete(SqliteConnection db)
    {
        return (long)Db.Scalar(db, "SELECT (SELECT count(*) FROM chats) = (SELECT count(*) FROM chat_prefix)")! == 1;
    }

    /// <summary>The ids of the n chat_prefix rows nearest the quantized query prefix, by a scan of the table.</summary>
    internal static List<long> ScanPrefix(SqliteConnection db, byte[] prefix, int n)
    {
        SqliteVectors.Initialize(db, "chat_prefix", "vec", SearchDatabase.ChatPrefix);
        var ids = new List<long>();
        using var scan = Db.Command(db, "SELECT rowid FROM vector_full_scan('chat_prefix', 'vec', $q, $n)", ("$q", prefix), ("$n", n));
        using var candidates = scan.ExecuteReader();
        while (candidates.Read())
        {
            ids.Add(candidates.GetInt64(0));
        }

        return ids;
    }

    /// <summary>Ranks the candidate chats by the full stored vector.</summary>
    private static List<Row> Rerank(SqliteConnection db, float[] q, List<long> ids, int k)
    {
        var query = SqliteVectors.Widen(SqliteVectors.Quantize(q));
        var queryNorm = MathF.Sqrt(query.Sum(x => x * x));
        using var command = Db.Command(
            db,
            """
            SELECT r.vec, f.path, r.line, r.chunk, r.source, r.session, r.cwd, r.role, r.ts, r.uuid, r.preview, r.id
            FROM chats r CROSS JOIN chat_files f ON f.id = r.file_id
            WHERE r.id IN (SELECT value FROM json_each($ids))
            """,
            ("$ids", "[" + string.Join(',', ids) + "]")
        );
        using var reader = command.ExecuteReader();
        var scored = new List<(double Distance, long Id, Row Row)>();
        while (reader.Read())
        {
            var vec = reader.GetFieldValue<byte[]>(0);
            float dot = 0,
                norm = 0;
            for (var i = 0; i < vec.Length; i++)
            {
                dot += query[i] * (sbyte)vec[i];
                norm += (sbyte)vec[i] * (sbyte)vec[i];
            }

            var distance = 1d - dot / (queryNorm * MathF.Sqrt(norm));
            scored.Add(
                (
                    distance,
                    reader.GetInt64(11),
                    MakeRow(
                        reader.GetString(4),
                        (float)(1d - distance),
                        reader.GetString(1),
                        reader.GetInt64(2),
                        reader.GetString(9),
                        reader.GetInt32(3),
                        reader.GetString(5),
                        reader.GetString(6),
                        reader.GetString(7),
                        reader.GetString(8),
                        reader.GetString(10)
                    )
                )
            );
        }

        return scored.OrderBy(s => s.Distance).ThenBy(s => s.Id).Take(k).Select(s => s.Row).ToList();
    }

    internal static Row MakeRow(string source, float score, string file, long line, string uuid, int chunk, string session, string cwd, string role, string ts, string text)
    {
        var time = DateTimeOffset.TryParse(ts, out var parsed) ? parsed.ToLocalTime().ToString("yyyy-MM-dd HH:mm") : ts;
        return new Row(source, score, file, line, uuid, chunk, session, cwd, role, ts, Path.GetFileName(cwd), session.Length >= 8 ? session[..8] : session, time, text);
    }

    public static int Search(string root, ModelSpec spec, string query, int k, bool json, Dictionary<ModelSpec, Task<Embedder>> embedders, Stream stdout, bool lexical = false)
    {
        var hits = Hits(root, spec, query, k, embedders, lexical);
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
    ///     The top k chat items: the model's cosines, or with <paramref name="lexical" /> their RRF fusion (with legs)
    ///     with the BM25 ranking of the full text, each leg's top 3k, BM25 weighted by RankFusion.LexicalWeight.
    /// </summary>
    public static List<(Row Row, float Score, List<RankFusion.Leg>? Legs)>? Hits(
        string root,
        ModelSpec spec,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        bool lexical = false
    )
    {
        var text = lexical ? ChatTextIndex.Search(root, query, 3 * k) : [];
        if (text.Count == 0)
        {
            return Rows(root, spec, query, k, embedders)?.Select(r => (r, r.Score, (List<RankFusion.Leg>?)null)).ToList();
        }

        var fused = new RankFusion<(string Path, long Line, int Chunk), Row>();
        var rows = Rows(root, spec, query, 3 * k, embedders);
        if (rows is null)
        {
            return null;
        }

        for (var rank = 1; rank <= rows.Count; rank++)
        {
            var row = rows[rank - 1];
            var key = (row.Path, row.Line, row.Chunk);
            fused.Add(key, row, spec.Key, row.Score, rank, 1f);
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
