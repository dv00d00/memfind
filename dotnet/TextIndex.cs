using System.Diagnostics;
using System.Globalization;
using Microsoft.Data.Sqlite;

namespace MemFind;

/// <summary>
/// Full-text (FTS5, BM25) rows for memories and chats in memfind.db, next to their vector files. Memory notes
/// are indexed with their whole body (the vectors only see title, description and index hook); chats with
/// the whole text of every kept chunk, keyed like the vector index by (file, line, chunk).
/// </summary>
internal static class TextIndex
{
    public static int SyncMemories(string root, TranscriptSources sources)
    {
        if (!Directory.Exists(root))
            return 0;
        var sw = Stopwatch.StartNew();
        var docs = Store.Parse(root, sources);
        using var c = Db.Open(root, write: true);
        using var tx = c.BeginTransaction();
        Db.Exec(c, "DELETE FROM memory_fts");
        Db.Exec(c, "DELETE FROM memory_rows");
        using var row = Db.Command(c, "INSERT INTO memory_rows(file, line) VALUES($f, $l) RETURNING id", ("$f", ""), ("$l", 0));
        using var fts = Db.Command(c, "INSERT INTO memory_fts(rowid, title, body) VALUES($id, $t, $b)",
            ("$id", 0L), ("$t", ""), ("$b", ""));
        foreach (var doc in docs)
        {
            row.Parameters["$f"].Value = doc.File;
            row.Parameters["$l"].Value = doc.Line;
            fts.Parameters["$id"].Value = (long)row.ExecuteScalar()!;
            fts.Parameters["$t"].Value = doc.Text;
            // A store note's body is the file without its front matter; a Codex passage is its own text.
            fts.Parameters["$b"].Value = doc.Line > 0 ? doc.Description : Body(Path.Combine(root, doc.File));
            fts.ExecuteNonQuery();
        }
        tx.Commit();
        Console.Error.WriteLine($"memories: full text for {docs.Count} in {sw.Elapsed.TotalSeconds:F1} s");
        return 0;
    }

    private static string Body(string path)
    {
        try
        {
            var text = File.ReadAllText(path);
            if (text.StartsWith("---", StringComparison.Ordinal))
            {
                var end = text.IndexOf("\n---", 3, StringComparison.Ordinal);
                if (end > 0)
                    text = text[(end + 4)..];
            }
            return text;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return "";
        }
    }

    /// <summary>Appends new transcript lines to the chat full text, re-reading changed or rotated files whole.</summary>
    public static int SyncChats(string root, bool rebuild, bool includeAgents, TranscriptSources sources)
    {
        var roots = new List<string>();
        if (sources.HasFlag(TranscriptSources.Claude))
            roots.Add(Paths.ClaudeProjects);
        if (sources.HasFlag(TranscriptSources.Codex))
            roots.Add(Paths.CodexSessions);
        if (!roots.Any(Directory.Exists))
            return 0;

        var sw = Stopwatch.StartNew();
        using var c = Db.Open(root, write: true);
        var setting = $"agents={includeAgents};sources={(int)sources}";
        if (rebuild || (Db.Scalar(c, "SELECT value FROM settings WHERE key = 'chats'") as string ?? setting) != setting)
        {
            using var clear = c.BeginTransaction();
            Db.Exec(c, "DELETE FROM chat_fts");
            Db.Exec(c, "DELETE FROM chat_rows");
            Db.Exec(c, "DELETE FROM chat_files");
            clear.Commit();
        }
        Db.Exec(c, "INSERT OR REPLACE INTO settings(key, value) VALUES('chats', $v)", ("$v", setting));

        var known = new Dictionary<string, (long Length, long Lines, string LastWrite)>(Paths.Comparer);
        using (var command = Db.Command(c, "SELECT path, length, lines, last_write FROM chat_files"))
        using (var reader = command.ExecuteReader())
            while (reader.Read())
                known[reader.GetString(0)] = (reader.GetInt64(1), reader.GetInt64(2), reader.GetString(3));

        var files = roots.SelectMany(path => Chats.Discover(path, includeAgents))
            .Distinct(Paths.Comparer)
            .Where(path => includeAgents || !Transcript.Inspect(path).Agent)
            .OrderBy(path => path, Paths.Comparer).ToList();
        var present = new HashSet<string>(Paths.Comparer);
        var work = new List<(string Path, long From, long FromLine, long Length, string LastWrite, bool Replace)>();
        foreach (var path in files)
        {
            var full = Path.GetFullPath(path);
            present.Add(full);
            var info = new FileInfo(path);
            var lastWrite = info.LastWriteTimeUtc.ToString("o", CultureInfo.InvariantCulture);
            if (known.TryGetValue(full, out var old))
            {
                if (old.Length == info.Length && old.LastWrite == lastWrite)
                    continue;
                if (info.Length > old.Length && !Transcript.IsCompressed(path))
                {
                    work.Add((full, old.Length, old.Lines, info.Length, lastWrite, false));
                    continue;
                }
            }
            work.Add((full, 0, 0, info.Length, lastWrite, known.ContainsKey(full)));
        }

        var removed = known.Keys.Where(path => !present.Contains(path)).ToList();
        if (removed.Count > 0)
        {
            using var tx = c.BeginTransaction();
            foreach (var path in removed)
                Drop(c, path);
            tx.Commit();
        }

        long items = 0;
        const int slice = 256;
        for (var from = 0; from < work.Count; from += slice)
        {
            var part = work.GetRange(from, Math.Min(slice, work.Count - from));
            var results = new ParseResult[part.Count];
            Parallel.For(0, part.Count, new ParallelOptions { MaxDegreeOfParallelism = Embedder.Threads },
                i => results[i] = Chats.ParseFile(part[i].Path, part[i].Path, part[i].From, part[i].FromLine, null, includeAgents));

            using var tx = c.BeginTransaction();
            using var insert = Db.Command(c, """
                INSERT INTO chat_rows(file, line, chunk, source, session, cwd, role, ts, uuid, preview)
                VALUES($f, $l, $k, $s, $se, $cwd, $r, $ts, $u, $p) RETURNING id
                """, ("$f", ""), ("$l", 0L), ("$k", 0), ("$s", ""), ("$se", ""), ("$cwd", ""), ("$r", ""), ("$ts", ""),
                ("$u", ""), ("$p", ""));
            using var fts = Db.Command(c, "INSERT INTO chat_fts(rowid, text) VALUES($id, $t)", ("$id", 0L), ("$t", ""));
            using var state = Db.Command(c,
                "INSERT OR REPLACE INTO chat_files(path, length, lines, last_write) VALUES($p, $len, $lines, $w)",
                ("$p", ""), ("$len", 0L), ("$lines", 0L), ("$w", ""));
            for (var i = 0; i < part.Count; i++)
            {
                var w = part[i];
                var result = results[i];
                if (w.Replace)
                    Drop(c, w.Path);
                foreach (var item in result.Items)
                {
                    insert.Parameters["$f"].Value = item.File;
                    insert.Parameters["$l"].Value = item.Line;
                    insert.Parameters["$k"].Value = item.Chunk;
                    insert.Parameters["$s"].Value = item.Source;
                    insert.Parameters["$se"].Value = item.Session;
                    insert.Parameters["$cwd"].Value = item.Cwd;
                    insert.Parameters["$r"].Value = item.Role;
                    insert.Parameters["$ts"].Value = item.Ts;
                    insert.Parameters["$u"].Value = item.Uuid;
                    insert.Parameters["$p"].Value = item.Preview;
                    fts.Parameters["$id"].Value = (long)insert.ExecuteScalar()!;
                    fts.Parameters["$t"].Value = item.Text;
                    fts.ExecuteNonQuery();
                }
                items += result.Items.Count;
                state.Parameters["$p"].Value = w.Path;
                state.Parameters["$len"].Value = Transcript.IsCompressed(w.Path) ? w.Length : result.Consumed;
                state.Parameters["$lines"].Value = w.FromLine + result.Lines;
                state.Parameters["$w"].Value = w.LastWrite;
                state.ExecuteNonQuery();
            }
            tx.Commit();
            if (work.Count > slice)
                Console.Error.WriteLine($"  chats full text: {Math.Min(from + slice, work.Count)} / {work.Count} files, {items} items");
        }
        Db.Exec(c, "PRAGMA wal_checkpoint(TRUNCATE)");
        Console.Error.WriteLine($"chats: full text for {items} new items from {work.Count} file(s), {removed.Count} removed "
            + $"in {sw.Elapsed.TotalSeconds:F1} s");
        return 0;
    }

    private static void Drop(SqliteConnection c, string path)
    {
        Db.Exec(c, "DELETE FROM chat_fts WHERE rowid IN (SELECT id FROM chat_rows WHERE file = $f)", ("$f", path));
        Db.Exec(c, "DELETE FROM chat_rows WHERE file = $f", ("$f", path));
        Db.Exec(c, "DELETE FROM chat_files WHERE path = $f", ("$f", path));
    }

    /// <summary>
    /// A search never waits on the indexer: readers give up on a lock after this long, and the full-text leg is
    /// then left out rather than spend the prompt hook's budget.
    /// </summary>
    private const int ReaderBusyMs = 200;

    /// <summary>BM25 top n memories as (file, line); empty when there is no full text yet, or it is busy.</summary>
    public static List<(string File, int Line, float Score)> Memories(string root, string query, int n)
    {
        try
        {
            return MemoriesCore(root, query, n);
        }
        catch (SqliteException)
        {
            return [];
        }
    }

    private static List<(string File, int Line, float Score)> MemoriesCore(string root, string query, int n)
    {
        var list = new List<(string, int, float)>();
        if (Db.Match(query) is not { } match || !Db.Exists(root))
            return list;
        using var c = Db.Open(root, write: false, ReaderBusyMs);
        if (!Db.Ready(c))
            return list;
        using var command = Db.Command(c, """
            SELECT r.file, r.line, bm25(memory_fts, 2.0, 1.0) AS s FROM memory_fts JOIN memory_rows r ON r.id = memory_fts.rowid
            WHERE memory_fts MATCH $q ORDER BY s LIMIT $n
            """, ("$q", match), ("$n", n));
        using var reader = command.ExecuteReader();
        while (reader.Read())
            list.Add((reader.GetString(0), reader.GetInt32(1), (float)-reader.GetDouble(2)));
        return list;
    }

    /// <summary>BM25 top n chat chunks as rows shaped like the vector index's; empty when there is no full text yet, or it is busy.</summary>
    public static List<ChatIndex.Row> ChatRows(string root, string query, int n)
    {
        try
        {
            return ChatRowsCore(root, query, n);
        }
        catch (SqliteException)
        {
            return [];
        }
    }

    private static List<ChatIndex.Row> ChatRowsCore(string root, string query, int n)
    {
        var list = new List<ChatIndex.Row>();
        if (Db.Match(query) is not { } match || !Db.Exists(root))
            return list;
        using var c = Db.Open(root, write: false, ReaderBusyMs);
        if (!Db.Ready(c))
            return list;
        using var command = Db.Command(c, """
            SELECT r.source, r.file, r.line, r.uuid, r.chunk, r.session, r.cwd, r.role, r.ts, r.preview, bm25(chat_fts) AS s
            FROM chat_fts JOIN chat_rows r ON r.id = chat_fts.rowid
            WHERE chat_fts MATCH $q ORDER BY s LIMIT $n
            """, ("$q", match), ("$n", n));
        using var reader = command.ExecuteReader();
        while (reader.Read())
            list.Add(ChatIndex.MakeRow(reader.GetString(0), (float)-reader.GetDouble(10), reader.GetString(1), reader.GetInt64(2),
                reader.GetString(3), reader.GetInt32(4), reader.GetString(5), reader.GetString(6), reader.GetString(7),
                reader.GetString(8), reader.GetString(9)));
        return list;
    }
}
