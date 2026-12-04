using System.Diagnostics;
using System.Globalization;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Chats;

/// <summary>
///     Full-text (FTS5, BM25) rows for chats in memfind.db, next to their vector files. The whole text
///     of every kept chunk is keyed like the vector index by (file, line, chunk).
/// </summary>
internal static class ChatTextIndex
{
    /// <summary>
    ///     A search never waits on the indexer: readers give up on a lock after this long, and the full-text leg is
    ///     then left out rather than spend the prompt hook's budget.
    /// </summary>
    private const int ReaderBusyMs = 200;

    /// <summary>Appends new transcript lines to the chat full text, re-reading changed or rotated files whole.</summary>
    public static int Sync(string root, bool rebuild, bool includeAgents, TranscriptSources sources)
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
            return 0;
        }

        var sw = Stopwatch.StartNew();
        using var c = SearchDatabase.Open(root, true);
        var setting = $"agents={includeAgents};sources={(int)sources}";
        if (
            rebuild
            || (Db.Scalar(c, "SELECT value FROM settings WHERE key = 'chats'") as string ?? setting)
                != setting
        )
        {
            using var clear = c.BeginTransaction();
            Db.Exec(c, "DELETE FROM chat_fts");
            Db.Exec(c, "DELETE FROM chat_rows");
            Db.Exec(c, "DELETE FROM chat_files");
            clear.Commit();
        }

        Db.Exec(
            c,
            "INSERT OR REPLACE INTO settings(key, value) VALUES('chats', $v)",
            ("$v", setting)
        );

        var known = new Dictionary<string, (long Length, long Lines, string LastWrite)>(
            Paths.Comparer
        );
        using (
            var command = Db.Command(c, "SELECT path, length, lines, last_write FROM chat_files")
        )
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                known[reader.GetString(0)] = (
                    reader.GetInt64(1),
                    reader.GetInt64(2),
                    reader.GetString(3)
                );
            }
        }

        var files = roots
            .SelectMany(path => TranscriptFiles.Discover(path, includeAgents))
            .Distinct(Paths.Comparer)
            .Where(path => includeAgents || !Transcript.Inspect(path).Agent)
            .OrderBy(path => path, Paths.Comparer)
            .ToList();
        var present = new HashSet<string>(Paths.Comparer);
        var work =
            new List<(
                string Path,
                long From,
                long FromLine,
                long Length,
                string LastWrite,
                bool Replace
            )>();
        foreach (var path in files)
        {
            var full = Path.GetFullPath(path);
            present.Add(full);
            var info = new FileInfo(path);
            var lastWrite = info.LastWriteTimeUtc.ToString("o", CultureInfo.InvariantCulture);
            if (known.TryGetValue(full, out var old))
            {
                if (old.Length == info.Length && old.LastWrite == lastWrite)
                {
                    continue;
                }

                if (info.Length > old.Length && !TranscriptFiles.IsCompressed(path))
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
            {
                Drop(c, path);
            }

            tx.Commit();
        }

        long items = 0;
        const int slice = 256;
        for (var from = 0; from < work.Count; from += slice)
        {
            var part = work.GetRange(from, Math.Min(slice, work.Count - from));
            var results = new ParseResult[part.Count];
            Parallel.For(
                0,
                part.Count,
                new ParallelOptions { MaxDegreeOfParallelism = Embedder.Threads },
                i =>
                    results[i] = TranscriptIndexing.ParseFile(
                        part[i].Path,
                        part[i].Path,
                        part[i].From,
                        part[i].FromLine,
                        null,
                        includeAgents
                    )
            );

            using var tx = c.BeginTransaction();
            using var insert = Db.Command(
                c,
                """
                INSERT INTO chat_rows(file, line, chunk, source, session, cwd, role, ts, uuid, preview)
                VALUES($f, $l, $k, $s, $se, $cwd, $r, $ts, $u, $p) RETURNING id
                """,
                ("$f", ""),
                ("$l", 0L),
                ("$k", 0),
                ("$s", ""),
                ("$se", ""),
                ("$cwd", ""),
                ("$r", ""),
                ("$ts", ""),
                ("$u", ""),
                ("$p", "")
            );
            using var fts = Db.Command(
                c,
                "INSERT INTO chat_fts(rowid, text) VALUES($id, $t)",
                ("$id", 0L),
                ("$t", "")
            );
            using var state = Db.Command(
                c,
                "INSERT OR REPLACE INTO chat_files(path, length, lines, last_write) VALUES($p, $len, $lines, $w)",
                ("$p", ""),
                ("$len", 0L),
                ("$lines", 0L),
                ("$w", "")
            );
            for (var i = 0; i < part.Count; i++)
            {
                var w = part[i];
                var result = results[i];
                if (w.Replace)
                {
                    Drop(c, w.Path);
                }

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
                state.Parameters["$len"].Value = TranscriptFiles.IsCompressed(w.Path)
                    ? w.Length
                    : result.Consumed;
                state.Parameters["$lines"].Value = w.FromLine + result.Lines;
                state.Parameters["$w"].Value = w.LastWrite;
                state.ExecuteNonQuery();
            }

            tx.Commit();
            if (work.Count > slice)
            {
                Console.Error.WriteLine(
                    $"  chats full text: {Math.Min(from + slice, work.Count)} / {work.Count} files, {items} items"
                );
            }
        }

        Db.Exec(c, "PRAGMA wal_checkpoint(TRUNCATE)");
        Console.Error.WriteLine(
            $"chats: full text for {items} new items from {work.Count} file(s), {removed.Count} removed "
                + $"in {sw.Elapsed.TotalSeconds:F1} s"
        );
        return 0;
    }

    private static void Drop(SqliteConnection c, string path)
    {
        Db.Exec(
            c,
            "DELETE FROM chat_fts WHERE rowid IN (SELECT id FROM chat_rows WHERE file = $f)",
            ("$f", path)
        );
        Db.Exec(c, "DELETE FROM chat_rows WHERE file = $f", ("$f", path));
        Db.Exec(c, "DELETE FROM chat_files WHERE path = $f", ("$f", path));
    }

    /// <summary>
    ///     BM25 top n chat chunks as rows shaped like the vector index's; empty when there is no full text yet, or it is
    ///     busy.
    /// </summary>
    public static List<ChatIndex.Row> Search(string root, string query, int n)
    {
        try
        {
            return SearchCore(root, query, n);
        }
        catch (SqliteException)
        {
            return [];
        }
    }

    private static List<ChatIndex.Row> SearchCore(string root, string query, int n)
    {
        var list = new List<ChatIndex.Row>();
        if (SearchDatabase.Match(query) is not { } match || !SearchDatabase.Exists(root))
        {
            return list;
        }

        using var c = SearchDatabase.Open(root, false, ReaderBusyMs);
        if (!SearchDatabase.Ready(c))
        {
            return list;
        }

        using var command = Db.Command(
            c,
            """
            SELECT r.source, r.file, r.line, r.uuid, r.chunk, r.session, r.cwd, r.role, r.ts, r.preview, bm25(chat_fts) AS s
            FROM chat_fts JOIN chat_rows r ON r.id = chat_fts.rowid
            WHERE chat_fts MATCH $q ORDER BY s LIMIT $n
            """,
            ("$q", match),
            ("$n", n)
        );
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            list.Add(
                ChatIndex.MakeRow(
                    reader.GetString(0),
                    (float)-reader.GetDouble(10),
                    reader.GetString(1),
                    reader.GetInt64(2),
                    reader.GetString(3),
                    reader.GetInt32(4),
                    reader.GetString(5),
                    reader.GetString(6),
                    reader.GetString(7),
                    reader.GetString(8),
                    reader.GetString(9)
                )
            );
        }

        return list;
    }
}
