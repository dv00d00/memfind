using System.Diagnostics;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Memories;

/// <summary>
///     Full-text (FTS5, BM25) rows for memories in memfind.db, next to their vector files. Memory notes
///     are indexed with their whole body (the vectors only see title, description and index hook).
/// </summary>
internal static class MemoryTextIndex
{
    /// <summary>
    ///     A search never waits on the indexer: readers give up on a lock after this long, and the full-text leg is
    ///     then left out rather than spend the prompt hook's budget.
    /// </summary>
    private const int ReaderBusyMs = 200;

    public static int Sync(string root, TranscriptSources sources)
    {
        if (!Directory.Exists(root))
        {
            return 0;
        }

        var sw = Stopwatch.StartNew();
        var docs = Store.Parse(root, sources);
        using var c = SearchDatabase.Open(root, true);
        using var tx = c.BeginTransaction();
        Db.Exec(c, "DELETE FROM memory_fts");
        Db.Exec(c, "DELETE FROM memory_rows");
        using var row = Db.Command(
            c,
            "INSERT INTO memory_rows(file, line) VALUES($f, $l) RETURNING id",
            ("$f", ""),
            ("$l", 0)
        );
        using var fts = Db.Command(
            c,
            "INSERT INTO memory_fts(rowid, title, body) VALUES($id, $t, $b)",
            ("$id", 0L),
            ("$t", ""),
            ("$b", "")
        );
        foreach (var doc in docs)
        {
            row.Parameters["$f"].Value = doc.File;
            row.Parameters["$l"].Value = doc.Line;
            fts.Parameters["$id"].Value = (long)row.ExecuteScalar()!;
            fts.Parameters["$t"].Value = doc.Text;
            // A store note's body is the file without its front matter; a Codex passage is its own text.
            fts.Parameters["$b"].Value =
                doc.Line > 0 ? doc.Description : Body(Path.Combine(root, doc.File));
            fts.ExecuteNonQuery();
        }

        tx.Commit();
        Console.Error.WriteLine(
            $"memories: full text for {docs.Count} in {sw.Elapsed.TotalSeconds:F1} s"
        );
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
                {
                    text = text[(end + 4)..];
                }
            }

            return text;
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return "";
        }
    }

    /// <summary>BM25 top n memories as (file, line); empty when there is no full text yet, or it is busy.</summary>
    public static List<(string File, int Line, float Score)> Search(
        string root,
        string query,
        int n
    )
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

    private static List<(string File, int Line, float Score)> SearchCore(
        string root,
        string query,
        int n
    )
    {
        var list = new List<(string, int, float)>();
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
            SELECT r.file, r.line, bm25(memory_fts, 2.0, 1.0) AS s FROM memory_fts JOIN memory_rows r ON r.id = memory_fts.rowid
            WHERE memory_fts MATCH $q ORDER BY s LIMIT $n
            """,
            ("$q", match),
            ("$n", n)
        );
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            list.Add((reader.GetString(0), reader.GetInt32(1), (float)-reader.GetDouble(2)));
        }

        return list;
    }
}
