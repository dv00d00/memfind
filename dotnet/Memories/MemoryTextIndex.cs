using System.Runtime.InteropServices;
using System.Security.Cryptography;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Memories;

/// <summary>
///     Full-text (FTS5, BM25) rows for memories in memfind.db, alongside their vectors. Memory notes
///     are indexed with their whole body (the vectors only see title, description and index hook).
/// </summary>
internal static class MemoryTextIndex
{
    /// <summary>
    ///     A search never waits on the indexer: readers give up on a lock after this long, and the full-text leg is
    ///     then left out rather than spend the prompt hook's budget.
    /// </summary>
    private const int ReaderBusyMs = 200;

    /// <summary>The full text of each memory: its embedded text as the title, and its body.</summary>
    public static List<(string Title, string Body)> Text(string root, List<MemoryDoc> docs)
    {
        // A store note's body is the file without its front matter; a Codex passage is its own text.
        return docs.Select(doc => (doc.Text, doc.Line > 0 ? doc.Description : Body(Path.Combine(root, doc.File)))).ToList();
    }

    // Include row ids and field lengths so a new assignment of the same text cannot reuse old FTS rows.
    private static string Fingerprint(IReadOnlyList<long> ids, IReadOnlyList<(string Title, string Body)> text)
    {
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<long> header = stackalloc long[3];
        for (var i = 0; i < text.Count; i++)
        {
            var (title, body) = text[i];
            header[0] = ids[i];
            header[1] = title.Length;
            header[2] = body.Length;
            hash.AppendData(MemoryMarshal.AsBytes(header));
            hash.AppendData(MemoryMarshal.AsBytes(title.AsSpan()));
            hash.AppendData(MemoryMarshal.AsBytes(body.AsSpan()));
        }

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    /// <summary>Updates changed full text in the caller's transaction. Row i is keyed by memories.id <paramref name="ids" />[i].</summary>
    public static void Write(SqliteConnection c, IReadOnlyList<long> ids, IReadOnlyList<(string Title, string Body)> text)
    {
        if (text.Count > 0 && text.Count != ids.Count)
        {
            throw new ArgumentException("Memory full text differs from the memory count", nameof(text));
        }

        var fingerprint = Fingerprint(ids, text);
        if (SearchDatabase.MemoryFtsHash(c) == fingerprint && (long)Db.Scalar(c, "SELECT count(*) FROM memory_fts")! == text.Count)
        {
            return;
        }

        Db.Exec(c, "INSERT INTO memory_fts(memory_fts) VALUES ('delete-all')");
        using var fts = Db.Command(c, "INSERT INTO memory_fts(rowid, title, body) VALUES($id, $t, $b)", ("$id", 0L), ("$t", ""), ("$b", ""));
        for (var i = 0; i < text.Count; i++)
        {
            fts.Parameters["$id"].Value = ids[i];
            fts.Parameters["$t"].Value = text[i].Title;
            fts.Parameters["$b"].Value = text[i].Body;
            fts.ExecuteNonQuery();
        }

        SearchDatabase.SetMemoryFtsHash(c, fingerprint);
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

    /// <summary>BM25 top n memories; empty when there is no full text yet, or it is busy.</summary>
    public static List<(IndexItem Item, float Score)> Search(string root, string query, int n)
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

    private static List<(IndexItem Item, float Score)> SearchCore(string root, string query, int n)
    {
        var list = new List<(IndexItem, float)>();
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
            $"""
            SELECT {MemoryVectors.ItemColumns}, bm25(memory_fts, 2.0, 1.0) AS s
            FROM memory_fts CROSS JOIN memories m ON m.id = memory_fts.rowid
            WHERE memory_fts MATCH $q ORDER BY s LIMIT $n
            """,
            ("$q", match),
            ("$n", n)
        );
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            list.Add((MemoryVectors.ReadItem(reader), (float)-reader.GetDouble(7)));
        }

        return list;
    }
}
