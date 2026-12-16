using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Chats;

/// <summary>
///     Full-text (FTS5, BM25) search of chats in memfind.db. The whole text of every kept chunk is keyed by its
///     chats row, written with the vector by ChatIndex.Publish.
/// </summary>
internal static class ChatTextIndex
{
    /// <summary>
    ///     A search never waits on the indexer: readers give up on a lock after this long, and the full-text leg is
    ///     then left out rather than spend the prompt hook's budget.
    /// </summary>
    private const int ReaderBusyMs = 200;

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
            SELECT r.source, f.path, r.line, r.uuid, r.chunk, r.session, r.cwd, r.role, r.ts, r.preview, bm25(chat_fts) AS s
            FROM chat_fts CROSS JOIN chats r ON r.id = chat_fts.rowid CROSS JOIN chat_files f ON f.id = r.file_id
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
