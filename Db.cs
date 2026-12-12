using System.Globalization;
using System.Text;
using Microsoft.Data.Sqlite;

namespace MemFind;

/// <summary>
/// The store's SQLite file, <c>.memfind/memfind.db</c>: full-text (FTS5) rows for memories and chats, and the
/// document collections with their passages, full-text rows and vectors. Memory and chat vectors stay in their
/// own files. WAL mode, so a search keeps reading the last committed state while an index writes.
/// </summary>
internal static class Db
{
    /// <summary>Layout of memfind.db; a different value makes <c>index</c> drop and rebuild the text tables.</summary>
    public const int SchemaVersion = 2;

    /// <summary>
    /// unicode61 without stemming: identifiers, item and section numbers (submissionAuthorityInd, 75870, 127A)
    /// stay whole tokens and match case-insensitively; dotted and snake_case names become phrases (see Match).
    /// </summary>
    public const string Tokenizer = "unicode61 remove_diacritics 2";

    public static string PathFor(string root) => Path.Combine(root, ".memfind", "memfind.db");

    public static bool Exists(string root) => new FileInfo(PathFor(root)) is { Exists: true, Length: > 0 };

    /// <summary>Opens the store's database, creating the file and schema when <paramref name="write"/> is set.</summary>
    public static SqliteConnection Open(string root, bool write, int busyMs = 30000)
    {
        var path = PathFor(root);
        if (write)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(Path.Combine(Path.GetDirectoryName(path)!, ".gitignore"), "*\n");
        }

        var connection = new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = path,
            // Readers open read-write too: a WAL reader may have to create the -shm index file.
            Mode = write ? SqliteOpenMode.ReadWriteCreate : SqliteOpenMode.ReadWrite,
            Pooling = false,
            DefaultTimeout = 30,
        }.ToString());
        connection.Open();
        Exec(connection, $"PRAGMA busy_timeout = {busyMs}");
        if (write)
        {
            // 16 KB pages hold five 768-dimension vectors each; the size only takes on a file without tables.
            Exec(connection, "PRAGMA page_size = 16384");
            Exec(connection, "PRAGMA journal_mode = WAL");
            Exec(connection, "PRAGMA synchronous = NORMAL");
            Migrate(connection);
        }
        return connection;
    }

    private static void Migrate(SqliteConnection c)
    {
        var version = Convert.ToInt32(Scalar(c, "PRAGMA user_version"), CultureInfo.InvariantCulture);
        if (version != 0 && version != SchemaVersion)
        {
            Console.Error.WriteLine($"memfind.db has schema {version}, expected {SchemaVersion} — rebuilding its tables");
            foreach (var table in new[]
                     {
                         "memory_fts", "memory_rows", "chat_fts", "chat_rows", "chat_files", "doc_fts", "doc_vec",
                         "doc_passages", "doc_files", "collections", "settings",
                     })
                Exec(c, $"DROP TABLE IF EXISTS {table}");
        }

        Exec(c, $"""
            CREATE TABLE IF NOT EXISTS memory_rows(
                id INTEGER PRIMARY KEY, file TEXT NOT NULL, line INTEGER NOT NULL);
            CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                title, body, content='', contentless_delete=1, tokenize='{Tokenizer}');

            CREATE TABLE IF NOT EXISTS chat_files(
                path TEXT PRIMARY KEY, length INTEGER NOT NULL, lines INTEGER NOT NULL, last_write TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chat_rows(
                id INTEGER PRIMARY KEY, file TEXT NOT NULL, line INTEGER NOT NULL, chunk INTEGER NOT NULL,
                source TEXT NOT NULL, session TEXT NOT NULL, cwd TEXT NOT NULL, role TEXT NOT NULL,
                ts TEXT NOT NULL, uuid TEXT NOT NULL, preview TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS chat_rows_file ON chat_rows(file);
            CREATE VIRTUAL TABLE IF NOT EXISTS chat_fts USING fts5(
                text, content='', contentless_delete=1, tokenize='{Tokenizer}');

            CREATE TABLE IF NOT EXISTS collections(
                name TEXT PRIMARY KEY, root TEXT NOT NULL, added TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS doc_files(
                id INTEGER PRIMARY KEY, collection TEXT NOT NULL, path TEXT NOT NULL, length INTEGER NOT NULL,
                last_write TEXT NOT NULL, sha256 TEXT NOT NULL, title TEXT NOT NULL, publisher TEXT NOT NULL,
                source_url TEXT NOT NULL, captured TEXT NOT NULL, last_updated TEXT NOT NULL,
                source_page TEXT NOT NULL, source_file TEXT NOT NULL, topic TEXT NOT NULL,
                UNIQUE(collection, path));
            CREATE TABLE IF NOT EXISTS doc_passages(
                id INTEGER PRIMARY KEY, file_id INTEGER NOT NULL, collection TEXT NOT NULL,
                line_from INTEGER NOT NULL, line_to INTEGER NOT NULL, heading TEXT NOT NULL,
                text TEXT NOT NULL, hash TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS doc_passages_file ON doc_passages(file_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS doc_fts USING fts5(
                heading, text, content='doc_passages', content_rowid='id', tokenize='{Tokenizer}');
            -- A rowid table keeps a 3 KB vector on its leaf page; as the key of a WITHOUT ROWID table it spilled
            -- into overflow pages and the file grew 2.7 times its data.
            CREATE TABLE IF NOT EXISTS doc_vec(
                id INTEGER PRIMARY KEY, model TEXT NOT NULL, passage_id INTEGER NOT NULL, v BLOB NOT NULL,
                UNIQUE(model, passage_id));
            CREATE INDEX IF NOT EXISTS doc_vec_passage ON doc_vec(passage_id);

            PRAGMA user_version = {SchemaVersion};
            """);
    }

    public static int Exec(SqliteConnection c, string sql, params (string Name, object? Value)[] args)
    {
        using var command = Command(c, sql, args);
        return command.ExecuteNonQuery();
    }

    public static object? Scalar(SqliteConnection c, string sql, params (string Name, object? Value)[] args)
    {
        using var command = Command(c, sql, args);
        return command.ExecuteScalar();
    }

    public static SqliteCommand Command(SqliteConnection c, string sql, params (string Name, object? Value)[] args)
    {
        var command = c.CreateCommand();
        command.CommandText = sql;
        foreach (var (name, value) in args)
            command.Parameters.AddWithValue(name, value ?? DBNull.Value);
        return command;
    }

    /// <summary>Whether this database has every table the search needs (an older or foreign file has not).</summary>
    public static bool Ready(SqliteConnection c) =>
        Convert.ToInt32(Scalar(c, "PRAGMA user_version"), CultureInfo.InvariantCulture) == SchemaVersion;

    private static readonly HashSet<string> Stopwords = new(StringComparer.Ordinal)
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "i", "if",
        "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "so", "that", "the", "their", "them",
        "then", "there", "these", "this", "to", "was", "we", "what", "when", "where", "which", "who", "why",
        "will", "with", "you", "your", "our", "us", "should", "would", "could", "has", "have", "had", "been",
        "being", "were", "not", "no", "any", "all", "about", "after", "before", "than", "too", "very", "just",
    };

    /// <summary>
    /// An FTS5 MATCH expression for free text: every word becomes a quoted term or, when it carries inner
    /// punctuation (MN.1.1, GK_COMMENTS, s.127A(5)), a quoted phrase of its parts, OR-ed together. Quoting
    /// keeps FTS5 operators and syntax in a prompt inert. Stopwords drop out; null when nothing is left.
    /// </summary>
    public static string? Match(string query, int maxTerms = 32)
    {
        var terms = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var parts = new List<string>();
        var part = new StringBuilder();
        foreach (var range in query.AsSpan().SplitAny(ReadOnlySpan<char>.Empty))
        {
            parts.Clear();
            part.Clear();
            foreach (var ch in query.AsSpan(range))
            {
                if (char.IsLetterOrDigit(ch))
                {
                    part.Append(char.ToLowerInvariant(ch));
                }
                else if (part.Length > 0)
                {
                    parts.Add(part.ToString());
                    part.Clear();
                }
            }
            if (part.Length > 0)
                parts.Add(part.ToString());

            if (parts.Count == 0)
                continue;
            if (parts.Count == 1 && Stopwords.Contains(parts[0]))
                continue;
            var term = $"\"{string.Join(' ', parts)}\"";
            if (seen.Add(term))
                terms.Add(term);
            if (terms.Count == maxTerms)
                break;
        }
        return terms.Count == 0 ? null : string.Join(" OR ", terms);
    }
}
