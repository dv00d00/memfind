using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Data.Sqlite;

namespace MemFind.Search;

/// <summary>The WAL database for model vectors, source anchors, full-text indexes and document collections.</summary>
internal static class SearchDatabase
{
    /// <summary>Layout of memfind.db; older versioned databases are rebuilt by <c>index</c>.</summary>
    public const int SchemaVersion = 4;

    private static readonly HashSet<string> Stopwords = new(StringComparer.Ordinal)
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "our",
        "us",
        "should",
        "would",
        "could",
        "has",
        "have",
        "had",
        "been",
        "being",
        "were",
        "not",
        "no",
        "any",
        "all",
        "about",
        "after",
        "before",
        "than",
        "too",
        "very",
        "just",
    };

    public static string PathFor(string root)
    {
        return Path.Combine(root, ".memfind", "memfind.db");
    }

    public static bool Exists(string root)
    {
        return File.Exists(PathFor(root)) && new FileInfo(PathFor(root)).Length > 0;
    }

    /// <summary>Opens the store's database, creating the file and schema when <paramref name="write" /> is set.</summary>
    public static SqliteConnection Open(string root, bool write, int busyMs = 30000)
    {
        var path = PathFor(root);
        if (write)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(Path.Combine(Path.GetDirectoryName(path)!, ".gitignore"), "*\n");
        }

        var connection = new SqliteConnection(
            new SqliteConnectionStringBuilder
            {
                DataSource = path,
                // Readers open read-write too: a WAL reader may have to create the -shm index file.
                Mode = write ? SqliteOpenMode.ReadWriteCreate : SqliteOpenMode.ReadWrite,
                Pooling = true,
                DefaultTimeout = 30,
            }.ToString()
        );
        try
        {
            connection.Open();
            Db.Exec(connection, $"PRAGMA busy_timeout = {busyMs}");
            Db.Exec(connection, "PRAGMA mmap_size = 1073741824");
            if (write)
            {
                // 16 KB pages hold five 768-dimension vectors each; the size only takes on a file without tables.
                Db.Exec(connection, "PRAGMA page_size = 16384");
                Db.Exec(connection, "PRAGMA journal_mode = WAL");
                Db.Exec(connection, "PRAGMA synchronous = NORMAL");
                PrepareSchema(connection);
            }

            return connection;
        }
        catch
        {
            connection.Dispose();
            throw;
        }
    }

    internal static void PrepareSchema(SqliteConnection db)
    {
        using var transaction = db.BeginTransaction();
        var version = SqliteSchema.ReadVersion(db, SchemaVersion);
        if (version == SchemaVersion)
        {
            transaction.Commit();
            return;
        }

        if (version == 1)
        {
            Console.Error.WriteLine(
                $"Rebuilding search index schema {version} for schema {SchemaVersion}."
            );
            SqliteSchema.Apply(db, "search-v2-rebuild");
        }

        // Some v2 stores predate the settings table; CREATE IF NOT EXISTS preserves their index.
        SqliteSchema.Apply(db, "search-v2");
        SqliteSchema.Apply(db, "memory-v3");
        SqliteSchema.Apply(db, "chat-v3");
        SqliteVectors.Load(db);
        // Schema 3 and older stored float32 vectors.
        var converted = Quantize(db, "memory_vectors", "vec")
            + Quantize(db, "chat_vectors", "vec")
            + Quantize(db, "doc_vec", "v");
        SqliteSchema.Apply(db, "search-v4");
        transaction.Commit();
        if (converted > 0)
        {
            Vacuum(db);
        }
    }

    /// <summary>Best effort: the converted database is valid uncompacted, only slower to scan.</summary>
    private static void Vacuum(SqliteConnection db)
    {
        var before = FileBytes(db);
        try
        {
            Db.Exec(db, "VACUUM");
            Db.Exec(db, "PRAGMA wal_checkpoint(TRUNCATE)");
            Console.Error.WriteLine(
                $"Compacted search index after int8 conversion: {before / 1048576} MB -> {FileBytes(db) / 1048576} MB."
            );
        }
        catch (SqliteException e)
        {
            Console.Error.WriteLine($"Search index not compacted after int8 conversion: {e.Message}");
        }
    }

    private static long FileBytes(SqliteConnection db)
    {
        return (long)Db.Scalar(db, "PRAGMA page_count")! * (long)Db.Scalar(db, "PRAGMA page_size")!;
    }

    private static long Quantize(SqliteConnection db, string table, string column)
    {
        long converted = 0;
        using var select = Db.Command(
            db,
            $"SELECT id, {column} FROM {table} WHERE id > $after ORDER BY id LIMIT 1024",
            ("$after", 0L)
        );
        using var update = Db.Command(
            db,
            $"UPDATE {table} SET {column} = $v WHERE id = $id",
            ("$v", Array.Empty<byte>()),
            ("$id", 0L)
        );
        var batch = new List<(long Id, byte[] Vec)>();
        do
        {
            batch.Clear();
            using (var reader = select.ExecuteReader())
            {
                while (reader.Read())
                {
                    batch.Add((reader.GetInt64(0), reader.GetFieldValue<byte[]>(1)));
                }
            }

            foreach (var (id, vec) in batch)
            {
                update.Parameters["$id"].Value = id;
                update.Parameters["$v"].Value = SqliteVectors.Quantize(MemoryMarshal.Cast<byte, float>(vec));
                update.ExecuteNonQuery();
                select.Parameters["$after"].Value = id;
            }

            converted += batch.Count;
        } while (batch.Count > 0);

        return converted;
    }

    /// <summary>Whether this database has every table the search needs (an older or foreign file has not).</summary>
    public static bool Ready(SqliteConnection c)
    {
        return Convert.ToInt32(Db.Scalar(c, "PRAGMA user_version"))
            == SchemaVersion;
    }

    /// <summary>
    ///     An FTS5 MATCH expression for free text: every word becomes a quoted term or, when it carries inner
    ///     punctuation (MN.1.1, GK_COMMENTS, s.127A(5)), a quoted phrase of its parts, OR-ed together. Quoting
    ///     keeps FTS5 operators and syntax in a prompt inert. Stopwords drop out; null when nothing is left.
    /// </summary>
    public static string? Match(string query, int maxTerms = 32)
    {
        var terms = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var word in query.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries))
        {
            var parts = new List<string>();
            var part = new StringBuilder();
            foreach (var ch in word)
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
            {
                parts.Add(part.ToString());
            }

            if (parts.Count == 0)
            {
                continue;
            }

            if (parts.Count == 1 && Stopwords.Contains(parts[0]))
            {
                continue;
            }

            var term = "\"" + string.Join(' ', parts) + "\"";
            if (seen.Add(term))
            {
                terms.Add(term);
            }

            if (terms.Count == maxTerms)
            {
                break;
            }
        }

        return terms.Count == 0 ? null : string.Join(" OR ", terms);
    }
}
