using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Data.Sqlite;

namespace MemFind.Search;

/// <summary>The WAL database for model vectors, source anchors, full-text indexes and document collections.</summary>
internal static class SearchDatabase
{
    /// <summary>Layout of memfind.db; schemas 3 to 5 migrate in place, older ones are rebuilt by <c>index</c>.</summary>
    public const int SchemaVersion = 6;

    /// <summary>Bytes of each chat vector that chat_prefix holds: a Matryoshka prefix of the int8 vector.</summary>
    public const int ChatPrefix = 256;

    private const string ModelKey = "model";
    private const string DimensionKey = "dim";
    private const string IncludeAgentsKey = "include_agents";
    private const string SourcesKey = "sources";
    private const string BuiltAtKey = "built_at";
    private const string MemoryFtsHashKey = "memory_fts_hash";
    private const string ChatStampKey = "chat_vec_version";

    private const string Disabled = "0";
    private const string Enabled = "1";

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
        var path = PathFor(root);
        return File.Exists(path) && new FileInfo(path).Length > 0;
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

        var connection = new SqliteConnection(ConnectionString(path, write));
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

    /// <summary>Drops the store's idle pooled readers; ones in use are closed when returned.</summary>
    public static void ClearPool(string root)
    {
        using var connection = new SqliteConnection(ConnectionString(PathFor(root), false));
        SqliteConnection.ClearPool(connection);
    }

    private static string ConnectionString(string path, bool write)
    {
        return new SqliteConnectionStringBuilder
        {
            DataSource = path,
            // Readers open read-write too: a WAL reader may have to create the -shm index file.
            Mode = write ? SqliteOpenMode.ReadWriteCreate : SqliteOpenMode.ReadWrite,
            Pooling = true,
            DefaultTimeout = 30,
        }.ToString();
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

        if (version is 1 or 2)
        {
            Console.Error.WriteLine($"Rebuilding search index schema {version} for schema {SchemaVersion}.");
            SqliteSchema.Apply(db, "search-v6-rebuild");
        }

        // Schema 3 stored float32 vectors; converted in place, they are copied at a quarter of the size.
        if (version == 3)
        {
            Quantize(db, "memory_vectors", "vec");
            Quantize(db, "chat_vectors", "vec");
            Quantize(db, "doc_vec", "v");
        }

        if (version is 3 or 4)
        {
            Db.Exec(db, "ALTER TABLE doc_vec RENAME TO doc_vec_v4; DROP TABLE chat_files");
        }

        SqliteSchema.Apply(db, "search-v6");
        SqliteVectors.Load(db);
        if (version is 3 or 4)
        {
            SqliteSchema.Apply(db, "search-v5-migrate", ("$model", ModelSpec.Default.Name), ("$dim", ModelSpec.Default.Dim));
        }

        // Schema 6 adds chat_prefix: the leading bytes of the stored vectors, so nothing is embedded again.
        if (version is >= 3 and <= 5)
        {
            Db.Exec(db, "INSERT INTO chat_prefix(id, vec) SELECT id, substr(vec, 1, $bytes) FROM chats ORDER BY id", ("$bytes", ChatPrefix));
            BumpChatStamp(db);
        }

        transaction.Commit();
        // Schema 5 to 6 only appends pages, so there is nothing to compact.
        if (version is > 0 and < 5)
        {
            Vacuum(db, version);
        }
    }

    /// <summary>Best effort: the migrated database is valid uncompacted, only larger and slower to scan.</summary>
    private static void Vacuum(SqliteConnection db, long version)
    {
        var before = FileBytes(db);
        try
        {
            Db.Exec(db, "VACUUM");
            Db.Exec(db, "PRAGMA wal_checkpoint(TRUNCATE)");
            Console.Error.WriteLine($"Compacted search index after schema {version} migration: {before / 1048576} MB -> {FileBytes(db) / 1048576} MB.");
        }
        catch (SqliteException e)
        {
            Console.Error.WriteLine($"Search index not compacted after schema {version} migration: {e.Message}");
        }
    }

    private static string? Setting(SqliteConnection db, string key)
    {
        return Db.Scalar(db, "SELECT value FROM settings WHERE key = $key", ("$key", key)) as string;
    }

    private static void Set(SqliteConnection db, string key, string value)
    {
        Db.Exec(db, "INSERT OR REPLACE INTO settings(key, value) VALUES ($key, $value)", ("$key", key), ("$value", value));
    }

    public static string? ModelName(SqliteConnection db) => Setting(db, ModelKey);

    public static bool HasMemoryIndex(SqliteConnection db, ModelSpec spec) => HasModel(db, spec) && Setting(db, BuiltAtKey) is not null;

    public static void MarkMemoriesBuilt(SqliteConnection db) => Set(db, BuiltAtKey, DateTime.UtcNow.ToString("O"));

    public static string? MemoryFtsHash(SqliteConnection db) => Setting(db, MemoryFtsHashKey);

    public static void SetMemoryFtsHash(SqliteConnection db, string hash) => Set(db, MemoryFtsHashKey, hash);

    /// <summary>Only a complete, valid pair can identify which transcripts the index covers.</summary>
    public static (bool IncludeAgents, TranscriptSources Sources)? ChatSettings(SqliteConnection db)
    {
        using var command = Db.Command(
            db,
            $"""
            SELECT (SELECT value FROM settings WHERE key = '{IncludeAgentsKey}'),
                   (SELECT value FROM settings WHERE key = '{SourcesKey}')
            """
        );
        using var row = command.ExecuteReader();
        row.Read();
        var agents = row.GetValue(0) as string;
        var sources = row.GetValue(1) as string;
        if (agents is null && sources is null)
        {
            return null;
        }

        bool? includeAgents = agents switch
        {
            Disabled => false,
            Enabled => true,
            _ => null,
        };
        if (includeAgents is null || !int.TryParse(sources, NumberStyles.None, CultureInfo.InvariantCulture, out var mask) || !ValidSources((TranscriptSources)mask))
        {
            Console.Error.WriteLine($"Invalid or incomplete chat settings ({IncludeAgentsKey}, {SourcesKey}). Run memfind index to rebuild chats.");
            return null;
        }

        return (includeAgents.Value, (TranscriptSources)mask);
    }

    public static void SetChatSettings(SqliteConnection db, bool includeAgents, TranscriptSources sources)
    {
        if (!ValidSources(sources))
        {
            throw new ArgumentOutOfRangeException(nameof(sources));
        }

        Db.Exec(
            db,
            $"INSERT OR REPLACE INTO settings(key, value) VALUES ('{IncludeAgentsKey}', $agents), ('{SourcesKey}', $sources)",
            ("$agents", includeAgents ? Enabled : Disabled),
            ("$sources", (int)sources)
        );
    }

    private static bool ValidSources(TranscriptSources sources) => sources != 0 && (sources & ~TranscriptSources.All) == 0;

    /// <summary>Whether the store's vectors are this model's.</summary>
    public static bool HasModel(SqliteConnection db, ModelSpec spec)
    {
        return ModelName(db) == spec.Name && Setting(db, DimensionKey) == spec.Dim.ToString();
    }

    /// <summary>
    ///     Makes <paramref name="spec" /> the store's model. Vectors of another model are dropped with the chat state,
    ///     so the memory, chat and document indexes are all built again. The model is written last: a run cut short
    ///     drops them again next time.
    /// </summary>
    public static void UseModel(SqliteConnection db, ModelSpec spec)
    {
        if (HasModel(db, spec))
        {
            return;
        }

        if (ModelName(db) is { } model)
        {
            Console.Error.WriteLine($"search index was built with model={model} — rebuilding for {spec.Name}");
            Db.Exec(
                db,
                $"""
                INSERT INTO memory_fts(memory_fts) VALUES ('delete-all');
                DELETE FROM memories;
                INSERT INTO chat_fts(chat_fts) VALUES ('delete-all');
                DELETE FROM chats;
                DELETE FROM chat_prefix;
                DELETE FROM chat_files;
                DELETE FROM doc_vec;
                DELETE FROM settings WHERE key IN ('{IncludeAgentsKey}', '{SourcesKey}', '{BuiltAtKey}', '{MemoryFtsHashKey}');
                """
            );
            BumpChatStamp(db);
        }

        Set(db, DimensionKey, spec.Dim.ToString());
        Set(db, ModelKey, spec.Name);
    }

    /// <summary>The chat stamp: it changes in every transaction that writes chat rows. One point query on settings.</summary>
    public static long? ChatStamp(SqliteConnection db)
    {
        // An unreadable version must take the same SQLite fallback as a missing stamp.
        return long.TryParse(Setting(db, ChatStampKey), NumberStyles.None, CultureInfo.InvariantCulture, out var stamp) ? stamp : null;
    }

    /// <summary>
    ///     Moves the chat stamp on, inside the caller's transaction. A new stamp starts at a random value, so a recreated
    ///     database does not repeat a stamp that a host holds.
    /// </summary>
    public static void BumpChatStamp(SqliteConnection db)
    {
        Db.Exec(
            db,
            """
            INSERT INTO settings(key, value) VALUES ($key, random() & 9007199254740991)
            ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1
            """,
            ("$key", ChatStampKey)
        );
    }

    private static long FileBytes(SqliteConnection db)
    {
        return (long)Db.Scalar(db, "PRAGMA page_count")! * (long)Db.Scalar(db, "PRAGMA page_size")!;
    }

    private static long Quantize(SqliteConnection db, string table, string column)
    {
        long converted = 0;
        using var select = Db.Command(db, $"SELECT rowid, {column} FROM {table} WHERE rowid > $after ORDER BY rowid LIMIT 1024", ("$after", 0L));
        using var update = Db.Command(db, $"UPDATE {table} SET {column} = $v WHERE rowid = $id", ("$v", Array.Empty<byte>()), ("$id", 0L));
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
        return Convert.ToInt32(Db.Scalar(c, "PRAGMA user_version")) == SchemaVersion;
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
        var parts = new List<string>();
        var part = new StringBuilder();
        var text = query.AsSpan();
        foreach (var range in text.SplitAny(ReadOnlySpan<char>.Empty))
        {
            parts.Clear();
            part.Clear();
            foreach (var ch in text[range])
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
