using Microsoft.Data.Sqlite;

namespace MemFind;

internal static class SqliteSchema
{
    public static void PrepareSearch(SqliteConnection db)
    {
        using var transaction = db.BeginTransaction();
        var version = ReadVersion(db, Db.SchemaVersion);
        if (version > 0 && version < Db.SchemaVersion)
        {
            Console.Error.WriteLine($"Rebuilding search index schema {version} for schema {Db.SchemaVersion}.");
            Apply(db, "search-v2-rebuild");
        }
        // Some v2 stores predate the settings table; CREATE IF NOT EXISTS preserves their index.
        Apply(db, "search-v2");
        transaction.Commit();
    }

    public static void PrepareHits(SqliteConnection db)
    {
        using var transaction = db.BeginTransaction();
        if (ReadVersion(db, 1) == 0)
        {
            Apply(db, "hits-v1");
            // Early unversioned logs have either, both or neither of these columns.
            foreach (var column in new[] { "provider", "turn" })
                if (Db.Scalar(db, "SELECT 1 FROM pragma_table_info('events') WHERE name = $name", ("$name", column)) is null)
                    Apply(db, $"hits-v1-add-{column}");
        }
        transaction.Commit();
    }

    private static long ReadVersion(SqliteConnection db, int supported)
    {
        var version = (long)Db.Scalar(db, "PRAGMA user_version")!;
        if (version < 0 || version > supported)
            throw new InvalidDataException($"{db.DataSource} has schema {version}; this version of memfind supports up to {supported}.");
        return version;
    }

    private static void Apply(SqliteConnection db, string script)
    {
        using var stream = typeof(SqliteSchema).Assembly.GetManifestResourceStream($"MemFind.Sql.{script}.sql")
            ?? throw new InvalidOperationException($"Missing embedded SQLite script {script}");
        using var reader = new StreamReader(stream);
        Db.Exec(db, reader.ReadToEnd());
    }
}
