using Microsoft.Data.Sqlite;

namespace MemFind;

internal static class SqliteSchema
{
    public static long ReadVersion(SqliteConnection db, int supported)
    {
        var version = (long)Db.Scalar(db, "PRAGMA user_version")!;
        if (version < 0 || version > supported)
        {
            throw new InvalidDataException(
                $"{db.DataSource} has schema {version}; this version of memfind supports up to {supported}."
            );
        }

        return version;
    }

    public static void Apply(SqliteConnection db, string script, params (string Name, object? Value)[] args)
    {
        using var stream =
            typeof(SqliteSchema).Assembly.GetManifestResourceStream($"MemFind.Sql.{script}.sql")
            ?? throw new InvalidOperationException($"Missing embedded SQLite script {script}");
        using var reader = new StreamReader(stream);
        Db.Exec(db, reader.ReadToEnd(), args);
    }
}
