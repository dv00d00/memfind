using MemFind;
using MemFind.Search;
using MemFind.Usage;
using Microsoft.Data.Sqlite;

internal static class SchemaContracts
{
    public static void Run(string root)
    {
        var path = Path.Combine(root, "schema-contract.db");
        using var db = new SqliteConnection(
            new SqliteConnectionStringBuilder { DataSource = path, Pooling = false }.ToString()
        );
        db.Open();
        Db.Exec(
            db,
            """
            CREATE TABLE events(id INTEGER PRIMARY KEY, event_key BLOB NOT NULL UNIQUE,
                                at_utc_ticks INTEGER NOT NULL, action TEXT NOT NULL, session TEXT);
            INSERT INTO events VALUES(1, X'01', 17, 'opened', 'session');
            """
        );
        HitLog.PrepareSchema(db);
        HitLog.PrepareSchema(db);
        if (
            Db.Scalar(
                db,
                "SELECT action FROM events WHERE provider IS NULL AND turn IS NULL AND at_utc_ticks = 17"
            ) as string
                != "opened"
            || Db.Scalar(db, "PRAGMA user_version") is not 1L
        )
        {
            throw new InvalidDataException(
                "Upgrading the unversioned hit log lost the observation or version."
            );
        }

        Db.Exec(db, "PRAGMA user_version = 100");
        foreach (var prepare in new[] { HitLog.PrepareSchema, SearchDatabase.PrepareSchema })
        {
            try
            {
                prepare(db);
            }
            catch (InvalidDataException)
            {
                continue;
            }

            throw new InvalidOperationException("Accepted an unsupported schema version.");
        }

        if (
            Db.Scalar(db, "PRAGMA user_version") is not 100L
            || Db.Scalar(db, "SELECT COUNT(*) FROM events") is not 1L
        )
        {
            throw new InvalidOperationException("Changed a newer database.");
        }
    }
}
