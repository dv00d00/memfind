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

        using (var search = new SqliteConnection("Data Source=:memory:"))
        {
            search.Open();
            SearchDatabase.PrepareSchema(search);
            Db.Exec(search, "INSERT INTO collections VALUES('guides', '/manuals', '2026-01-01'); PRAGMA user_version = 1");
            SearchDatabase.PrepareSchema(search);
            if (Db.Scalar(search, "SELECT root FROM collections WHERE name = 'guides'") as string != "/manuals")
            {
                throw new InvalidDataException("Rebuilding derived tables must preserve registered collection roots.");
            }
        }

        using (var search = new SqliteConnection("Data Source=:memory:"))
        {
            search.Open();
            SqliteSchema.Apply(search, "search-v2");
            Db.Exec(search, """
                INSERT INTO collections VALUES('existing','/old-root','2026-01-01');
                INSERT INTO doc_vec(model,passage_id,v) VALUES('legacy-model',5,X'0000803F000080BE');
                PRAGMA user_version = 2;
                """);
            SearchDatabase.PrepareSchema(search);
            if (!SearchDatabase.Ready(search) || Db.Scalar(search,"SELECT hex(v) FROM doc_vec WHERE passage_id=5") as string != "7FE0"
                || Db.Scalar(search,"SELECT root FROM collections WHERE name='existing'") as string != "/old-root"
                || Db.Scalar(search,"SELECT sqlite_version()") as string != "3.54.1"
                || Db.Scalar(search,"SELECT vector_version()") as string != "1.2.0")
            {
                throw new InvalidDataException("v2 upgrade must retain documents and registrations and load the pinned vector runtime.");
            }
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
