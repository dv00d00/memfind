using Microsoft.Data.Sqlite;

namespace MemFind;

internal sealed record SearchHit(string Source, string File, long Line, int? Chunk, string? Type, double? Score);

internal sealed class HitLog : IDisposable
{
    private readonly SqliteConnection db;

    public HitLog(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
        db = new SqliteConnection(new SqliteConnectionStringBuilder
        {
            DataSource = path, DefaultTimeout = 10, Pooling = false, ForeignKeys = true,
        }.ToString());
        db.Open();
        using var transaction = db.BeginTransaction();
        Db.Exec(db, """
            CREATE TABLE IF NOT EXISTS events(
                id INTEGER PRIMARY KEY,
                event_key BLOB NOT NULL UNIQUE,
                at_utc_ticks INTEGER NOT NULL,
                action TEXT NOT NULL,
                session TEXT,
                provider TEXT,
                turn TEXT);
            CREATE TABLE IF NOT EXISTS sources(
                id INTEGER PRIMARY KEY,
                source TEXT NOT NULL,
                file TEXT NOT NULL,
                UNIQUE(source, file));
            CREATE TABLE IF NOT EXISTS hits(
                event_id INTEGER NOT NULL REFERENCES events(id),
                position INTEGER NOT NULL,
                source_id INTEGER NOT NULL REFERENCES sources(id),
                line INTEGER NOT NULL,
                chunk INTEGER,
                note_type TEXT,
                display_score REAL,
                PRIMARY KEY(event_id, position)) WITHOUT ROWID;
            """);
        // The local prototype predates provider and turn. Preserve any observations already collected.
        foreach (var column in new[] { "provider", "turn" })
            if (Db.Scalar(db, "SELECT 1 FROM pragma_table_info('events') WHERE name = $name", ("$name", column)) is null)
                Db.Exec(db, $"ALTER TABLE events ADD COLUMN {column} TEXT");
        transaction.Commit();
    }

    public SqliteTransaction BeginBatch() => db.BeginTransaction();
    public void Dispose() => db.Dispose();

    public bool Insert(Guid eventKey, DateTimeOffset occurredAt, string action, string provider,
        string session, string? turn, IReadOnlyList<SearchHit> hits)
    {
        var eventId = Db.Scalar(db, """
            INSERT INTO events(event_key, at_utc_ticks, action, session, provider, turn)
            VALUES ($key, $at, $action, $session, $provider, $turn)
            ON CONFLICT(event_key) DO NOTHING RETURNING id
            """, ("$key", eventKey.ToByteArray(bigEndian: true)), ("$at", occurredAt.UtcTicks),
            ("$action", action), ("$session", session), ("$provider", provider), ("$turn", turn));
        if (eventId is null)
            return false;

        for (int i = 0; i < hits.Count; i++)
        {
            var hit = hits[i];
            Db.Exec(db, """
                INSERT INTO sources(source, file) VALUES ($source, $file)
                ON CONFLICT(source, file) DO NOTHING
                """, ("$source", hit.Source), ("$file", hit.File));
            Db.Exec(db, """
                INSERT INTO hits(event_id, position, source_id, line, chunk, note_type, display_score)
                VALUES ($event, $position, (SELECT id FROM sources WHERE source = $source AND file = $file),
                        $line, $chunk, $type, $score)
                """, ("$event", eventId), ("$position", i + 1), ("$source", hit.Source), ("$file", hit.File),
                ("$line", hit.Line), ("$chunk", hit.Chunk), ("$type", hit.Type), ("$score", hit.Score));
        }
        return true;
    }
}
