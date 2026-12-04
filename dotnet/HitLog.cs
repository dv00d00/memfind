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
        try
        {
            db.Open();
            SqliteSchema.PrepareHits(db);
        }
        catch
        {
            db.Dispose();
            throw;
        }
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
