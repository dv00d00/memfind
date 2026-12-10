using System.Globalization;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Memories;

internal static class MemoryVectors
{
    internal const string ItemColumns = "m.file, m.line, m.ts, m.theme, m.title, m.description, m.text_hash";

    public static bool Ready(SqliteConnection db, ModelSpec spec)
    {
        return SearchDatabase.HasModel(db, spec) && (long)Db.Scalar(db, "SELECT EXISTS (SELECT 1 FROM memories)")! != 0;
    }

    public static (int Count, string Model, long VectorBytes) Stats(SqliteConnection db, ModelSpec spec)
    {
        if (!SearchDatabase.HasModel(db, spec) || SearchDatabase.Setting(db, "built_at") is null)
        {
            return (0, "(none)", 0);
        }

        using var command = Db.Command(db, "SELECT count(*), coalesce(sum(length(vec)), 0) FROM memories");
        using var reader = command.ExecuteReader();
        reader.Read();
        return (reader.GetInt32(0), spec.Name, reader.GetInt64(1));
    }

    public static IndexFile? Load(SqliteConnection db, ModelSpec spec)
    {
        if (!SearchDatabase.HasModel(db, spec) || SearchDatabase.Setting(db, "built_at") is not { } built)
        {
            return null;
        }

        var index = new IndexFile
        {
            Model = spec.Name,
            Dim = spec.Dim,
            BuiltAt = built,
        };
        using var command = Db.Command(db, $"SELECT {ItemColumns}, m.vec FROM memories AS m ORDER BY m.id");
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            var item = ReadItem(reader);
            item.Vec = SqliteVectors.Widen(reader.GetFieldValue<byte[]>(7));
            index.Items.Add(item);
        }

        return index;
    }

    /// <summary>
    ///     Replaces every memory; with <paramref name="text" /> (one title and body per item) the full text is rewritten
    ///     in the same transaction, keyed by the new rows.
    /// </summary>
    public static void Replace(SqliteConnection db, ModelSpec spec, IndexFile index, IReadOnlyList<(string Title, string Body)>? text = null)
    {
        SqliteVectors.Initialize(db, "memories", "vec", spec.Dim);
        using var transaction = db.BeginTransaction();
        SearchDatabase.UseModel(db, spec);
        Db.Exec(db, "DELETE FROM memories");
        SearchDatabase.Set(db, "built_at", index.BuiltAt);
        using var insert = Db.Command(
            db,
            """
            INSERT INTO memories(file, line, ts, theme, title, description, text_hash, vec)
            VALUES($file, $line, $ts, $theme, $title, $description, $hash, vector_as_i8($vec, $dimensions))
            RETURNING id
            """,
            ("$dimensions", spec.Dim),
            ("$file", ""),
            ("$line", 0),
            ("$ts", DBNull.Value),
            ("$theme", ""),
            ("$title", ""),
            ("$description", ""),
            ("$hash", ""),
            ("$vec", Array.Empty<byte>())
        );
        insert.Prepare();
        var ids = new List<long>(index.Items.Count);
        foreach (var item in index.Items)
        {
            insert.Parameters["$file"].Value = item.File;
            insert.Parameters["$line"].Value = item.Line;
            insert.Parameters["$ts"].Value = (object?)item.Timestamp?.ToString("O") ?? DBNull.Value;
            insert.Parameters["$theme"].Value = item.Theme;
            insert.Parameters["$title"].Value = item.Title;
            insert.Parameters["$description"].Value = item.Description;
            insert.Parameters["$hash"].Value = item.TextHash;
            insert.Parameters["$vec"].Value = SqliteVectors.Quantize(item.Vec);
            ids.Add((long)insert.ExecuteScalar()!);
        }

        MemoryTextIndex.Write(db, ids, text ?? []);
        transaction.Commit();
    }

    /// <summary>The memory ids in item order.</summary>
    public static List<long> Ids(SqliteConnection db)
    {
        var ids = new List<long>();
        using var command = Db.Command(db, "SELECT id FROM memories ORDER BY id");
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            ids.Add(reader.GetInt64(0));
        }

        return ids;
    }

    public static List<(IndexItem Item, float Score)> Rank(SqliteConnection db, ModelSpec spec, float[] query, int k)
    {
        SqliteVectors.Initialize(db, "memories", "vec", spec.Dim);
        using var command = Db.Command(
            db,
            $"""
            SELECT {ItemColumns}, s.distance
            FROM vector_full_scan('memories', 'vec', $query, $k) AS s
            CROSS JOIN memories AS m ON m.id = s.rowid
            ORDER BY s.distance, m.id
            LIMIT $k
            """,
            ("$query", SqliteVectors.Quantize(query)),
            ("$k", Math.Max(0, k))
        );
        var hits = new List<(IndexItem, float)>();
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            hits.Add((ReadItem(reader), (float)SqliteVectors.Similarity(reader.GetDouble(7))));
        }

        return hits;
    }

    internal static IndexItem ReadItem(SqliteDataReader reader)
    {
        return new IndexItem
        {
            File = reader.GetString(0),
            Line = reader.GetInt32(1),
            Timestamp = reader.IsDBNull(2) ? null : DateTimeOffset.ParseExact(reader.GetString(2), "O", CultureInfo.InvariantCulture),
            Theme = reader.GetString(3),
            Title = reader.GetString(4),
            Description = reader.GetString(5),
            TextHash = reader.GetString(6),
        };
    }
}
