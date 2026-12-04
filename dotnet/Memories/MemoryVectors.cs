using System.Globalization;
using System.Runtime.InteropServices;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Memories;

internal static class MemoryVectors
{
    private const string ItemColumns = "m.file, m.line, m.ts, m.theme, m.title, m.description, m.text_hash";

    public static bool Ready(SqliteConnection db, ModelSpec spec)
    {
        return (long)Db.Scalar(
            db,
            """
            SELECT EXISTS (
                SELECT 1 FROM memory_vector_models AS model
                JOIN memory_vectors AS m USING (model)
                WHERE model.model = $model AND model.dimensions = $dimensions
            )
            """,
            ("$model", spec.Name),
            ("$dimensions", spec.Dim)
        )! != 0;
    }

    public static (int Count, string Model, long VectorBytes) Stats(SqliteConnection db, ModelSpec spec)
    {
        using var command = Db.Command(
            db,
            """
            SELECT count(m.id), model.model, coalesce(sum(length(m.vec)), 0)
            FROM memory_vector_models AS model
            LEFT JOIN memory_vectors AS m USING (model)
            WHERE model.model = $model AND model.dimensions = $dimensions
            GROUP BY model.model
            """,
            ("$model", spec.Name),
            ("$dimensions", spec.Dim)
        );
        using var reader = command.ExecuteReader();
        return reader.Read() ? (reader.GetInt32(0), reader.GetString(1), reader.GetInt64(2)) : (0, "(none)", 0);
    }

    public static IndexFile? Load(SqliteConnection db, ModelSpec spec)
    {
        using var metadata = Db.Command(
            db,
            "SELECT dimensions, built_at FROM memory_vector_models WHERE model = $model",
            ("$model", spec.Name)
        );
        using var state = metadata.ExecuteReader();
        if (!state.Read())
        {
            return null;
        }

        var index = new IndexFile { Model = spec.Name, Dim = state.GetInt32(0), BuiltAt = state.GetString(1) };
        state.Close();
        using var command = Db.Command(
            db,
            $"SELECT {ItemColumns}, m.vec FROM memory_vectors AS m WHERE m.model = $model ORDER BY m.id",
            ("$model", spec.Name)
        );
        using var reader = command.ExecuteReader();
        while (reader.Read())
        {
            var item = ReadItem(reader);
            item.Vec = MemoryMarshal.Cast<byte, float>(reader.GetFieldValue<byte[]>(7)).ToArray();
            index.Items.Add(item);
        }

        return index;
    }

    public static void Replace(SqliteConnection db, ModelSpec spec, IndexFile index)
    {
        SqliteVectors.Initialize(db, "memory_vectors", "vec", spec.Dim);
        using var transaction = db.BeginTransaction();
        Db.Exec(db, "DELETE FROM memory_vectors WHERE model = $model", ("$model", spec.Name));
        Db.Exec(
            db,
            """
            INSERT INTO memory_vector_models(model, dimensions, built_at)
            VALUES($model, $dimensions, $built)
            ON CONFLICT (model) DO UPDATE SET dimensions = excluded.dimensions, built_at = excluded.built_at
            """,
            ("$model", spec.Name), ("$dimensions", spec.Dim), ("$built", index.BuiltAt)
        );
        using var insert = Db.Command(
            db,
            """
            INSERT INTO memory_vectors(model, file, line, ts, theme, title, description, text_hash, vec)
            VALUES($model, $file, $line, $ts, $theme, $title, $description, $hash, vector_as_f32($vec, $dimensions))
            """,
            ("$model", spec.Name), ("$dimensions", spec.Dim), ("$file", ""), ("$line", 0),
            ("$ts", DBNull.Value), ("$theme", ""), ("$title", ""), ("$description", ""),
            ("$hash", ""), ("$vec", Array.Empty<byte>())
        );
        insert.Prepare();
        foreach (var item in index.Items)
        {
            insert.Parameters["$file"].Value = item.File;
            insert.Parameters["$line"].Value = item.Line;
            insert.Parameters["$ts"].Value = (object?)item.Timestamp?.ToString("O", CultureInfo.InvariantCulture) ?? DBNull.Value;
            insert.Parameters["$theme"].Value = item.Theme;
            insert.Parameters["$title"].Value = item.Title;
            insert.Parameters["$description"].Value = item.Description;
            insert.Parameters["$hash"].Value = item.TextHash;
            insert.Parameters["$vec"].Value = MemoryMarshal.AsBytes(item.Vec.AsSpan()).ToArray();
            insert.ExecuteNonQuery();
        }

        transaction.Commit();
    }

    public static List<(IndexItem Item, float Score)> Rank(SqliteConnection db, ModelSpec spec, float[] query, int k)
    {
        SqliteVectors.Initialize(db, "memory_vectors", "vec", spec.Dim);
        using var command = Db.Command(
            db,
            $"""
            SELECT {ItemColumns}, s.distance
            FROM vector_full_scan('memory_vectors', 'vec', $query) AS s
            JOIN memory_vectors AS m ON m.id = s.rowid
            WHERE m.model = $model
            ORDER BY s.distance, m.id
            LIMIT $k
            """,
            ("$query", MemoryMarshal.AsBytes(query.AsSpan()).ToArray()),
            ("$model", spec.Name),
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

    public static IndexItem? Find(SqliteConnection db, ModelSpec[] specs, string file, int line)
    {
        using var command = Db.Command(
            db,
            $"""
            SELECT {ItemColumns} FROM memory_vectors AS m
            WHERE m.model = $model AND m.file = $file AND m.line = $line
            ORDER BY m.id LIMIT 1
            """,
            ("$model", ""), ("$file", file), ("$line", line)
        );
        foreach (var spec in specs)
        {
            command.Parameters["$model"].Value = spec.Name;
            using var reader = command.ExecuteReader();
            if (reader.Read())
            {
                return ReadItem(reader);
            }
        }

        return null;
    }

    private static IndexItem ReadItem(SqliteDataReader reader)
    {
        return new IndexItem
        {
            File = reader.GetString(0),
            Line = reader.GetInt32(1),
            Timestamp = reader.IsDBNull(2)
                ? null
                : DateTimeOffset.ParseExact(reader.GetString(2), "O", CultureInfo.InvariantCulture),
            Theme = reader.GetString(3),
            Title = reader.GetString(4),
            Description = reader.GetString(5),
            TextHash = reader.GetString(6),
        };
    }
}
