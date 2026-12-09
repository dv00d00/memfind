using System.Runtime.CompilerServices;
using Microsoft.Data.Sqlite;
using SQLitePCL;

namespace MemFind.Search;

internal static class SqliteVectors
{
    private const string SqliteVersion = "3.54.1";
    private const string VectorVersion = "1.2.0";
    private static readonly ConditionalWeakTable<sqlite3, object> Loaded = new();

    public static void Load(SqliteConnection db)
    {
        var handle = db.Handle ?? throw new InvalidOperationException("SQLite connection must be open.");
        Loaded.GetValue(handle, _ =>
        {
            RequireVersion(Db.Scalar(db, "SELECT sqlite_version()"), SqliteVersion, "SQLite");

            var library = OperatingSystem.IsWindows() ? "vector.dll" : OperatingSystem.IsMacOS() ? "vector.dylib" : "vector.so";
            db.LoadExtension(Path.Combine(AppContext.BaseDirectory, "sqlite-vector", library), "sqlite3_vector_init");
            RequireVersion(Db.Scalar(db, "SELECT vector_version()"), VectorVersion, "SQLite Vector");
            return new object();
        });
    }

    public static void Initialize(SqliteConnection db, string table, string column, int dimensions)
    {
        Load(db);
        Db.Scalar(
            db,
            "SELECT vector_init($table, $column, $options)",
            ("$table", table),
            ("$column", column),
            ("$options", $"type=INT8,dimension={dimensions},distance=COSINE")
        );
    }

    /// <summary>The stored and query form of a vector: int8 scaled by its own max |x| / 127, no scale kept (cosine ignores it).</summary>
    public static byte[] Quantize(ReadOnlySpan<float> vector)
    {
        var bytes = new byte[vector.Length];
        Quantize(vector, bytes);
        return bytes;
    }

    public static void Quantize(ReadOnlySpan<float> vector, Span<byte> destination)
    {
        var max = 0f;
        foreach (var x in vector)
        {
            max = Math.Max(max, Math.Abs(x));
        }

        var scale = max / 127f;
        for (var i = 0; i < vector.Length; i++)
        {
            destination[i] = scale == 0f
                ? (byte)0
                : (byte)(sbyte)Math.Clamp(MathF.Round(vector[i] / scale, MidpointRounding.ToEven), -127f, 127f);
        }
    }

    /// <summary>A stored int8 vector widened to float; quantizing it again gives the same bytes.</summary>
    public static float[] Widen(ReadOnlySpan<byte> vector)
    {
        var floats = new float[vector.Length];
        for (var i = 0; i < vector.Length; i++)
        {
            floats[i] = (sbyte)vector[i];
        }

        return floats;
    }

    /// <summary>
    ///     ", $k" when no row of another model exists (<paramref name="otherModel" /> selects one), so the scan keeps
    ///     only the best k and the joins see k rows; otherwise "", because a model filter after a k-limited scan
    ///     could return fewer than k.
    /// </summary>
    public static string ScanLimit(SqliteConnection db, string otherModel, ModelSpec spec, int k)
    {
        return k > 0 && (long)Db.Scalar(db, $"SELECT NOT EXISTS ({otherModel})", ("$model", spec.Name))! != 0
            ? ", $k"
            : "";
    }

    public static double Similarity(double distance)
    {
        return 1d - distance;
    }

    private static void RequireVersion(object? actual, string expected, string name)
    {
        if (!Equals(actual, expected))
        {
            throw new InvalidOperationException($"Expected {name} {expected}, loaded {actual}.");
        }
    }
}
