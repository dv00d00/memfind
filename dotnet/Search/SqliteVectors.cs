using System.Globalization;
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
            ("$options", string.Create(CultureInfo.InvariantCulture, $"type=FLOAT32,dimension={dimensions},distance=COSINE,normalized=1"))
        );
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
