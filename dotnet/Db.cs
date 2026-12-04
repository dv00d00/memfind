using Microsoft.Data.Sqlite;

namespace MemFind;

internal static class Db
{
    public static int Exec(
        SqliteConnection c,
        string sql,
        params (string Name, object? Value)[] args
    )
    {
        using var command = Command(c, sql, args);
        return command.ExecuteNonQuery();
    }

    public static object? Scalar(
        SqliteConnection c,
        string sql,
        params (string Name, object? Value)[] args
    )
    {
        using var command = Command(c, sql, args);
        return command.ExecuteScalar();
    }

    public static SqliteCommand Command(
        SqliteConnection c,
        string sql,
        params (string Name, object? Value)[] args
    )
    {
        var command = c.CreateCommand();
        command.CommandText = sql;
        foreach (var (name, value) in args)
        {
            command.Parameters.AddWithValue(name, value ?? DBNull.Value);
        }

        return command;
    }
}
