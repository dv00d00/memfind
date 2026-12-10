using System.Collections.Concurrent;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.Chats;

/// <summary>
///     The serve host's copy of chat_prefix: the int8 rows of 256 bytes in one buffer, with their ids, read at one chat
///     stamp. A request whose store has that stamp scans the buffer instead of the table. Any other request scans the
///     table and starts one background reload, which replaces the matrix when it is done.
/// </summary>
internal sealed class ChatPrefixMatrix
{
    private const int Width = SearchDatabase.ChatPrefix;
    private const int Alignment = 64;
    private static readonly ConcurrentDictionary<string, StoreState> Stores = new(Paths.Comparer);

    // Pinned, so the rows keep the 64-byte alignment they start at: unaligned rows scanned 3-5% slower.
    private readonly sbyte[] buffer;
    private readonly int start;
    private readonly long[] ids;
    private readonly float[] inverseNorms;

    private ChatPrefixMatrix(long stamp, int count)
    {
        Stamp = stamp;
        buffer = GC.AllocateUninitializedArray<sbyte>(count * Width + Alignment, pinned: true);
        start = (int)((Alignment - Marshal.UnsafeAddrOfPinnedArrayElement(buffer, 0) % Alignment) % Alignment);
        ids = new long[count];
        inverseNorms = new float[count];
    }

    /// <summary>Set by the serve host; the CLI and the in-process hook scan the table.</summary>
    public static bool Resident { get; set; }

    public long Stamp { get; }

    public int Count => ids.Length;

    private long Bytes => (long)Count * Width;

    /// <summary>
    ///     The ids of the <paramref name="take" /> rows nearest <paramref name="query" /> from the host's matrix, or null
    ///     when it holds none at the store's stamp; then a reload starts unless one is running.
    /// </summary>
    public static List<long>? Top(string root, SqliteConnection db, ReadOnlySpan<byte> query, int take)
    {
        if (!Resident)
        {
            return null;
        }

        var stamp = SearchDatabase.ChatStamp(db);
        var state = Stores.GetOrAdd(Path.GetFullPath(root), _ => new StoreState());
        var matrix = Volatile.Read(ref state.Matrix);
        if (stamp is { } current && matrix?.Stamp == current)
        {
            return matrix.Nearest(MemoryMarshal.Cast<byte, sbyte>(query), take);
        }

        if (stamp is { } changed && Interlocked.Read(ref state.IncompleteStamp) != changed
            && Interlocked.Exchange(ref state.Reloading, 1) == 0)
        {
            Console.Error.WriteLine($"chat prefix matrix stale (have {matrix?.Stamp.ToString() ?? "none"}, store {changed}): reloading");
            Task.Run(() => Reload(root, state));
        }

        return null;
    }

    private static void Reload(string root, StoreState state)
    {
        try
        {
            var clock = Stopwatch.StartNew();
            using var db = SearchDatabase.Open(root, false);
            var (stamp, matrix) = Load(db);
            if (matrix is null)
            {
                if (stamp >= 0)
                {
                    Interlocked.Exchange(ref state.IncompleteStamp, stamp);
                    Console.Error.WriteLine($"chat prefix matrix not loaded at stamp {stamp}: the table does not match chats");
                }

                return;
            }

            Volatile.Write(ref state.Matrix, matrix);
            Console.Error.WriteLine(
                $"chat prefix matrix: {matrix.Count} rows, {matrix.Bytes / 1048576.0:F1} MiB, stamp {stamp}, loaded in {clock.ElapsedMilliseconds} ms"
            );
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"chat prefix matrix not loaded: {e.Message}");
        }
        finally
        {
            Volatile.Write(ref state.Reloading, 0);
        }
    }

    /// <summary>
    ///     Reads chat_prefix with the stamp it belongs to. The matrix is null when the table does not match chats, or when
    ///     an index run committed during the read (then the stamp is -1 and the next request loads again).
    /// </summary>
    internal static (long Stamp, ChatPrefixMatrix? Matrix) Load(SqliteConnection db)
    {
        if (SearchDatabase.ChatStamp(db) is not { } stamp)
        {
            return (-1, null);
        }

        var count = (long)Db.Scalar(db, "SELECT count(*) FROM chat_prefix")!;
        if (count != (long)Db.Scalar(db, "SELECT count(*) FROM chats")!)
        {
            return (stamp, null);
        }

        var matrix = new ChatPrefixMatrix(stamp, (int)count);
        var vector = new byte[Width];
        var read = 0;
        using (var command = Db.Command(db, "SELECT id, vec FROM chat_prefix ORDER BY id LIMIT $count", ("$count", count)))
        using (var reader = command.ExecuteReader())
        {
            while (reader.Read())
            {
                if (reader.GetBytes(1, 0, vector, 0, Width) != Width)
                {
                    return (stamp, null);
                }

                var row = matrix.buffer.AsSpan(matrix.start + read * Width, Width);
                MemoryMarshal.Cast<byte, sbyte>(vector).CopyTo(row);
                var squares = 0;
                foreach (var value in row)
                {
                    squares += value * value;
                }

                matrix.ids[read] = reader.GetInt64(0);
                matrix.inverseNorms[read] = squares == 0 ? 0f : 1f / MathF.Sqrt(squares);
                read++;
            }
        }

        // Every chat write moves the stamp, so an unchanged stamp means the rows are the ones it names.
        return read == count && SearchDatabase.ChatStamp(db) == stamp ? (stamp, matrix) : (-1, null);
    }

    /// <summary>The ids of the <paramref name="take" /> rows with the highest cosine to the query; ties go to the lower id.</summary>
    internal List<long> Nearest(ReadOnlySpan<sbyte> query, int take)
    {
        var signs = query.ToArray();
        var magnitudes = new byte[Width];
        for (var i = 0; i < Width; i++)
        {
            magnitudes[i] = (byte)Math.Abs(signs[i]);
        }

        ref var rows = ref MemoryMarshal.GetArrayDataReference(buffer);
        ref var sign = ref MemoryMarshal.GetArrayDataReference(signs);
        ref var magnitude = ref MemoryMarshal.GetArrayDataReference(magnitudes);
        var kept = new PriorityQueue<int, (float Score, int Row)>(take, WeakestFirst.Instance);
        for (var row = 0; row < Count; row++)
        {
            var score = Dot(ref rows, (nuint)(start + row * Width), ref sign, ref magnitude) * inverseNorms[row];
            if (kept.Count < take)
            {
                kept.Enqueue(row, (score, row));
            }
            else if (kept.TryPeek(out _, out var weakest) && (score > weakest.Score || (score == weakest.Score && row < weakest.Row)))
            {
                kept.DequeueEnqueue(row, (score, row));
            }
        }

        return kept.UnorderedItems.Select(item => ids[item.Element]).ToList();
    }

    /// <summary>
    ///     The int8 dot product of one stored row with the query. AVX2 multiplies |query| by the row with the query's
    ///     sign applied, which is exact because no stored or query byte is -128. A dot of widened Vector256 values is
    ///     exact too, but stage 1 took 61-67% longer with it.
    /// </summary>
    private static int Dot(ref sbyte rows, nuint offset, ref sbyte sign, ref byte magnitude)
    {
        if (Avx2.IsSupported)
        {
            var ones = Vector256.Create((short)1);
            var sum = Vector256<int>.Zero;
            for (nuint i = 0; i < Width; i += 32)
            {
                var signed = Avx2.Sign(Vector256.LoadUnsafe(ref rows, offset + i), Vector256.LoadUnsafe(ref sign, i));
                var pairs = Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref magnitude, i), signed);
                sum = Avx2.Add(sum, Avx2.MultiplyAddAdjacent(pairs, ones));
            }

            return Vector256.Sum(sum);
        }

        var dot = 0;
        var row = MemoryMarshal.CreateReadOnlySpan(ref rows, (int)offset + Width)[(int)offset..];
        var query = MemoryMarshal.CreateReadOnlySpan(ref sign, Width);
        for (var i = 0; i < Width; i++)
        {
            dot += row[i] * query[i];
        }

        return dot;
    }

    /// <summary>Orders the kept candidates weakest first: the lower score, then the higher row.</summary>
    private sealed class WeakestFirst : IComparer<(float Score, int Row)>
    {
        public static readonly WeakestFirst Instance = new();

        public int Compare((float Score, int Row) left, (float Score, int Row) right)
        {
            return left.Score != right.Score ? left.Score.CompareTo(right.Score) : right.Row.CompareTo(left.Row);
        }
    }

    private sealed class StoreState
    {
        public ChatPrefixMatrix? Matrix;
        public int Reloading;
        public long IncompleteStamp = -1;
    }
}
