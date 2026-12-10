using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace GemmaCpu.MatMul;

/// <summary>
///     The MethodImpl options of the hot kernels. By default AggressiveOptimization: compiled once, fully
///     optimised, at the first call, without tier 0 and without Dynamic PGO instrumentation. Built with
///     -p:KernelTiered=true they go through tiering like any other method (tier 0, instrumented tier, tier 1 with PGO).
/// </summary>
internal static class Hot
{
#if KERNEL_TIERED
    public const MethodImplOptions Options = 0;
#else
    public const MethodImplOptions Options = MethodImplOptions.AggressiveOptimization;
#endif
}

/// <summary>Row count of a micro-tile as a type, so the JIT compiles one kernel per count with dead rows removed.</summary>
internal interface IRows
{
    static abstract int Count { get; }
}

internal struct Rows1 : IRows
{
    public static int Count => 1;
}

internal struct Rows2 : IRows
{
    public static int Count => 2;
}

internal struct Rows3 : IRows
{
    public static int Count => 3;
}

internal struct Rows4 : IRows
{
    public static int Count => 4;
}

internal struct Rows5 : IRows
{
    public static int Count => 5;
}

internal struct Rows6 : IRows
{
    public static int Count => 6;
}

/// <summary>A compile-time switch.</summary>
internal interface IFlag
{
    static abstract bool On { get; }
}

internal struct Yes : IFlag
{
    public static bool On => true;
}

internal struct No : IFlag
{
    public static bool On => false;
}

/// <summary>What a micro-tile does with its accumulators: one row of the tile, columns [0, 8) and [8, 16).</summary>
internal interface IEpilogue
{
    static abstract void Store(in Epilogue epilogue, ref float output, int row, Vector256<float> low, Vector256<float> high);
}

/// <summary>Parameters of every epilogue; each one reads the fields it needs.</summary>
internal ref struct Epilogue
{
    public float Scale;
    public float ZeroPointScale; // scale * zero point of an int8 matrix
    public ReadOnlySpan<float> RowSums; // sum of each left row, from the tile's first row
}

/// <summary>output = scale * acc.</summary>
internal struct Plain : IEpilogue
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(in Epilogue epilogue, ref float output, int row, Vector256<float> low, Vector256<float> high)
    {
        var scale = Vector256.Create(epilogue.Scale);
        var scaledLow = low * scale;
        Vector256.StoreUnsafe(scaledLow, ref output);
        var scaledHigh = high * scale;
        Vector256.StoreUnsafe(scaledHigh, ref output, 8);
    }
}

/// <summary>output = scale * acc - scale * zeroPoint * rowSum: the product with the dequantised int8 matrix.</summary>
internal struct Affine : IEpilogue
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(in Epilogue epilogue, ref float output, int row, Vector256<float> low, Vector256<float> high)
    {
        var scale = Vector256.Create(epilogue.Scale);
        var term = Vector256.Create(epilogue.ZeroPointScale * epilogue.RowSums[row]);
        var affineLow = Fma.MultiplySubtract(low, scale, term);
        Vector256.StoreUnsafe(affineLow, ref output);
        var affineHigh = Fma.MultiplySubtract(high, scale, term);
        Vector256.StoreUnsafe(affineHigh, ref output, 8);
    }
}

/// <summary>How 16 consecutive elements of a right-matrix row become two float vectors.</summary>
internal interface IPanel
{
    static abstract Vector256<float> Low(ref byte row);
    static abstract Vector256<float> High(ref byte row);
}

/// <summary>int8 weights, sign-extended and converted in registers: no float copy of a weight exists.</summary>
internal struct Int8Panel : IPanel
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Low(ref byte row) => Kernels.ToFloat(ref row);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> High(ref byte row)
    {
        ref var highHalf = ref Unsafe.Add(ref row, 8);
        return Kernels.ToFloat(ref highHalf);
    }
}

internal struct FloatPanel : IPanel
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Low(ref byte row)
    {
        ref var values = ref Unsafe.As<byte, float>(ref row);
        return Vector256.LoadUnsafe(ref values);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> High(ref byte row)
    {
        ref var values = ref Unsafe.As<byte, float>(ref row);
        return Vector256.LoadUnsafe(ref values, 8);
    }
}

internal static class Kernels
{
    /// <summary>
    ///     The accumulators acc[r, 0..16) = sum over depth of left[r, i] * right[i, 0..16) for TRows rows, handed to
    ///     the epilogue TEpilogue. left is float with row stride leftStride; right has row stride rightStride bytes.
    /// </summary>
    [MethodImpl(Hot.Options)]
    public static void Tile<TRows, TPanel, TPrefetch, TEpilogue>(
        ref float left,
        int leftStride,
        ref byte right,
        nint rightStride,
        int depth,
        ref float output,
        int outputStride,
        in Epilogue epilogue
    )
        where TRows : struct, IRows
        where TPanel : struct, IPanel
        where TPrefetch : struct, IFlag
        where TEpilogue : struct, IEpilogue
    {
        var acc00 = Vector256<float>.Zero;
        var acc01 = Vector256<float>.Zero;
        var acc10 = Vector256<float>.Zero;
        var acc11 = Vector256<float>.Zero;
        var acc20 = Vector256<float>.Zero;
        var acc21 = Vector256<float>.Zero;
        var acc30 = Vector256<float>.Zero;
        var acc31 = Vector256<float>.Zero;
        var acc40 = Vector256<float>.Zero;
        var acc41 = Vector256<float>.Zero;
        var acc50 = Vector256<float>.Zero;
        var acc51 = Vector256<float>.Zero;
        ref var left0 = ref left;
        ref var left1 = ref TRows.Count > 1 ? ref Unsafe.Add(ref left, leftStride) : ref left;
        ref var left2 = ref TRows.Count > 2 ? ref Unsafe.Add(ref left, 2 * leftStride) : ref left;
        ref var left3 = ref TRows.Count > 3 ? ref Unsafe.Add(ref left, 3 * leftStride) : ref left;
        ref var left4 = ref TRows.Count > 4 ? ref Unsafe.Add(ref left, 4 * leftStride) : ref left;
        ref var left5 = ref TRows.Count > 5 ? ref Unsafe.Add(ref left, 5 * leftStride) : ref left;

        var ahead = PrefetchRows * rightStride;
        for (var i = 0; i < depth; i++)
        {
            if (TPrefetch.On)
            {
                Prefetch.ToL1(ref Unsafe.AddByteOffset(ref right, ahead));
            }

            var right0 = TPanel.Low(ref right);
            var right1 = TPanel.High(ref right);
            right = ref Unsafe.AddByteOffset(ref right, rightStride);
            var value = Vector256.Create(Unsafe.Add(ref left0, i));
            acc00 = Fma.MultiplyAdd(value, right0, acc00);
            acc01 = Fma.MultiplyAdd(value, right1, acc01);
            if (TRows.Count > 1)
            {
                value = Vector256.Create(Unsafe.Add(ref left1, i));
                acc10 = Fma.MultiplyAdd(value, right0, acc10);
                acc11 = Fma.MultiplyAdd(value, right1, acc11);
            }
            if (TRows.Count > 2)
            {
                value = Vector256.Create(Unsafe.Add(ref left2, i));
                acc20 = Fma.MultiplyAdd(value, right0, acc20);
                acc21 = Fma.MultiplyAdd(value, right1, acc21);
            }
            if (TRows.Count > 3)
            {
                value = Vector256.Create(Unsafe.Add(ref left3, i));
                acc30 = Fma.MultiplyAdd(value, right0, acc30);
                acc31 = Fma.MultiplyAdd(value, right1, acc31);
            }
            if (TRows.Count > 4)
            {
                value = Vector256.Create(Unsafe.Add(ref left4, i));
                acc40 = Fma.MultiplyAdd(value, right0, acc40);
                acc41 = Fma.MultiplyAdd(value, right1, acc41);
            }
            if (TRows.Count > 5)
            {
                value = Vector256.Create(Unsafe.Add(ref left5, i));
                acc50 = Fma.MultiplyAdd(value, right0, acc50);
                acc51 = Fma.MultiplyAdd(value, right1, acc51);
            }
        }

        TEpilogue.Store(epilogue, ref output, 0, acc00, acc01);
        if (TRows.Count > 1)
        {
            TEpilogue.Store(epilogue, ref Unsafe.Add(ref output, outputStride), 1, acc10, acc11);
        }
        if (TRows.Count > 2)
        {
            TEpilogue.Store(epilogue, ref Unsafe.Add(ref output, 2 * outputStride), 2, acc20, acc21);
        }
        if (TRows.Count > 3)
        {
            TEpilogue.Store(epilogue, ref Unsafe.Add(ref output, 3 * outputStride), 3, acc30, acc31);
        }
        if (TRows.Count > 4)
        {
            TEpilogue.Store(epilogue, ref Unsafe.Add(ref output, 4 * outputStride), 4, acc40, acc41);
        }
        if (TRows.Count > 5)
        {
            TEpilogue.Store(epilogue, ref Unsafe.Add(ref output, 5 * outputStride), 5, acc50, acc51);
        }
    }

    /// <summary>
    ///     rows rows of left times one 16-column block of right, dispatched to the kernel for that row count.
    ///     left starts at the tile's first row, right at the block's first column, output at both.
    /// </summary>
    public static void Block<TPanel, TPrefetch, TEpilogue>(
        ReadOnlySpan<float> left,
        int leftStride,
        ReadOnlySpan<byte> right,
        nint rightStride,
        int depth,
        Span<float> output,
        int outputStride,
        in Epilogue epilogue,
        int rows
    )
        where TPanel : struct, IPanel
        where TPrefetch : struct, IFlag
        where TEpilogue : struct, IEpilogue
    {
        ref var leftStart = ref MemoryMarshal.GetReference(left);
        ref var rightStart = ref MemoryMarshal.GetReference(right);
        ref var outputStart = ref MemoryMarshal.GetReference(output);
        switch (rows)
        {
            case 6:
                Tile<Rows6, TPanel, TPrefetch, TEpilogue>(ref leftStart, leftStride, ref rightStart, rightStride, depth, ref outputStart, outputStride, epilogue);
                break;
            case 5:
                Tile<Rows5, TPanel, TPrefetch, TEpilogue>(ref leftStart, leftStride, ref rightStart, rightStride, depth, ref outputStart, outputStride, epilogue);
                break;
            case 4:
                Tile<Rows4, TPanel, TPrefetch, TEpilogue>(ref leftStart, leftStride, ref rightStart, rightStride, depth, ref outputStart, outputStride, epilogue);
                break;
            case 3:
                Tile<Rows3, TPanel, TPrefetch, TEpilogue>(ref leftStart, leftStride, ref rightStart, rightStride, depth, ref outputStart, outputStride, epilogue);
                break;
            case 2:
                Tile<Rows2, TPanel, TPrefetch, TEpilogue>(ref leftStart, leftStride, ref rightStart, rightStride, depth, ref outputStart, outputStride, epilogue);
                break;
            default:
                Tile<Rows1, TPanel, TPrefetch, TEpilogue>(ref leftStart, leftStride, ref rightStart, rightStride, depth, ref outputStart, outputStride, epilogue);
                break;
        }
    }

    /// <summary>8 int8 values, sign-extended to int32 and converted to float.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> ToFloat(ref byte values)
    {
        var longs = Unsafe.ReadUnaligned<long>(ref values);
        var vector128Bytes = Vector128.CreateScalarUnsafe(longs).AsSByte();
        var int32 = Avx2.ConvertToVector256Int32(vector128Bytes);
        return Avx.ConvertToVector256Single(int32);
    }

    /// <summary>
    ///     How many right-matrix rows ahead the first pass over a weight block prefetches. A const, not a static readonly
    ///     read from the environment: under NativeAOT a static field read in the kernel is a class-initialisation
    ///     check with a helper call, and that call made RyuJIT keep two accumulators on the stack in the hot loop
    ///     (the float path ran at half speed). Under the JIT, tier 1 had already folded the field to a constant.
    /// </summary>
    public const int PrefetchRows = 32;

    /// <summary>The row tiles of rows rows: as even as possible, 6 rows at most.</summary>
    public static int Tiles(int rows) => (rows + 5) / 6;

    public static (int Start, int Rows) TileAt(int rows, int tile)
    {
        var tiles = Tiles(rows);
        var size = rows / tiles;
        var extra = rows % tiles;
        var start = tile * size + Math.Min(tile, extra);
        var count = size + (tile < extra ? 1 : 0);
        return (start, count);
    }

    public static float Sum(ReadOnlySpan<float> values)
    {
        ref var start = ref MemoryMarshal.GetReference(values);
        var acc = Vector256<float>.Zero;
        var i = 0;
        for (; i + 8 <= values.Length; i += 8)
        {
            acc += Vector256.LoadUnsafe(ref start, (nuint)i);
        }

        var sum = Vector256.Sum(acc);
        for (; i < values.Length; i++)
        {
            sum += values[i];
        }

        return sum;
    }
}
