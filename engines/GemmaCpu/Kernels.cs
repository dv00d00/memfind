using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace GemmaCpu;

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
    static abstract int N { get; }
}

internal struct R1 : IRows
{
    public static int N => 1;
}

internal struct R2 : IRows
{
    public static int N => 2;
}

internal struct R3 : IRows
{
    public static int N => 3;
}

internal struct R4 : IRows
{
    public static int N => 4;
}

internal struct R5 : IRows
{
    public static int N => 5;
}

internal struct R6 : IRows
{
    public static int N => 6;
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

/// <summary>What a micro-tile does with its accumulators: row r of the tile, columns [0, 8) and [8, 16).</summary>
internal unsafe interface IEpilogue
{
    static abstract void Store(Epilogue* e, float* c, int r, Vector256<float> lo, Vector256<float> hi);
}

/// <summary>Parameters of every epilogue; each one reads the fields it needs.</summary>
internal unsafe struct Epilogue
{
    public float Scale;
    public float ZpScale; // scale * zero point of an int8 matrix
    public float* RowSum; // sum of each A row, at the tile's first row
}

/// <summary>c = scale * acc.</summary>
internal unsafe struct Plain : IEpilogue
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(Epilogue* e, float* c, int r, Vector256<float> lo, Vector256<float> hi)
    {
        var s = Vector256.Create(e->Scale);
        Avx.Store(c, lo * s);
        Avx.Store(c + 8, hi * s);
    }
}

/// <summary>c = scale * acc - scale * zeroPoint * rowsum: the product with the dequantised int8 matrix.</summary>
internal unsafe struct Affine : IEpilogue
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(Epilogue* e, float* c, int r, Vector256<float> lo, Vector256<float> hi)
    {
        var s = Vector256.Create(e->Scale);
        var t = Vector256.Create(e->ZpScale * e->RowSum[r]);
        Avx.Store(c, Fma.MultiplySubtract(lo, s, t));
        Avx.Store(c + 8, Fma.MultiplySubtract(hi, s, t));
    }
}

/// <summary>How 16 consecutive elements of a B row become two float vectors.</summary>
internal unsafe interface IPanel
{
    static abstract int ElementSize { get; }
    static abstract Vector256<float> Lo(byte* p);
    static abstract Vector256<float> Hi(byte* p);
}

/// <summary>int8 weights, sign-extended and converted in registers: no float copy of a weight exists.</summary>
internal unsafe struct Int8Panel : IPanel
{
    public static int ElementSize => 1;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Lo(byte* p) => Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32((sbyte*)p));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Hi(byte* p) => Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32((sbyte*)p + 8));
}

internal unsafe struct FloatPanel : IPanel
{
    public static int ElementSize => 4;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Lo(byte* p) => Avx.LoadVector256((float*)p);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Hi(byte* p) => Avx.LoadVector256((float*)p + 8);
}

internal static unsafe class Kernels
{
    /// <summary>
    ///     The accumulators acc[r, 0..16) = sum_k A[r, k] * B[k, 0..16) for TR rows, handed to the epilogue TE.
    ///     A is float with row stride lda; B has row stride ldb bytes.
    /// </summary>
    [MethodImpl(Hot.Options)]
    public static void Tile<TR, TB, TP, TE>(float* a, int lda, byte* b, long ldb, int k, float* c, int ldc, Epilogue* e)
        where TR : struct, IRows
        where TB : struct, IPanel
        where TP : struct, IFlag
        where TE : struct, IEpilogue
    {
        var c00 = Vector256<float>.Zero;
        var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero;
        var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero;
        var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero;
        var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero;
        var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero;
        var c51 = Vector256<float>.Zero;
        var a0 = a;
        var a1 = a + lda;
        var a2 = a + 2 * lda;
        var a3 = a + 3 * lda;
        var a4 = a + 4 * lda;
        var a5 = a + 5 * lda;

        var ahead = PrefetchRows * ldb;
        for (var i = 0; i < k; i++)
        {
            if (TP.On)
            {
                Sse.Prefetch0(b + ahead);
            }

            var b0 = TB.Lo(b);
            var b1 = TB.Hi(b);
            b += ldb;
            var x = Vector256.Create(a0[i]);
            c00 = Fma.MultiplyAdd(x, b0, c00);
            c01 = Fma.MultiplyAdd(x, b1, c01);
            if (TR.N > 1)
            {
                x = Vector256.Create(a1[i]);
                c10 = Fma.MultiplyAdd(x, b0, c10);
                c11 = Fma.MultiplyAdd(x, b1, c11);
            }
            if (TR.N > 2)
            {
                x = Vector256.Create(a2[i]);
                c20 = Fma.MultiplyAdd(x, b0, c20);
                c21 = Fma.MultiplyAdd(x, b1, c21);
            }
            if (TR.N > 3)
            {
                x = Vector256.Create(a3[i]);
                c30 = Fma.MultiplyAdd(x, b0, c30);
                c31 = Fma.MultiplyAdd(x, b1, c31);
            }
            if (TR.N > 4)
            {
                x = Vector256.Create(a4[i]);
                c40 = Fma.MultiplyAdd(x, b0, c40);
                c41 = Fma.MultiplyAdd(x, b1, c41);
            }
            if (TR.N > 5)
            {
                x = Vector256.Create(a5[i]);
                c50 = Fma.MultiplyAdd(x, b0, c50);
                c51 = Fma.MultiplyAdd(x, b1, c51);
            }
        }

        TE.Store(e, c, 0, c00, c01);
        if (TR.N > 1)
        {
            TE.Store(e, c + ldc, 1, c10, c11);
        }
        if (TR.N > 2)
        {
            TE.Store(e, c + 2 * ldc, 2, c20, c21);
        }
        if (TR.N > 3)
        {
            TE.Store(e, c + 3 * ldc, 3, c30, c31);
        }
        if (TR.N > 4)
        {
            TE.Store(e, c + 4 * ldc, 4, c40, c41);
        }
        if (TR.N > 5)
        {
            TE.Store(e, c + 5 * ldc, 5, c50, c51);
        }
    }

    public static void Block<TB, TP, TE>(float* a, int lda, byte* b, long ldb, int k, float* c, int ldc, Epilogue* e, int rows)
        where TB : struct, IPanel
        where TP : struct, IFlag
        where TE : struct, IEpilogue
    {
        switch (rows)
        {
            case 6:
                Tile<R6, TB, TP, TE>(a, lda, b, ldb, k, c, ldc, e);
                break;
            case 5:
                Tile<R5, TB, TP, TE>(a, lda, b, ldb, k, c, ldc, e);
                break;
            case 4:
                Tile<R4, TB, TP, TE>(a, lda, b, ldb, k, c, ldc, e);
                break;
            case 3:
                Tile<R3, TB, TP, TE>(a, lda, b, ldb, k, c, ldc, e);
                break;
            case 2:
                Tile<R2, TB, TP, TE>(a, lda, b, ldb, k, c, ldc, e);
                break;
            default:
                Tile<R1, TB, TP, TE>(a, lda, b, ldb, k, c, ldc, e);
                break;
        }
    }

    /// <summary>
    ///     c[r, 0..16) = GeluTanh(gate[r, 0..16)) * c[r, 0..16) for a tile just written. It runs outside the
    ///     kernel: a call to Vector256.Exp inside the kernel's epilogue made RyuJIT spill two accumulators to the
    ///     stack on every iteration of the hot loop.
    /// </summary>
    public static void GeluMulTile(float* gate, float* c, int ldc, int rows)
    {
        for (var r = 0; r < rows; r++)
        {
            var g = gate + r * 16;
            var y = c + r * ldc;
            Avx.Store(y, Gelu(Avx.LoadVector256(g)) * Avx.LoadVector256(y));
            Avx.Store(y + 8, Gelu(Avx.LoadVector256(g + 8)) * Avx.LoadVector256(y + 8));
        }
    }

    /// <summary>GeluTanh(x) = x / (1 + exp(-2z)), z = sqrt(2/pi) (x + 0.044715 x^3), since 0.5 (1 + tanh z) = sigmoid(2z).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Gelu(Vector256<float> x)
    {
        var z = Vector256.Create(-2f * 0.7978845608028654f) * Fma.MultiplyAdd(Vector256.Create(0.044715f) * x * x, x, x);
        return x / (Vector256.Create(1f) + Vector256.Exp(z));
    }

    /// <summary>
    ///     C[r, 0..16) = scale * sum_k A[r, k] * B[k, 0..16) - rowTerm[r], for TR rows.
    ///     A is float with row stride lda; B has row stride ldb bytes. rowTerm may be null.
    /// </summary>
    [MethodImpl(Hot.Options)]
    public static void Tile<TR, TB, TP>(float* a, int lda, byte* b, long ldb, int k, float* c, int ldc, float scale, float* rowTerm)
        where TR : struct, IRows
        where TB : struct, IPanel
        where TP : struct, IFlag
    {
        var c00 = Vector256<float>.Zero;
        var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero;
        var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero;
        var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero;
        var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero;
        var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero;
        var c51 = Vector256<float>.Zero;
        var a0 = a;
        var a1 = a + lda;
        var a2 = a + 2 * lda;
        var a3 = a + 3 * lda;
        var a4 = a + 4 * lda;
        var a5 = a + 5 * lda;

        var ahead = PrefetchRows * ldb;
        for (var i = 0; i < k; i++)
        {
            if (TP.On)
            {
                Sse.Prefetch0(b + ahead);
            }

            var b0 = TB.Lo(b);
            var b1 = TB.Hi(b);
            b += ldb;
            var x = Vector256.Create(a0[i]);
            c00 = Fma.MultiplyAdd(x, b0, c00);
            c01 = Fma.MultiplyAdd(x, b1, c01);
            if (TR.N > 1)
            {
                x = Vector256.Create(a1[i]);
                c10 = Fma.MultiplyAdd(x, b0, c10);
                c11 = Fma.MultiplyAdd(x, b1, c11);
            }
            if (TR.N > 2)
            {
                x = Vector256.Create(a2[i]);
                c20 = Fma.MultiplyAdd(x, b0, c20);
                c21 = Fma.MultiplyAdd(x, b1, c21);
            }
            if (TR.N > 3)
            {
                x = Vector256.Create(a3[i]);
                c30 = Fma.MultiplyAdd(x, b0, c30);
                c31 = Fma.MultiplyAdd(x, b1, c31);
            }
            if (TR.N > 4)
            {
                x = Vector256.Create(a4[i]);
                c40 = Fma.MultiplyAdd(x, b0, c40);
                c41 = Fma.MultiplyAdd(x, b1, c41);
            }
            if (TR.N > 5)
            {
                x = Vector256.Create(a5[i]);
                c50 = Fma.MultiplyAdd(x, b0, c50);
                c51 = Fma.MultiplyAdd(x, b1, c51);
            }
        }

        var s = Vector256.Create(scale);
        Store(c, rowTerm, 0, s, c00, c01);
        if (TR.N > 1)
        {
            Store(c + ldc, rowTerm, 1, s, c10, c11);
        }
        if (TR.N > 2)
        {
            Store(c + 2 * ldc, rowTerm, 2, s, c20, c21);
        }
        if (TR.N > 3)
        {
            Store(c + 3 * ldc, rowTerm, 3, s, c30, c31);
        }
        if (TR.N > 4)
        {
            Store(c + 4 * ldc, rowTerm, 4, s, c40, c41);
        }
        if (TR.N > 5)
        {
            Store(c + 5 * ldc, rowTerm, 5, s, c50, c51);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* c, float* rowTerm, int r, Vector256<float> s, Vector256<float> lo, Vector256<float> hi)
    {
        if (rowTerm != null)
        {
            var t = Vector256.Create(rowTerm[r]);
            Avx.Store(c, lo * s - t);
            Avx.Store(c + 8, hi * s - t);
        }
        else
        {
            Avx.Store(c, lo * s);
            Avx.Store(c + 8, hi * s);
        }
    }

    /// <summary>Rows [m0, m0 + rows) times one 16-column block, dispatched to the kernel for that row count.</summary>
    public static void Block<TB, TP>(float* a, int lda, byte* b, long ldb, int k, float* c, int ldc, float scale, float* rowTerm, int rows)
        where TB : struct, IPanel
        where TP : struct, IFlag
    {
        switch (rows)
        {
            case 6:
                Tile<R6, TB, TP>(a, lda, b, ldb, k, c, ldc, scale, rowTerm);
                break;
            case 5:
                Tile<R5, TB, TP>(a, lda, b, ldb, k, c, ldc, scale, rowTerm);
                break;
            case 4:
                Tile<R4, TB, TP>(a, lda, b, ldb, k, c, ldc, scale, rowTerm);
                break;
            case 3:
                Tile<R3, TB, TP>(a, lda, b, ldb, k, c, ldc, scale, rowTerm);
                break;
            case 2:
                Tile<R2, TB, TP>(a, lda, b, ldb, k, c, ldc, scale, rowTerm);
                break;
            default:
                Tile<R1, TB, TP>(a, lda, b, ldb, k, c, ldc, scale, rowTerm);
                break;
        }
    }

    /// <summary>
    ///     How many B rows ahead the first pass over a weight block prefetches. A const, not a static readonly
    ///     read from the environment: under NativeAOT a static field read in the kernel is a class-initialisation
    ///     check with a helper call, and that call made RyuJIT keep two accumulators on the stack in the hot loop
    ///     (the float path ran at half speed). Under the JIT, tier 1 had already folded the field to a constant.
    /// </summary>
    public const int PrefetchRows = 32;

    /// <summary>The row tiles of m rows: as even as possible, 6 rows at most.</summary>
    public static int Tiles(int m) => (m + 5) / 6;

    public static (int Start, int Rows) TileAt(int m, int tile)
    {
        var tiles = Tiles(m);
        var size = m / tiles;
        var extra = m % tiles;
        return (tile * size + Math.Min(tile, extra), size + (tile < extra ? 1 : 0));
    }

    public static float Sum(float* x, int n)
    {
        var acc = Vector256<float>.Zero;
        var i = 0;
        for (; i + 8 <= n; i += 8)
        {
            acc += Avx.LoadVector256(x + i);
        }

        var s = Vector256.Sum(acc);
        for (; i < n; i++)
        {
            s += x[i];
        }

        return s;
    }
}
