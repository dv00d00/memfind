using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace GemmaCpu;

/// <summary>
///     Milestone 4, second variant: int16 activations (one scale per row, |q| at most 4095) times int8 weights
///     widened to int16 when a block is packed, multiplied with vpmaddwd. Per row and per pair of k it costs a
///     broadcast, two vpmaddwd and two vpaddd for 32 multiply-adds: no vpsignb/vpabsb, and -128 needs no clamp.
///     The int32 sums cannot overflow: 1152 * 4095 * 128 = 6.0e8 is below 2^31.
/// </summary>
internal static unsafe class Int16Kernels
{
    public const float Levels = 4095f;

    /// <summary>
    ///     One 16-column block of an int8 matrix [K, N] as int16 k-pairs: for rows k, k+1 each 32-byte vector holds
    ///     (w[k, c], w[k+1, c]) for columns 0-3 and 8-11, the next one for 4-7 and 12-15 (vpunpck works within
    ///     128-bit lanes; the epilogue puts the columns back in order). 64 bytes per pair of rows.
    /// </summary>
    public static void Pack(sbyte* w, long ldb, int k, short* dst)
    {
        for (var i = 0; i < k; i += 2, w += 2 * ldb, dst += 32)
        {
            var r0 = Avx2.ConvertToVector256Int16(w);
            var r1 = Avx2.ConvertToVector256Int16(w + ldb);
            Avx.Store(dst, Avx2.UnpackLow(r0, r1));
            Avx.Store(dst + 16, Avx2.UnpackHigh(r0, r1));
        }
    }

    /// <summary>
    ///     c[r, 0..16) = scale * rowScale[r] * sum_k a[r, k] * w[k, 0..16) - zpScale * rowSum[r], for TR rows.
    ///     a holds int16 rows with stride lda; b is a packed block.
    /// </summary>
    [MethodImpl(Hot.Options)]
    public static void Tile<TR>(short* a, int lda, short* b, int k, float* c, int ldc, Epilogue* e, float* rowScale)
        where TR : struct, IRows
    {
        var c00 = Vector256<int>.Zero;
        var c01 = Vector256<int>.Zero;
        var c10 = Vector256<int>.Zero;
        var c11 = Vector256<int>.Zero;
        var c20 = Vector256<int>.Zero;
        var c21 = Vector256<int>.Zero;
        var c30 = Vector256<int>.Zero;
        var c31 = Vector256<int>.Zero;
        var c40 = Vector256<int>.Zero;
        var c41 = Vector256<int>.Zero;
        var c50 = Vector256<int>.Zero;
        var c51 = Vector256<int>.Zero;
        var a0 = (int*)a;
        var a1 = (int*)(a + lda);
        var a2 = (int*)(a + 2 * lda);
        var a3 = (int*)(a + 3 * lda);
        var a4 = (int*)(a + 4 * lda);
        var a5 = (int*)(a + 5 * lda);
        var pairs = k / 2;
        for (var i = 0; i < pairs; i++, b += 32)
        {
            var b0 = Avx.LoadVector256(b);
            var b1 = Avx.LoadVector256(b + 16);
            var x = Vector256.Create(a0[i]).AsInt16();
            c00 = Avx2.Add(c00, Avx2.MultiplyAddAdjacent(x, b0));
            c01 = Avx2.Add(c01, Avx2.MultiplyAddAdjacent(x, b1));
            if (TR.N > 1)
            {
                x = Vector256.Create(a1[i]).AsInt16();
                c10 = Avx2.Add(c10, Avx2.MultiplyAddAdjacent(x, b0));
                c11 = Avx2.Add(c11, Avx2.MultiplyAddAdjacent(x, b1));
            }
            if (TR.N > 2)
            {
                x = Vector256.Create(a2[i]).AsInt16();
                c20 = Avx2.Add(c20, Avx2.MultiplyAddAdjacent(x, b0));
                c21 = Avx2.Add(c21, Avx2.MultiplyAddAdjacent(x, b1));
            }
            if (TR.N > 3)
            {
                x = Vector256.Create(a3[i]).AsInt16();
                c30 = Avx2.Add(c30, Avx2.MultiplyAddAdjacent(x, b0));
                c31 = Avx2.Add(c31, Avx2.MultiplyAddAdjacent(x, b1));
            }
            if (TR.N > 4)
            {
                x = Vector256.Create(a4[i]).AsInt16();
                c40 = Avx2.Add(c40, Avx2.MultiplyAddAdjacent(x, b0));
                c41 = Avx2.Add(c41, Avx2.MultiplyAddAdjacent(x, b1));
            }
            if (TR.N > 5)
            {
                x = Vector256.Create(a5[i]).AsInt16();
                c50 = Avx2.Add(c50, Avx2.MultiplyAddAdjacent(x, b0));
                c51 = Avx2.Add(c51, Avx2.MultiplyAddAdjacent(x, b1));
            }
        }

        Store(c, e, rowScale, 0, c00, c01);
        if (TR.N > 1)
        {
            Store(c + ldc, e, rowScale, 1, c10, c11);
        }
        if (TR.N > 2)
        {
            Store(c + 2 * ldc, e, rowScale, 2, c20, c21);
        }
        if (TR.N > 3)
        {
            Store(c + 3 * ldc, e, rowScale, 3, c30, c31);
        }
        if (TR.N > 4)
        {
            Store(c + 4 * ldc, e, rowScale, 4, c40, c41);
        }
        if (TR.N > 5)
        {
            Store(c + 5 * ldc, e, rowScale, 5, c50, c51);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(float* c, Epilogue* e, float* rowScale, int r, Vector256<int> x0, Vector256<int> x1)
    {
        // x0 holds columns 0-3 | 8-11, x1 holds 4-7 | 12-15.
        var f0 = Avx.ConvertToVector256Single(x0);
        var f1 = Avx.ConvertToVector256Single(x1);
        var s = Vector256.Create(e->Scale * rowScale[r]);
        var t = Vector256.Create(e->ZpScale * e->RowSum[r]);
        Avx.Store(c, Fma.MultiplySubtract(Avx.Permute2x128(f0, f1, 0x20), s, t));
        Avx.Store(c + 8, Fma.MultiplySubtract(Avx.Permute2x128(f0, f1, 0x31), s, t));
    }

    public static void Block(short* a, int lda, short* b, int k, float* c, int ldc, Epilogue* e, float* rowScale, int rows)
    {
        switch (rows)
        {
            case 6:
                Tile<R6>(a, lda, b, k, c, ldc, e, rowScale);
                break;
            case 5:
                Tile<R5>(a, lda, b, k, c, ldc, e, rowScale);
                break;
            case 4:
                Tile<R4>(a, lda, b, k, c, ldc, e, rowScale);
                break;
            case 3:
                Tile<R3>(a, lda, b, k, c, ldc, e, rowScale);
                break;
            case 2:
                Tile<R2>(a, lda, b, k, c, ldc, e, rowScale);
                break;
            default:
                Tile<R1>(a, lda, b, k, c, ldc, e, rowScale);
                break;
        }
    }

    /// <summary>
    ///     Quantises one row of k floats (a multiple of 16) to int16 with one scale: q = round(x / d),
    ///     d = max|x| / 4095. Writes d, returns the row sum of the dequantised values.
    /// </summary>
    public static float QuantizeRow(float* x, int k, short* q, float* d)
    {
        var absMask = Vector256.Create(0x7fffffff).AsSingle();
        var max = Vector256<float>.Zero;
        for (var i = 0; i < k; i += 8)
        {
            max = Avx.Max(max, Avx.And(Avx.LoadVector256(x + i), absMask));
        }

        var m = Vector256.Max(max, Avx.Permute2x128(max, max, 1));
        m = Vector256.Max(m, Avx.Permute(m, 0b01001110));
        m = Vector256.Max(m, Avx.Permute(m, 0b10110001));
        var amax = m.ToScalar();
        var scale = amax / Levels;
        var inv = Vector256.Create(amax > 0 ? Levels / amax : 0f);
        *d = scale;
        var sum = Vector256<int>.Zero;
        for (var i = 0; i < k; i += 16)
        {
            var v0 = Avx.ConvertToVector256Int32(Avx.LoadVector256(x + i) * inv);
            var v1 = Avx.ConvertToVector256Int32(Avx.LoadVector256(x + i + 8) * inv);
            sum = Avx2.Add(sum, Avx2.Add(v0, v1));
            // packs works within lanes: [v0 lo, v1 lo | v0 hi, v1 hi]; permute the 64-bit quarters back to order.
            var p = Avx2.PackSignedSaturate(v0, v1);
            Avx.Store(q + i, Avx2.Permute4x64(p.AsInt64(), 0b11011000).AsInt16());
        }

        return scale * Vector256.Sum(sum);
    }
}
