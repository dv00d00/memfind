using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace GemmaCpu;

/// <summary>
///     Milestone 4: int8 activations times int8 weights on AVX2 without VNNI. Activations are quantised per
///     block of BlockSize values of a row (symmetric, scale = max|x| / 127). vpmaddubsw multiplies unsigned by
///     signed bytes, so the kernel feeds |a| and the weight with a's sign (vpsignb); vpmaddwd then sums the
///     16-bit pairs into int32. vpsignb cannot negate -128, so packing clamps weights to -127: the asymmetric
///     export maps each matrix's minimum to -128, which puts one or two such weights in almost every matrix
///     (184 of 106 million). Unclamped, each one flipped sign for negative activations, and the 168 products
///     together drove the cosine to ORT down to 0.83; clamped, each is off by one step.
/// </summary>
internal static unsafe class Int8Kernels
{
    public static readonly int BlockSize = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_QBLOCK"), out var b) ? b : 64;

    /// <summary>
    ///     One 16-column block of an int8 matrix [K, N] reordered into k-quads: per 4 rows, the 4 bytes of each
    ///     column sit together, columns 0-7 then 8-15, 64 bytes per quad. It is a 12-18 KB staging copy in L1,
    ///     rebuilt for every block; no reordered matrix is kept.
    /// </summary>
    public static void PackQuads(sbyte* w, long ldb, int k, sbyte* dst)
    {
        var floor = Vector128.Create((sbyte)-127);
        for (var i = 0; i < k; i += 4, w += 4 * ldb, dst += 64)
        {
            var r0 = Sse41.Max(Sse2.LoadVector128(w), floor);
            var r1 = Sse41.Max(Sse2.LoadVector128(w + ldb), floor);
            var r2 = Sse41.Max(Sse2.LoadVector128(w + 2 * ldb), floor);
            var r3 = Sse41.Max(Sse2.LoadVector128(w + 3 * ldb), floor);
            var t0 = Sse2.UnpackLow(r0, r1).AsInt16();
            var t1 = Sse2.UnpackHigh(r0, r1).AsInt16();
            var t2 = Sse2.UnpackLow(r2, r3).AsInt16();
            var t3 = Sse2.UnpackHigh(r2, r3).AsInt16();
            Sse2.Store(dst, Sse2.UnpackLow(t0, t2).AsSByte());
            Sse2.Store(dst + 16, Sse2.UnpackHigh(t0, t2).AsSByte());
            Sse2.Store(dst + 32, Sse2.UnpackLow(t1, t3).AsSByte());
            Sse2.Store(dst + 48, Sse2.UnpackHigh(t1, t3).AsSByte());
        }
    }

    /// <summary>
    ///     acc[r, 0..16) += sum over blocks of d[r, blk] * (sum over the block of aq[r, k] * w[k, 0..16)), TR rows
    ///     of at most 4. aq has row stride lda bytes, d row stride ldd floats; b is a packed block.
    /// </summary>
    [MethodImpl(Hot.Options)]
    public static void Tile<TR>(sbyte* a, int lda, float* d, int ldd, sbyte* b, int k, int bs, float* acc)
        where TR : struct, IRows
    {
        var ones = Vector256.Create((short)1);
        var a1 = a + lda;
        var a2 = a + 2 * lda;
        var a3 = a + 3 * lda;
        for (var k0 = 0; k0 < k; k0 += bs)
        {
            var i00 = Vector256<int>.Zero;
            var i01 = Vector256<int>.Zero;
            var i10 = Vector256<int>.Zero;
            var i11 = Vector256<int>.Zero;
            var i20 = Vector256<int>.Zero;
            var i21 = Vector256<int>.Zero;
            var i30 = Vector256<int>.Zero;
            var i31 = Vector256<int>.Zero;
            var bp = b + k0 * 16;
            for (var kk = k0; kk < k0 + bs; kk += 4, bp += 64)
            {
                var b0 = Avx.LoadVector256(bp);
                var b1 = Avx.LoadVector256(bp + 32);
                var av = Vector256.Create(*(int*)(a + kk)).AsSByte();
                var ab = Avx2.Abs(av);
                i00 = Avx2.Add(i00, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b0, av)), ones));
                i01 = Avx2.Add(i01, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b1, av)), ones));
                if (TR.N > 1)
                {
                    av = Vector256.Create(*(int*)(a1 + kk)).AsSByte();
                    ab = Avx2.Abs(av);
                    i10 = Avx2.Add(i10, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b0, av)), ones));
                    i11 = Avx2.Add(i11, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b1, av)), ones));
                }

                if (TR.N > 2)
                {
                    av = Vector256.Create(*(int*)(a2 + kk)).AsSByte();
                    ab = Avx2.Abs(av);
                    i20 = Avx2.Add(i20, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b0, av)), ones));
                    i21 = Avx2.Add(i21, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b1, av)), ones));
                }

                if (TR.N > 3)
                {
                    av = Vector256.Create(*(int*)(a3 + kk)).AsSByte();
                    ab = Avx2.Abs(av);
                    i30 = Avx2.Add(i30, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b0, av)), ones));
                    i31 = Avx2.Add(i31, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(ab, Avx2.Sign(b1, av)), ones));
                }
            }

            var blk = k0 / bs;
            Flush(acc, i00, i01, d[blk]);
            if (TR.N > 1)
            {
                Flush(acc + 16, i10, i11, d[ldd + blk]);
            }
            if (TR.N > 2)
            {
                Flush(acc + 32, i20, i21, d[2 * ldd + blk]);
            }
            if (TR.N > 3)
            {
                Flush(acc + 48, i30, i31, d[3 * ldd + blk]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Flush(float* acc, Vector256<int> lo, Vector256<int> hi, float scale)
    {
        var s = Vector256.Create(scale);
        Avx.Store(acc, Fma.MultiplyAdd(Avx.ConvertToVector256Single(lo), s, Avx.LoadVector256(acc)));
        Avx.Store(acc + 8, Fma.MultiplyAdd(Avx.ConvertToVector256Single(hi), s, Avx.LoadVector256(acc + 8)));
    }

    public static void Block(sbyte* a, int lda, float* d, int ldd, sbyte* b, int k, int bs, float* acc, int rows)
    {
        switch (rows)
        {
            case 4:
                Tile<R4>(a, lda, d, ldd, b, k, bs, acc);
                break;
            case 3:
                Tile<R3>(a, lda, d, ldd, b, k, bs, acc);
                break;
            case 2:
                Tile<R2>(a, lda, d, ldd, b, k, bs, acc);
                break;
            default:
                Tile<R1>(a, lda, d, ldd, b, k, bs, acc);
                break;
        }
    }

    public static int Tiles(int m) => (m + 3) / 4;

    public static (int Start, int Rows) TileAt(int m, int tile)
    {
        var tiles = Tiles(m);
        var size = m / tiles;
        var extra = m % tiles;
        return (tile * size + Math.Min(tile, extra), size + (tile < extra ? 1 : 0));
    }

    /// <summary>
    ///     Quantises one row of k floats in blocks of bs (a multiple of 32): q = round(x / d), d = max|x| / 127.
    ///     Returns the row sum of the dequantised values, sum of d * q, for the zero-point term.
    /// </summary>
    public static float QuantizeRow(float* x, int k, int bs, sbyte* q, float* d)
    {
        var absMask = Vector256.Create(0x7fffffff).AsSingle();
        var order = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);
        var total = 0f;
        for (var k0 = 0; k0 < k; k0 += bs)
        {
            var max = Vector256<float>.Zero;
            for (var i = k0; i < k0 + bs; i += 8)
            {
                max = Avx.Max(max, Avx.And(Avx.LoadVector256(x + i), absMask));
            }

            var m = Vector256.Max(max, Avx.Permute2x128(max, max, 1));
            m = Vector256.Max(m, Avx.Permute(m, 0b01001110));
            m = Vector256.Max(m, Avx.Permute(m, 0b10110001));
            var amax = m.ToScalar();
            var scale = amax / 127f;
            var inv = Vector256.Create(amax > 0 ? 127f / amax : 0f);
            d[k0 / bs] = scale;
            var sum = Vector256<int>.Zero;
            for (var i = k0; i < k0 + bs; i += 32)
            {
                var v0 = Avx.ConvertToVector256Int32(Avx.LoadVector256(x + i) * inv);
                var v1 = Avx.ConvertToVector256Int32(Avx.LoadVector256(x + i + 8) * inv);
                var v2 = Avx.ConvertToVector256Int32(Avx.LoadVector256(x + i + 16) * inv);
                var v3 = Avx.ConvertToVector256Int32(Avx.LoadVector256(x + i + 24) * inv);
                sum = Avx2.Add(Avx2.Add(sum, Avx2.Add(v0, v1)), Avx2.Add(v2, v3));
                var p = Avx2.PackSignedSaturate(Avx2.PackSignedSaturate(v0, v1), Avx2.PackSignedSaturate(v2, v3));
                Avx.Store(q + i, Avx2.PermuteVar8x32(p.AsInt32(), order).AsSByte());
            }

            total += scale * Vector256.Sum(sum);
        }

        return total;
    }

    /// <summary>c[r, 0..16) = scale * acc[r] - zpScale * rowSum[r]: the int8 tile's affine epilogue.</summary>
    public static void AffineTile(float* acc, float* c, int ldc, int rows, Epilogue* e)
    {
        var s = Vector256.Create(e->Scale);
        for (var r = 0; r < rows; r++)
        {
            var t = Vector256.Create(e->ZpScale * e->RowSum[r]);
            Avx.Store(c + r * ldc, Fma.MultiplySubtract(Avx.LoadVector256(acc + r * 16), s, t));
            Avx.Store(c + r * ldc + 8, Fma.MultiplySubtract(Avx.LoadVector256(acc + r * 16 + 8), s, t));
        }
    }
}
