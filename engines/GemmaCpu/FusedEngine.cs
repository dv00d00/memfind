using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static GemmaCpu.GemmaModel;

namespace GemmaCpu;

/// <summary>A spin barrier for the workers of one region; the three fields sit on separate cache lines.</summary>
[StructLayout(LayoutKind.Explicit, Size = 192)]
internal struct SpinBarrier
{
    [FieldOffset(0)] public int Arrived;
    [FieldOffset(64)] public int Generation;
    [FieldOffset(128)] public int Count;

    public static unsafe void Wait(SpinBarrier* b)
    {
        var generation = Volatile.Read(ref b->Generation);
        if (Interlocked.Increment(ref b->Arrived) == b->Count)
        {
            b->Arrived = 0;
            Volatile.Write(ref b->Generation, generation + 1);
            return;
        }

        while (Volatile.Read(ref b->Generation) == generation)
        {
            Thread.SpinWait(1);
        }
    }
}

/// <summary>One int8 matrix as the kernels see it, and where its product goes.</summary>
internal unsafe struct Seg
{
    public sbyte* W;
    public int K;
    public int N;
    public float Scale;
    public float ZpScale;
    public float* C;
    public int Ldc;

    public static Seg Of(in QMatrix m, float* c, int ldc) => new()
    {
        W = m.Data, K = m.K, N = m.N, Scale = m.Scale, ZpScale = m.Scale * m.ZeroPoint, C = c, Ldc = ldc,
    };
}

/// <summary>
///     Pulls this worker's share of the next region's weights into L2 a few rows at a time, spread over the
///     current region's kernel calls, so the DRAM stream overlaps compute instead of stalling the first tile.
/// </summary>
internal unsafe struct Lookahead
{
    private Seg* _segs;
    private int _count, _i, _k, _t, _threads;
    private long _lo, _hi;
    public int Rows;

    public static readonly bool On = Environment.GetEnvironmentVariable("GEMMA_LOOKAHEAD") != "0";

    public void Init(Seg* segs, int count, int t, int threads)
    {
        _segs = segs;
        _count = On ? count : 0;
        _t = t;
        _threads = threads;
        Rows = 0;
        for (var i = 0; i < _count; i++)
        {
            var (from, to) = Share(segs, count, i, t, threads);
            Rows += from < to ? segs[i].K : 0;
        }

        _i = -1;
        NextSeg();
    }

    private void NextSeg()
    {
        while (++_i < _count)
        {
            var (from, to) = Share(_segs, _count, _i, _t, _threads);
            if (from < to)
            {
                _lo = from * 16L;
                _hi = to * 16L;
                _k = 0;
                return;
            }
        }
    }

    /// <summary>Prefetch the next n rows of the share.</summary>
    public void Step(int n)
    {
        for (; n > 0 && _i < _count; n--)
        {
            var row = (byte*)_segs[_i].W + (long)_k * _segs[_i].N;
            for (var p = (byte*)((nint)(row + _lo) & ~63); p < row + _hi; p += 64)
            {
                System.Runtime.Intrinsics.X86.Sse.Prefetch1(p);
            }

            if (++_k == _segs[_i].K)
            {
                NextSeg();
            }
        }
    }

    /// <summary>The column blocks of segs[i] that worker t computes, when the blocks of all segments are split as one list.</summary>
    public static (int From, int To) Share(Seg* segs, int count, int i, int t, int threads)
    {
        int total = 0, first = 0;
        for (var s = 0; s < count; s++)
        {
            total += segs[s].N / 16;
            first += s < i ? segs[s].N / 16 : 0;
        }

        var (b0, b1) = Workers.Split(total, t, threads);
        return (Math.Max(b0, first) - first, Math.Min(b1, first + segs[i].N / 16) - first);
    }
}

/// <summary>
///     Hands a worker the column blocks it computes: its fixed share, or (GEMMA_DYNAMIC=1) chunks of two blocks
///     claimed from a shared counter, so a worker slowed by another process takes fewer blocks instead of
///     holding the others at the barrier. On this machine the two were within run-to-run noise.
/// </summary>
internal unsafe struct Claimer
{
    public const int Chunk = 2;
    public static readonly bool Dynamic = Environment.GetEnvironmentVariable("GEMMA_DYNAMIC") == "1";
    private int* _counter;
    private int _total, _next, _end;

    public void Init(Job* j, int t, int total)
    {
        _counter = j->Counter;
        _total = total;
        (_next, _end) = Dynamic ? (0, 0) : Workers.Split(total, t, j->T);
    }

    public bool Next(out int from, out int to)
    {
        if (!Dynamic)
        {
            (from, to) = (_next, _end);
            _next = _end;
            return from < to;
        }

        from = Interlocked.Add(ref *_counter, Chunk) - Chunk;
        to = Math.Min(from + Chunk, _total);
        return from < _total;
    }

    /// <summary>The segment and its block for global block g.</summary>
    public static Seg* Locate(Seg* segs, int count, int g, out int blk)
    {
        for (var i = 0; i < count; i++)
        {
            var blocks = segs[i].N / 16;
            if (g < blocks)
            {
                blk = g;
                return segs + i;
            }

            g -= blocks;
        }

        throw new ArgumentOutOfRangeException(nameof(g));
    }
}

/// <summary>Everything a region needs, in unmanaged memory so the static work functions can read it.</summary>
internal unsafe struct Job
{
    public int S, Pad, Ld, T; // Pad: keys rounded up to 16; Ld = Pad + 16, the row stride of K^T and scores
    public SpinBarrier* Bar;
    public float* H, X, RowSum, Q, K, Kt, V, Attn, D, Act, Scores, GateTiles;
    public Seg Sq, Sk, Sv, So, Sg, Su, Sd, D1, D2;
    public Seg Next0, Next1, Next2; // the next region's matrices, for Lookahead; consecutive, read as Seg*
    public int NextCount;
    public float* InNorm, QNorm, KNorm, PostAttn, PreFf, PostFf, NextNorm;
    public sbyte* Cos, Sin;
    public float CosScale, SinScale, CosZp, SinZp;
    public float Eps, AttnScale;
    public int* Ids;
    public sbyte* Embed;
    public float EmbedMul, EmbedAdd;
    public float* Pool;
    public float InvCount;
    public sbyte* XQ;   // int8 mode: the quantised A matrix of the next product, row stride Ffn bytes
    public float* XD;   // its block scales, row stride Ffn / 32
    public sbyte* Pack; // per worker: one packed 16-column weight block
    public float* Acc;  // per worker: one 4 x 16 float accumulator tile
    public int Region;  // bit of the running region: 1 qkv, 2 o, 4 gate/up, 8 down
    public short* XS;   // int16 mode: the quantised A matrix, row stride Ffn
    public float* XScale; // its scale per row
    public short* Pack16; // per worker: one block packed as int16 pairs
    public int* Counter;  // the next unclaimed block of the running region, for Claimer
    public float* Tmp;    // per worker: Ffn floats of scratch for the TensorPrimitives path
}

/// <summary>
///     Milestone 3: every step runs on the pool, five regions per layer. Norms, residual adds and Gelu * up are
///     fused into the products they feed or follow; the embedding gather dequantises and scales in one FMA.
/// </summary>
internal sealed unsafe class FusedEngine : IDisposable
{
    private readonly GemmaModel _m;
    private readonly Workers _w;
    private readonly Job* _j;
    private int _capacity;
    private bool _disposed;

    public FusedEngine(GemmaModel m, int threads)
    {
        if (AttnGroup < 1)
        {
            throw new ArgumentException($"GEMMA_ATTN_GROUP is {AttnGroup}; it must be at least 1");
        }

        var bs = Int8Kernels.BlockSize;
        if (bs < 32 || bs % 32 != 0 || Hidden % bs != 0 || Ffn % bs != 0)
        {
            throw new ArgumentException($"GEMMA_QBLOCK is {bs}; it must be a multiple of 32 that divides {Hidden} and {Ffn}");
        }

        _m = m;
        _w = new Workers(threads);
        _j = (Job*)NativeMemory.AlignedAlloc((nuint)sizeof(Job), 64);
        NativeMemory.Clear(_j, (nuint)sizeof(Job));
        _j->T = threads;
        _j->Counter = (int*)NativeMemory.AlignedAlloc(64, 64);
        _j->Bar = (SpinBarrier*)NativeMemory.AlignedAlloc((nuint)sizeof(SpinBarrier), 64);
        *_j->Bar = new SpinBarrier { Count = threads };
        _j->Pool = Alloc(Hidden);
        _j->D1 = Seg.Of(m.Dense1, Alloc(DenseDim), DenseDim);
        _j->D2 = Seg.Of(m.Dense2, Alloc(Hidden), Hidden);
        _j->Embed = m.Embed.Data;
        _j->EmbedMul = m.Embed.Scale * m.EmbedScale;
        _j->EmbedAdd = -m.Embed.ZeroPoint * _j->EmbedMul;
        _j->Eps = m.Epsilon;
        _j->AttnScale = m.AttentionScale;
    }

    public Workers Pool => _w;

    /// <summary>GEMMA_INT8=1: products use int8 activations (milestone 4); otherwise float activations.</summary>
    public static readonly bool Int8 = Environment.GetEnvironmentVariable("GEMMA_INT8") == "1";

    /// <summary>GEMMA_INT16=1: products use int16 activations times int8 weights through vpmaddwd.</summary>
    public static readonly bool Int16 = Environment.GetEnvironmentVariable("GEMMA_INT16") == "1";

    /// <summary>Debugging: which regions use int8 products (GEMMA_INT8_MASK, bits as Job.Region).</summary>
    private static readonly int Int8Mask = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_INT8_MASK"), out var mask) ? mask : 15;

    /// <summary>Debugging: when set, receives layer 0's q product.</summary>
    public static float[]? Capture;

    private const int QLd = Ffn;
    private const int DLd = Ffn / 32;
    private const int PackBytes = Ffn * 16;

    /// <summary>Row stride of V: 256 + 16 floats, so its rows do not all fall into the same few cache sets.</summary>
    private const int VLd = KvDim + 16;

    /// <summary>Query tiles that share one pass over K and V (GEMMA_ATTN_GROUP).</summary>
    private static readonly int AttnGroup = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_ATTN_GROUP"), out var g) ? g : 4;


    /// <summary>GEMMA_HOT=1: every layer reuses layer 0's weights, so they stay in cache. Timing experiments only.</summary>
    private static readonly bool Hot = Environment.GetEnvironmentVariable("GEMMA_HOT") == "1";

    private static float* Alloc(long floats)
    {
        var p = (float*)NativeMemory.AlignedAlloc((nuint)(floats * 4), 64);
        NativeMemory.Clear(p, (nuint)(floats * 4));
        return p;
    }

    private void Ensure(int s)
    {
        if (s <= _capacity)
        {
            return;
        }

        var pad = (s + 15) & ~15;
        var fresh = default(Job);
        fresh.T = _j->T;
        var j = &fresh;
        try
        {
            j->H = Alloc(s * Hidden);
            j->X = Alloc(s * Ffn);
            j->RowSum = Alloc(s);
            j->Q = Alloc(s * QDim);
            j->K = Alloc(s * KvDim);
            j->Kt = Alloc(KvDim * (pad + 16));
            j->V = Alloc(s * VLd);
            j->Attn = Alloc(s * QDim);
            j->D = Alloc(s * Hidden);
            j->Act = Alloc(s * Ffn);
            j->Scores = Alloc(j->T * AttnGroup * 6 * (pad + 16));
            j->GateTiles = Alloc(j->T * s * 16);
            j->Ids = (int*)NativeMemory.AlignedAlloc((nuint)(s * 4), 64);
            j->XQ = (sbyte*)NativeMemory.AlignedAlloc((nuint)(s * QLd), 64);
            j->XD = Alloc(s * DLd);
            j->Pack = (sbyte*)NativeMemory.AlignedAlloc((nuint)(j->T * PackBytes), 64);
            j->Acc = Alloc(j->T * 64);
            j->Tmp = Alloc(j->T * Ffn);
            j->XS = (short*)NativeMemory.AlignedAlloc((nuint)(s * QLd * 2), 64);
            j->XScale = Alloc(s);
            j->Pack16 = (short*)NativeMemory.AlignedAlloc((nuint)(j->T * Ffn * 32), 64);
        }
        catch
        {
            Free(j);
            throw;
        }

        Free(_j);
        var job = _j;
        job->H = j->H;
        job->X = j->X;
        job->RowSum = j->RowSum;
        job->Q = j->Q;
        job->K = j->K;
        job->Kt = j->Kt;
        job->V = j->V;
        job->Attn = j->Attn;
        job->D = j->D;
        job->Act = j->Act;
        job->Scores = j->Scores;
        job->GateTiles = j->GateTiles;
        job->Ids = j->Ids;
        job->XQ = j->XQ;
        job->XD = j->XD;
        job->Pack = j->Pack;
        job->Acc = j->Acc;
        job->Tmp = j->Tmp;
        job->XS = j->XS;
        job->XScale = j->XScale;
        job->Pack16 = j->Pack16;
        _capacity = s;
    }

    /// <summary>Frees the scratch buffers of job; the ones never allocated are null.</summary>
    private static void Free(Job* job)
    {
        NativeMemory.AlignedFree(job->H);
        NativeMemory.AlignedFree(job->X);
        NativeMemory.AlignedFree(job->RowSum);
        NativeMemory.AlignedFree(job->Q);
        NativeMemory.AlignedFree(job->K);
        NativeMemory.AlignedFree(job->Kt);
        NativeMemory.AlignedFree(job->V);
        NativeMemory.AlignedFree(job->Attn);
        NativeMemory.AlignedFree(job->D);
        NativeMemory.AlignedFree(job->Act);
        NativeMemory.AlignedFree(job->Scores);
        NativeMemory.AlignedFree(job->GateTiles);
        NativeMemory.AlignedFree(job->Ids);
        NativeMemory.AlignedFree(job->XQ);
        NativeMemory.AlignedFree(job->XD);
        NativeMemory.AlignedFree(job->Pack);
        NativeMemory.AlignedFree(job->Acc);
        NativeMemory.AlignedFree(job->XS);
        NativeMemory.AlignedFree(job->XScale);
        NativeMemory.AlignedFree(job->Pack16);
        NativeMemory.AlignedFree(job->Tmp);
    }

    public float[] Embed(int[] ids)
    {
        var s = ids.Length;
        Ensure(s);
        var j = _j;
        j->S = s;
        j->Pad = (s + 15) & ~15;
        j->Ld = j->Pad + 16;
        j->InvCount = 1f / MathF.Max(s, _m.PoolClamp);
        for (var t = 0; t < s; t++)
        {
            j->Ids[t] = ids[t];
        }

        j->InNorm = _m.Layers[0].InputNorm;
        var p = Profile.Start();
        _w.Run(&StartWork, (nint)j);
        p = Profile.Lap(p, "embed");
        for (var i = 0; i < LayerCount; i++)
        {
            var l = _m.Layers[Hot ? 0 : i];
            j->Sq = Seg.Of(l.Q, j->Q, QDim);
            j->Sk = Seg.Of(l.K, j->K, KvDim);
            j->Sv = Seg.Of(l.V, j->V, VLd);
            j->So = Seg.Of(l.O, j->D, Hidden);
            j->Sg = Seg.Of(l.Gate, null, 16);
            j->Su = Seg.Of(l.Up, j->Act, Ffn);
            j->Sd = Seg.Of(l.Down, j->D, Hidden);
            j->QNorm = l.QNorm;
            j->KNorm = l.KNorm;
            j->PostAttn = l.PostAttentionNorm;
            j->PreFf = l.PreFeedForwardNorm;
            j->PostFf = l.PostFeedForwardNorm;
            j->NextNorm = i + 1 < LayerCount ? _m.Layers[i + 1].InputNorm : _m.FinalNorm;
            j->Cos = l.Cos.Data;
            j->Sin = l.Sin.Data;
            j->CosScale = l.Cos.Scale;
            j->SinScale = l.Sin.Scale;
            j->CosZp = l.Cos.ZeroPoint;
            j->SinZp = l.Sin.ZeroPoint;

            var next = i + 1 < LayerCount ? _m.Layers[Hot ? 0 : i + 1] : null;
            Next(j->So);
            j->Region = 1;
            *j->Counter = 0;
            _w.Run(&QkvWork, (nint)j);
            if (i == 0 && Capture != null)
            {
                for (var c = 0; c < s * QDim; c++)
                {
                    Capture[c] = j->Q[c];
                }
            }

            p = Profile.Lap(p, "qkv");
            Next(j->Sg, j->Su);
            _w.Run(&AttnWork, (nint)j);
            p = Profile.Lap(p, "attention");
            Next(j->Sd);
            j->Region = 2;
            *j->Counter = 0;
            _w.Run(&OWork, (nint)j);
            p = Profile.Lap(p, "o+norms");
            if (next != null)
            {
                Next(Seg.Of(next.Q, null, 0), Seg.Of(next.K, null, 0), Seg.Of(next.V, null, 0));
            }
            else
            {
                Next(j->D1, j->D2);
            }

            j->Region = 4;
            *j->Counter = 0;
            _w.Run(&GateUpWork, (nint)j);
            p = Profile.Lap(p, "gate*up");
            Next();
            j->Region = 8;
            *j->Counter = 0;
            _w.Run(&DownWork, (nint)j);
            p = Profile.Lap(p, "down+norms");
        }

        _w.Run(&TailWork, (nint)j);
        var d2 = j->D2.C;
        if (Tp.Best)
        {
            Profile.Lap(p, "tail");
            return Tp.L2(d2, Hidden, _m.NormalizeEpsilon);
        }

        var sumSq = 0f;
        for (var c = 0; c < Hidden; c++)
        {
            sumSq += d2[c] * d2[c];
        }

        var norm = MathF.Sqrt(sumSq + _m.NormalizeEpsilon);
        var result = new float[Hidden];
        for (var c = 0; c < Hidden; c++)
        {
            result[c] = d2[c] / norm;
        }

        Profile.Lap(p, "tail");
        return result;
    }

    private void Next(params ReadOnlySpan<Seg> segs)
    {
        var j = _j;
        j->NextCount = segs.Length;
        var dst = &j->Next0;
        for (var i = 0; i < segs.Length; i++)
        {
            dst[i] = segs[i];
        }
    }

    // ---- regions -----------------------------------------------------------------------------------------

    /// <summary>Gather the token rows, (q - zp) * scale * 27.71 as one FMA, then the first input norm.</summary>
    private static void StartWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var (r0, r1) = Workers.Split(j->S, t, j->T);
        var mul = Vector256.Create(j->EmbedMul);
        var add = Vector256.Create(j->EmbedAdd);
        for (var r = r0; r < r1; r++)
        {
            var row = j->Embed + (long)j->Ids[r] * Hidden;
            var h = j->H + r * Hidden;
            if (Tp.On)
            {
                Tp.EmbedRow(row, h, Hidden, j->EmbedMul, j->EmbedAdd);
                j->RowSum[r] = Tp.Norm(h, j->X + r * Hidden, j->InNorm, Hidden, j->Eps);
            }
            else
            {
                for (var c = 0; c < Hidden; c += 8)
                {
                    var q = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(row + c));
                    Avx.Store(h + c, Fma.MultiplyAdd(q, mul, add));
                }

                j->RowSum[r] = Norm(h, j->X + r * Hidden, j->InNorm, Hidden, j->Eps);
            }

            Quantize(j, j->X + r * Hidden, Hidden, r);
        }
    }

    /// <summary>int8 mode: quantise row r of the next product's A matrix; its row sum becomes that of the dequantised row.</summary>
    private static void Quantize(Job* j, float* x, int k, int r)
    {
        if (Int8)
        {
            j->RowSum[r] = Int8Kernels.QuantizeRow(x, k, Int8Kernels.BlockSize, j->XQ + r * QLd, j->XD + r * DLd);
        }
        else if (Int16)
        {
            j->RowSum[r] = Int16Kernels.QuantizeRow(x, k, j->XS + r * QLd, j->XScale + r);
        }
    }

    private static void QkvWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var segs = stackalloc Seg[3];
        segs[0] = j->Sq;
        segs[1] = j->Sk;
        segs[2] = j->Sv;
        Products(j, t, j->X, segs, 3);
    }

    /// <summary>Head norms and rotation, row-parallel (k rows also transposed); then attention over query-row tiles.</summary>
    private static void AttnWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var s = j->S;
        var (u0, u1) = Workers.Split(s * (Heads + 1), t, j->T);
        for (var u = u0; u < u1; u++)
        {
            if (u < s * Heads)
            {
                NormRope(j, j->Q + u * HeadDim, j->QNorm, u / Heads);
            }
            else
            {
                var pos = u - s * Heads;
                var k = j->K + pos * KvDim;
                NormRope(j, k, j->KNorm, pos);
                for (var d = 0; d < KvDim; d++)
                {
                    j->Kt[d * j->Ld + pos] = k[d];
                }
            }
        }

        SpinBarrier.Wait(j->Bar);

        var rows = s * Heads;
        var (t0, t1) = Workers.Split(Kernels.Tiles(rows), t, j->T);
        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var step = (la.Rows + (t1 - t0) - 1) / Math.Max(1, t1 - t0);
        var scores = j->Scores + t * AttnGroup * 6 * j->Ld;
        Epilogue qk, pv;
        qk.Scale = j->AttnScale;
        pv.Scale = 1f;
        // A group of tiles shares each 16-key block of K^T and each 16-column block of V while it is in L1.
        for (var g0 = t0; g0 < t1; g0 += AttnGroup)
        {
            var g1 = Math.Min(t1, g0 + AttnGroup);
            var first = Kernels.TileAt(rows, g0).Start;
            var (lastStart, lastRows) = Kernels.TileAt(rows, g1 - 1);
            for (var blk = 0; blk < j->Pad; blk += 16)
            {
                for (var tile = g0; tile < g1; tile++)
                {
                    var (r0, n) = Kernels.TileAt(rows, tile);
                    Kernels.Block<FloatPanel, No, Plain>(j->Q + r0 * HeadDim, HeadDim, (byte*)(j->Kt + blk), j->Ld * 4L, HeadDim,
                        scores + (r0 - first) * j->Ld + blk, j->Ld, &qk, n);
                }
            }

            for (var r = first; r < lastStart + lastRows; r++)
            {
                if (Tp.Best)
                {
                    Tp.Softmax(scores + (r - first) * j->Ld, s);
                }
                else
                {
                    Softmax(scores + (r - first) * j->Ld, s);
                }
            }

            for (var blk = 0; blk < HeadDim; blk += 16)
            {
                for (var tile = g0; tile < g1; tile++)
                {
                    var (r0, n) = Kernels.TileAt(rows, tile);
                    Kernels.Block<FloatPanel, No, Plain>(scores + (r0 - first) * j->Ld, j->Ld, (byte*)(j->V + blk), VLd * 4L, s,
                        j->Attn + r0 * HeadDim + blk, HeadDim, &pv, n);
                }
            }

            la.Step(step * (g1 - g0));
        }

        la.Step(int.MaxValue);

        // Row sums of the attention output, for the zero-point term of o_proj.
        SpinBarrier.Wait(j->Bar);
        var (a0, a1) = Workers.Split(s, t, j->T);
        for (var r = a0; r < a1; r++)
        {
            j->RowSum[r] = Tp.Best ? Tp.Sum(j->Attn + r * QDim, QDim) : Kernels.Sum(j->Attn + r * QDim, QDim);
            Quantize(j, j->Attn + r * QDim, QDim, r);
        }
    }

    /// <summary>o_proj, then per row: h += norm(o) and x = norm(h) for the feed-forward.</summary>
    private static void OWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var seg = j->So;
        Products(j, t, j->Attn, &seg, 1);
        SpinBarrier.Wait(j->Bar);
        ResidualRows(j, t, j->PostAttn, j->PreFf);
    }

    /// <summary>gate and up share each column block: the gate block goes to a per-worker buffer, then each up tile is multiplied by Gelu(gate) while in L1.</summary>
    private static void GateUpWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var g = j->Sg;
        var u = j->Su;
        var gate = j->GateTiles + t * j->S * 16; // this worker's gate block for every row, then up reads it
        if (Int8 && (Int8Mask & j->Region) != 0)
        {
            GateUp8(j, t, gate);
            goto quantized;
        }

        if (Int16)
        {
            GateUp16(j, t, gate);
            goto quantized;
        }

        var tiles = Kernels.Tiles(j->S);
        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var (s0, s1) = Workers.Split(g.N / 16, t, j->T);
        var step = (la.Rows + 2 * tiles * (s1 - s0) - 1) / Math.Max(1, 2 * tiles * (s1 - s0));
        Epilogue eg, eu;
        eg.Scale = g.Scale;
        eg.ZpScale = g.ZpScale;
        eu.Scale = u.Scale;
        eu.ZpScale = u.ZpScale;
        Claimer cl = default;
        cl.Init(j, t, g.N / 16);
        while (cl.Next(out var b0, out var b1))
        {
            for (var blk = b0; blk < b1; blk++)
            {
                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Kernels.TileAt(j->S, tile);
                    eg.RowSum = j->RowSum + m0;
                    var a = j->X + m0 * g.K;
                    if (tile == 0)
                    {
                        Kernels.Block<Int8Panel, Yes, Affine>(a, g.K, (byte*)(g.W + blk * 16), g.N, g.K, gate + m0 * 16, 16, &eg, rows);
                    }
                    else
                    {
                        Kernels.Block<Int8Panel, No, Affine>(a, g.K, (byte*)(g.W + blk * 16), g.N, g.K, gate + m0 * 16, 16, &eg, rows);
                    }

                    la.Step(step);
                }

                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Kernels.TileAt(j->S, tile);
                    eu.RowSum = j->RowSum + m0;
                    var a = j->X + m0 * u.K;
                    var c = u.C + m0 * u.Ldc + blk * 16;
                    if (tile == 0)
                    {
                        Kernels.Block<Int8Panel, Yes, Affine>(a, u.K, (byte*)(u.W + blk * 16), u.N, u.K, c, u.Ldc, &eu, rows);
                    }
                    else
                    {
                        Kernels.Block<Int8Panel, No, Affine>(a, u.K, (byte*)(u.W + blk * 16), u.N, u.K, c, u.Ldc, &eu, rows);
                    }

                    GeluMul(j, t, gate + m0 * 16, c, u.Ldc, rows);
                    la.Step(step);
                }
            }
        }

        la.Step(int.MaxValue);

        quantized:
        SpinBarrier.Wait(j->Bar);
        // The product is the next A matrix; its row sums serve the zero-point term of down_proj.
        var (r0, r1) = Workers.Split(j->S, t, j->T);
        for (var r = r0; r < r1; r++)
        {
            j->RowSum[r] = Tp.Best ? Tp.Sum(j->Act + r * Ffn, Ffn) : Kernels.Sum(j->Act + r * Ffn, Ffn);
            Quantize(j, j->Act + r * Ffn, Ffn, r);
        }
    }

    /// <summary>down_proj, then per row: h += norm(down), and x = the next layer's input norm of h (or the final norm).</summary>
    private static void DownWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var seg = j->Sd;
        Products(j, t, j->Act, &seg, 1);
        SpinBarrier.Wait(j->Bar);
        ResidualRows(j, t, j->PostFf, j->NextNorm);
    }

    /// <summary>Mean over tokens, then dense_1 and dense_2 on the single pooled row.</summary>
    private static void TailWork(nint ctx, int t)
    {
        var j = (Job*)ctx;
        var (c0, c1) = Workers.Split(Hidden / 8, t, j->T);
        var inv = Vector256.Create(j->InvCount);
        for (var c = c0 * 8; c < c1 * 8; c += 8)
        {
            var acc = Vector256<float>.Zero;
            for (var r = 0; r < j->S; r++)
            {
                acc += Avx.LoadVector256(j->X + r * Hidden + c);
            }

            Avx.Store(j->Pool + c, acc * inv);
        }

        SpinBarrier.Wait(j->Bar);
        var sum = Kernels.Sum(j->Pool, Hidden);
        var d1 = j->D1;
        Single(j, t, j->Pool, sum, &d1);
        SpinBarrier.Wait(j->Bar);
        sum = Kernels.Sum(d1.C, DenseDim);
        var d2 = j->D2;
        Single(j, t, d1.C, sum, &d2);
    }

    // ---- shared pieces -------------------------------------------------------------------------------------

    /// <summary>A [S, K] times each segment's matrix, column blocks of all segments split over the workers.</summary>
    private static void Products(Job* j, int t, float* a, Seg* segs, int count)
    {
        if (Int8 && (Int8Mask & j->Region) != 0)
        {
            Products8(j, t, segs, count);
            return;
        }

        if (Int16)
        {
            Products16(j, t, segs, count);
            return;
        }

        var tiles = Kernels.Tiles(j->S);
        var total = 0;
        for (var i = 0; i < count; i++)
        {
            total += segs[i].N / 16;
        }

        var (s0, s1) = Workers.Split(total, t, j->T);
        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var step = (la.Rows + (s1 - s0) * tiles - 1) / Math.Max(1, (s1 - s0) * tiles);
        Epilogue e;
        Claimer cl = default;
        cl.Init(j, t, total);
        while (cl.Next(out var g0, out var g1))
        {
            for (var g = g0; g < g1; g++)
            {
                var seg = Claimer.Locate(segs, count, g, out var blk);
                e.Scale = seg->Scale;
                e.ZpScale = seg->ZpScale;
                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Kernels.TileAt(j->S, tile);
                    e.RowSum = j->RowSum + m0;
                    var c = seg->C + m0 * seg->Ldc + blk * 16;
                    if (tile == 0)
                    {
                        Kernels.Block<Int8Panel, Yes, Affine>(a + m0 * seg->K, seg->K, (byte*)(seg->W + blk * 16), seg->N, seg->K, c, seg->Ldc, &e, rows);
                    }
                    else
                    {
                        Kernels.Block<Int8Panel, No, Affine>(a + m0 * seg->K, seg->K, (byte*)(seg->W + blk * 16), seg->N, seg->K, c, seg->Ldc, &e, rows);
                    }

                    la.Step(step);
                }
            }
        }

        la.Step(int.MaxValue);
    }

    /// <summary>int8 products: each 16-column block is packed into k-quads once, then every 4-row tile of XQ runs against it.</summary>
    private static void Products8(Job* j, int t, Seg* segs, int count)
    {
        var tiles = Int8Kernels.Tiles(j->S);
        var calls = 0;
        for (var i = 0; i < count; i++)
        {
            var (from, to) = Lookahead.Share(segs, count, i, t, j->T);
            calls += Math.Max(0, to - from);
        }

        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var step = (la.Rows + calls - 1) / Math.Max(1, calls);
        var pack = j->Pack + t * PackBytes;
        var acc = j->Acc + t * 64;
        Epilogue e;
        for (var i = 0; i < count; i++)
        {
            var seg = segs + i;
            var (from, to) = Lookahead.Share(segs, count, i, t, j->T);
            e.Scale = seg->Scale;
            e.ZpScale = seg->ZpScale;
            for (var blk = from; blk < to; blk++)
            {
                Int8Kernels.PackQuads(seg->W + blk * 16, seg->N, seg->K, pack);
                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Int8Kernels.TileAt(j->S, tile);
                    Tile8(j, pack, seg->K, m0, rows, acc);
                    e.RowSum = j->RowSum + m0;
                    Int8Kernels.AffineTile(acc, seg->C + m0 * seg->Ldc + blk * 16, seg->Ldc, rows, &e);
                }

                la.Step(step);
            }
        }

        la.Step(int.MaxValue);
    }

    private static void GateUp8(Job* j, int t, float* gate)
    {
        var g = j->Sg;
        var u = j->Su;
        var (b0, b1) = Workers.Split(g.N / 16, t, j->T);
        var tiles = Int8Kernels.Tiles(j->S);
        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var step = (la.Rows + 2 * (b1 - b0) - 1) / Math.Max(1, 2 * (b1 - b0));
        var pack = j->Pack + t * PackBytes;
        var acc = j->Acc + t * 64;
        Epilogue eg, eu;
        eg.Scale = g.Scale;
        eg.ZpScale = g.ZpScale;
        eu.Scale = u.Scale;
        eu.ZpScale = u.ZpScale;
        for (var blk = b0; blk < b1; blk++)
        {
            Int8Kernels.PackQuads(g.W + blk * 16, g.N, g.K, pack);
            for (var tile = 0; tile < tiles; tile++)
            {
                var (m0, rows) = Int8Kernels.TileAt(j->S, tile);
                Tile8(j, pack, g.K, m0, rows, acc);
                eg.RowSum = j->RowSum + m0;
                Int8Kernels.AffineTile(acc, gate + m0 * 16, 16, rows, &eg);
            }

            la.Step(step);
            Int8Kernels.PackQuads(u.W + blk * 16, u.N, u.K, pack);
            for (var tile = 0; tile < tiles; tile++)
            {
                var (m0, rows) = Int8Kernels.TileAt(j->S, tile);
                Tile8(j, pack, u.K, m0, rows, acc);
                eu.RowSum = j->RowSum + m0;
                var c = u.C + m0 * u.Ldc + blk * 16;
                Int8Kernels.AffineTile(acc, c, u.Ldc, rows, &eu);
                GeluMul(j, t, gate + m0 * 16, c, u.Ldc, rows);
            }

            la.Step(step);
        }

        la.Step(int.MaxValue);
    }

    /// <summary>int16 x int8 products: each block packed as int16 pairs once, then every 6-row tile of XS runs against it.</summary>
    private static void Products16(Job* j, int t, Seg* segs, int count)
    {
        var tiles = Kernels.Tiles(j->S);
        var total = 0;
        for (var i = 0; i < count; i++)
        {
            total += segs[i].N / 16;
        }

        var (s0, s1) = Workers.Split(total, t, j->T);
        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var step = (la.Rows + (s1 - s0) - 1) / Math.Max(1, s1 - s0);
        var pack = j->Pack16 + t * Ffn * 16;
        Epilogue e;
        Claimer cl = default;
        cl.Init(j, t, total);
        while (cl.Next(out var g0, out var g1))
        {
            for (var g = g0; g < g1; g++)
            {
                var seg = Claimer.Locate(segs, count, g, out var blk);
                e.Scale = seg->Scale;
                e.ZpScale = seg->ZpScale;
                Int16Kernels.Pack(seg->W + blk * 16, seg->N, seg->K, pack);
                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Kernels.TileAt(j->S, tile);
                    e.RowSum = j->RowSum + m0;
                    Int16Kernels.Block(j->XS + m0 * QLd, QLd, pack, seg->K, seg->C + m0 * seg->Ldc + blk * 16, seg->Ldc, &e, j->XScale + m0, rows);
                }

                la.Step(step);
            }
        }

        la.Step(int.MaxValue);
    }

    private static void GateUp16(Job* j, int t, float* gate)
    {
        var g = j->Sg;
        var u = j->Su;
        var tiles = Kernels.Tiles(j->S);
        var (s0, s1) = Workers.Split(g.N / 16, t, j->T);
        Lookahead la = default;
        la.Init(&j->Next0, j->NextCount, t, j->T);
        var step = (la.Rows + 2 * (s1 - s0) - 1) / Math.Max(1, 2 * (s1 - s0));
        var pack = j->Pack16 + t * Ffn * 16;
        Epilogue eg, eu;
        eg.Scale = g.Scale;
        eg.ZpScale = g.ZpScale;
        eu.Scale = u.Scale;
        eu.ZpScale = u.ZpScale;
        Claimer cl = default;
        cl.Init(j, t, g.N / 16);
        while (cl.Next(out var b0, out var b1))
        {
            for (var blk = b0; blk < b1; blk++)
            {
                Int16Kernels.Pack(g.W + blk * 16, g.N, g.K, pack);
                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Kernels.TileAt(j->S, tile);
                    eg.RowSum = j->RowSum + m0;
                    Int16Kernels.Block(j->XS + m0 * QLd, QLd, pack, g.K, gate + m0 * 16, 16, &eg, j->XScale + m0, rows);
                }

                la.Step(step);
                Int16Kernels.Pack(u.W + blk * 16, u.N, u.K, pack);
                for (var tile = 0; tile < tiles; tile++)
                {
                    var (m0, rows) = Kernels.TileAt(j->S, tile);
                    eu.RowSum = j->RowSum + m0;
                    var c = u.C + m0 * u.Ldc + blk * 16;
                    Int16Kernels.Block(j->XS + m0 * QLd, QLd, pack, u.K, c, u.Ldc, &eu, j->XScale + m0, rows);
                    GeluMul(j, t, gate + m0 * 16, c, u.Ldc, rows);
                }

                la.Step(step);
            }
        }

        la.Step(int.MaxValue);
    }

    private static void Tile8(Job* j, sbyte* pack, int k, int m0, int rows, float* acc)
    {
        NativeMemory.Clear(acc, (nuint)(rows * 64));
        Int8Kernels.Block(j->XQ + m0 * QLd, QLd, j->XD + m0 * DLd, DLd, pack, k, Int8Kernels.BlockSize, acc, rows);
    }

    /// <summary>One row times a matrix (the dense head), column blocks split over the workers.</summary>
    private static void Single(Job* j, int t, float* a, float sum, Seg* seg)
    {
        var (b0, b1) = Workers.Split(seg->N / 16, t, j->T);
        Epilogue e;
        e.Scale = seg->Scale;
        e.ZpScale = seg->ZpScale;
        e.RowSum = &sum;
        for (var blk = b0; blk < b1; blk++)
        {
            Kernels.Block<Int8Panel, Yes, Affine>(a, seg->K, (byte*)(seg->W + blk * 16), seg->N, seg->K, seg->C + blk * 16, seg->N, &e, 1);
        }
    }

    /// <summary>For this worker's rows: h += norm(D) * wPost; X = norm(h) * wNext; RowSum = sum of the X row.</summary>
    private static void ResidualRows(Job* j, int t, float* wPost, float* wNext)
    {
        var (r0, r1) = Workers.Split(j->S, t, j->T);
        for (var r = r0; r < r1; r++)
        {
            var h = j->H + r * Hidden;
            var d = j->D + r * Hidden;
            if (Tp.On)
            {
                Tp.Residual(h, d, wPost, j->Tmp + t * Ffn, Hidden, j->Eps);
                j->RowSum[r] = Tp.Norm(h, j->X + r * Hidden, wNext, Hidden, j->Eps);
            }
            else
            {
                Residual(h, d, wPost, Hidden, j->Eps);
                j->RowSum[r] = Norm(h, j->X + r * Hidden, wNext, Hidden, j->Eps);
            }

            Quantize(j, j->X + r * Hidden, Hidden, r);
        }
    }

    private static void GeluMul(Job* j, int t, float* gate, float* c, int ldc, int rows)
    {
        if (Tp.Best)
        {
            Tp.GeluMulTile(gate, c, ldc, rows, j->Tmp + t * Ffn);
        }
        else
        {
            Kernels.GeluMulTile(gate, c, ldc, rows);
        }
    }

    /// <summary>h += d * invRms(d) * w.</summary>
    internal static void Residual(float* h, float* d, float* w, int dim, float eps)
    {
        var inv = Vector256.Create(InvRms(d, dim, eps));
        for (var c = 0; c < dim; c += 8)
        {
            Avx.Store(h + c, Fma.MultiplyAdd(Avx.LoadVector256(d + c) * inv, Avx.LoadVector256(w + c), Avx.LoadVector256(h + c)));
        }
    }

    internal static float InvRms(float* x, int dim, float eps)
    {
        var a0 = Vector256<float>.Zero;
        var a1 = Vector256<float>.Zero;
        for (var c = 0; c < dim; c += 16)
        {
            var v0 = Avx.LoadVector256(x + c);
            var v1 = Avx.LoadVector256(x + c + 8);
            a0 = Fma.MultiplyAdd(v0, v0, a0);
            a1 = Fma.MultiplyAdd(v1, v1, a1);
        }

        return 1f / MathF.Sqrt(Vector256.Sum(a0 + a1) / dim + eps);
    }

    /// <summary>y = x * invRms(x) * w; returns the sum of y.</summary>
    internal static float Norm(float* x, float* y, float* w, int dim, float eps)
    {
        var inv = Vector256.Create(InvRms(x, dim, eps));
        var sum = Vector256<float>.Zero;
        for (var c = 0; c < dim; c += 8)
        {
            var v = Avx.LoadVector256(x + c) * inv * Avx.LoadVector256(w + c);
            Avx.Store(y + c, v);
            sum += v;
        }

        return Vector256.Sum(sum);
    }

    private static void NormRope(Job* j, float* x, float* w, int pos)
    {
        var inv = Vector256.Create(InvRms(x, HeadDim, j->Eps));
        var cosRow = j->Cos + pos * HalfDim;
        var sinRow = j->Sin + pos * HalfDim;
        var cz = Vector256.Create(j->CosZp);
        var cs = Vector256.Create(j->CosScale);
        var sz = Vector256.Create(j->SinZp);
        var ss = Vector256.Create(j->SinScale);
        for (var i = 0; i < HalfDim; i += 8)
        {
            var a = Avx.LoadVector256(x + i) * inv * Avx.LoadVector256(w + i);
            var b = Avx.LoadVector256(x + i + HalfDim) * inv * Avx.LoadVector256(w + i + HalfDim);
            var cos = (Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(cosRow + i)) - cz) * cs;
            var sin = (Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(sinRow + i)) - sz) * ss;
            Avx.Store(x + i, a * cos - b * sin);
            Avx.Store(x + i + HalfDim, b * cos + a * sin);
        }
    }

    internal static void Softmax(float* x, int n)
    {
        var max = float.NegativeInfinity;
        for (var i = 0; i < n; i++)
        {
            max = MathF.Max(max, x[i]);
        }

        var vmax = Vector256.Create(max);
        var acc = Vector256<float>.Zero;
        var j = 0;
        for (; j + 8 <= n; j += 8)
        {
            var e = Vector256.Exp(Avx.LoadVector256(x + j) - vmax);
            Avx.Store(x + j, e);
            acc += e;
        }

        var sum = Vector256.Sum(acc);
        for (; j < n; j++)
        {
            x[j] = MathF.Exp(x[j] - max);
            sum += x[j];
        }

        var inv = Vector256.Create(1f / sum);
        for (j = 0; j + 8 <= n; j += 8)
        {
            Avx.Store(x + j, Avx.LoadVector256(x + j) * inv);
        }

        for (; j < n; j++)
        {
            x[j] /= sum;
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _w.Dispose();
        Free(_j);
        NativeMemory.AlignedFree(_j->Pool);
        NativeMemory.AlignedFree(_j->D1.C);
        NativeMemory.AlignedFree(_j->D2.C);
        NativeMemory.AlignedFree(_j->Bar);
        NativeMemory.AlignedFree(_j->Counter);
        NativeMemory.AlignedFree(_j);
    }
}
