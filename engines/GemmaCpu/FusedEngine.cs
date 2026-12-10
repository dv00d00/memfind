// EmbeddingGemma-300m, as Google describes it, with the sizes this ONNX export uses.
// Sources: [paper] arXiv 2509.20354 section 2.1; [gemma3] arXiv 2503.19786 section 2;
// [card] gemma.ai EmbeddingGemma model card; [graph] onnx-community model_quantized.onnx, as Model.cs checks it.
//
// def embed(ids):                       # BOS, "task: search result | query: " + text, EOS; at most 2048 [card]
//     x = token_table[ids] * sqrt(768)                  # vocabulary 262144 [gemma3]; scale [graph]
//     for i in range(24):                               # 24 layers, width 768 [paper]
//         is_global = i % 6 == 5                        # 5 local : 1 global [gemma3]; global at 5, 11, 17, 23 [graph]
//         h = rms_norm(x)                               # norm before the block [gemma3]
//         q = h @ Wq                                    # 3 heads x 256 [graph]
//         k = h @ Wk; v = h @ Wv                        # 1 shared head x 256: grouped-query attention [gemma3], sizes [graph]
//         q, k = rms_norm(q), rms_norm(k)               # QK-norm, per head [gemma3]
//         q, k = rope(q, k, base=1e6 if is_global else 1e4)   # [gemma3]
//         a = softmax(q @ k.T / 16 + padding_mask) @ v  # bidirectional [paper]; 1/16 = 1/sqrt(256); no sliding window in this graph [graph]
//         x = x + rms_norm(a @ Wo)                      # norm after the block [gemma3]
//         h = rms_norm(x)
//         f = (gelu_tanh(h @ Wgate) * (h @ Wup)) @ Wdown    # 768 -> 1152 -> 768 [graph]
//         x = x + rms_norm(f)
//     x = rms_norm(x)                                   # final norm [graph]
//     p = mean(x over tokens)                           # mean pooling [paper]
//     e = (p @ G) @ F                                   # 768 -> 3072 -> 768, no activation [paper]
//     return e / sqrt(sum(e * e) + 1e-6)                # L2 [graph]; MRL: keep e[:512|256|128], then renormalise [card]

using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static GemmaCpu.GemmaModel;

namespace GemmaCpu;

/// <summary>
///     A spin barrier for the workers of one region; the three fields sit on separate cache lines.
///     System.Threading.Barrier measured -13.6% to +13.6% p50 against it on a loaded machine, inside the noise; rerun pending.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 256)]
internal sealed class SpinBarrier
{
    [FieldOffset(64)] private int _arrived;
    [FieldOffset(128)] private int _generation;
    [FieldOffset(192)] private readonly int _count;

    public SpinBarrier(int count)
    {
        _count = count;
    }

    public void Wait()
    {
        var generation = Volatile.Read(ref _generation);
        if (Interlocked.Increment(ref _arrived) == _count)
        {
            _arrived = 0;
            Volatile.Write(ref _generation, generation + 1);
            return;
        }

        while (Volatile.Read(ref _generation) == generation)
        {
            Thread.SpinWait(1);
        }
    }
}

/// <summary>One int8 weight matrix as the kernels see it, and where its product goes.</summary>
internal readonly struct Projection(QMatrix weight, float[]? output, int outputStride)
{
    public QMatrix Weight { get; } = weight;
    public float[]? Output { get; } = output;
    public int OutputStride { get; } = outputStride;
    public int Blocks => Weight.Columns / 16;
    public float ZeroPointScale => Weight.Scale * Weight.ZeroPoint;
}

/// <summary>
///     Pulls this worker's share of the next region's weights into L2 a few rows at a time, spread over the
///     current region's kernel calls, so the DRAM stream overlaps compute instead of stalling the first tile.
/// </summary>
internal ref struct Lookahead
{
    private Projection[] _projections;
    private ReadOnlySpan<sbyte> _weights;
    private int _count, _index, _row, _worker, _threads;
    private int _from, _to;
    public int Rows;

    public void Init(Projection[] projections, int count, int worker, int threads)
    {
        _projections = projections;
        _count = count;
        _worker = worker;
        _threads = threads;
        Rows = 0;
        for (var i = 0; i < _count; i++)
        {
            var (from, to) = Share(projections.AsSpan(0, count), i, worker, threads);
            Rows += from < to ? projections[i].Weight.Rows : 0;
        }

        _index = -1;
        NextProjection();
    }

    private void NextProjection()
    {
        while (++_index < _count)
        {
            var (from, to) = Share(_projections.AsSpan(0, _count), _index, _worker, _threads);
            if (from < to)
            {
                _weights = _projections[_index].Weight.Data;
                _from = from * 16;
                _to = to * 16;
                _row = 0;
                return;
            }
        }
    }

    /// <summary>Prefetch the next rows rows of the share.</summary>
    public void Step(int rows)
    {
        for (; rows > 0 && _index < _count; rows--)
        {
            var columns = _projections[_index].Weight.Columns;
            Prefetch.ToL2(_weights.Slice(_row * columns + _from, _to - _from));
            if (++_row == _projections[_index].Weight.Rows)
            {
                NextProjection();
            }
        }
    }

    /// <summary>The column blocks of projections[index] that worker computes, when the blocks of all projections are split as one list.</summary>
    public static (int From, int To) Share(ReadOnlySpan<Projection> projections, int index, int worker, int threads)
    {
        int total = 0, first = 0;
        for (var p = 0; p < projections.Length; p++)
        {
            total += projections[p].Blocks;
            first += p < index ? projections[p].Blocks : 0;
        }

        var (from, to) = Workers.Split(total, worker, threads);
        return (Math.Max(from, first) - first, Math.Min(to, first + projections[index].Blocks) - first);
    }
}

/// <summary>
///     Every step runs on the pool, five regions per layer. Norms, residual adds and Gelu * up are fused into the
///     products they feed or follow; the embedding gather dequantises and scales in one FMA.
/// </summary>
internal sealed class FusedEngine : IDisposable
{
    /// <summary>Row stride of values: 256 + 16 floats, so its rows do not all fall into the same few cache sets.</summary>
    private const int ValueStride = KvDim + 16;

    /// <summary>Query tiles that share one pass over keys and values.</summary>
    private const int AttentionGroup = 4;

    private readonly GemmaModel _model;
    private readonly Workers _workers;
    private readonly int _threads;
    private readonly SpinBarrier _barrier;
    private readonly Action<int> _embedTokens, _projectQueryKeyValue, _attend, _projectAttention, _gateUp, _projectDown, _poolAndProject;
    private bool _disposed;

    // Activations, sized for _capacity tokens; rows are tokens.
    private int _capacity;
    private float[] _hidden = [];         // x, [tokens, 768]
    private float[] _normed = [];         // h = rms_norm(x), [tokens, 768]; the left matrix of q/k/v and gate/up
    private float[] _rowSums = [];        // the sum of each row of the next product's left matrix
    private float[] _queries = [];        // q, [tokens * 3, 256]
    private float[] _keys = [];           // k, [tokens, 256]
    private float[] _keysTransposed = []; // k.T, [256, padded tokens + 16]
    private float[] _values = [];         // v, [tokens, ValueStride]
    private float[] _scores = [];         // per worker: softmax(q @ k.T / 16) for AttentionGroup tiles of 6 query rows
    private float[] _attention = [];      // a, [tokens * 3, 256]
    private float[] _blockOutput = [];    // a @ Wo, then f, [tokens, 768]; each is normed into x right after
    private float[] _gate = [];           // per worker: h @ Wgate for one 16-column block, [tokens, 16]
    private float[] _up = [];             // h @ Wup, then gelu_tanh(gate) * up in place, [tokens, 1152]
    private float[] _scratch = [];        // per worker: 1152 floats for TensorSteps.GeluMulTile
    private readonly float[] _pooled = new float[Hidden];      // p
    private readonly float[] _expanded = new float[DenseDim];  // p @ G
    private readonly float[] _projected = new float[Hidden];   // e = (p @ G) @ F

    // The running pass.
    private int[] _ids = [];
    private int _tokens, _paddedTokens, _scoreStride; // _paddedTokens: rounded up to 16; _scoreStride = that + 16, the row stride of k.T and scores
    private float _poolScale;
    private Layer _layer = null!;
    private NormWeight _inputNorm, _nextNorm;
    private readonly Projection[] _queryKeyValue = new Projection[3];
    private Projection _attentionOutput, _gateProjection, _upProjection, _downProjection;
    private readonly Projection _dense1, _dense2;
    private readonly Projection[] _next = new Projection[3]; // the next region's matrices, for Lookahead
    private int _nextCount;

    public FusedEngine(GemmaModel model, int threads)
    {
        _model = model;
        _threads = threads;
        _workers = new Workers(threads);
        _barrier = new SpinBarrier(threads);
        _dense1 = new Projection(model.Dense1, _expanded, DenseDim);
        _dense2 = new Projection(model.Dense2, _projected, Hidden);
        _embedTokens = EmbedTokens;
        _projectQueryKeyValue = ProjectQueryKeyValue;
        _attend = Attend;
        _projectAttention = ProjectAttention;
        _gateUp = GateUp;
        _projectDown = ProjectDown;
        _poolAndProject = PoolAndProject;
    }

    public Workers Pool => _workers;

    /// <summary>Grows the activations to tokens rows; the old set stays until the new one is complete.</summary>
    private void Ensure(int tokens)
    {
        if (tokens <= _capacity)
        {
            return;
        }

        var padded = (tokens + 15) & ~15;
        var hidden = new float[tokens * Hidden];
        var normed = new float[tokens * Hidden];
        var rowSums = new float[tokens];
        var queries = new float[tokens * QDim];
        var keys = new float[tokens * KvDim];
        var keysTransposed = new float[KvDim * (padded + 16)];
        var values = new float[tokens * ValueStride];
        var scores = new float[_threads * AttentionGroup * 6 * (padded + 16)];
        var attention = new float[tokens * QDim];
        var blockOutput = new float[tokens * Hidden];
        var gate = new float[_threads * tokens * 16];
        var up = new float[tokens * Ffn];
        var scratch = new float[_threads * Ffn];

        _hidden = hidden;
        _normed = normed;
        _rowSums = rowSums;
        _queries = queries;
        _keys = keys;
        _keysTransposed = keysTransposed;
        _values = values;
        _scores = scores;
        _attention = attention;
        _blockOutput = blockOutput;
        _gate = gate;
        _up = up;
        _scratch = scratch;
        _capacity = tokens;
    }

    public float[] Embed(int[] ids)
    {
        var tokens = ids.Length;
        Ensure(tokens);
        _ids = ids;
        _tokens = tokens;
        _paddedTokens = (tokens + 15) & ~15;
        _scoreStride = _paddedTokens + 16;
        _poolScale = 1f / MathF.Max(tokens, _model.PoolClamp);
        _inputNorm = _model.Layers[0].InputNorm;
        _workers.Run(_embedTokens);
        for (var i = 0; i < LayerCount; i++)
        {
            var layer = _layer = _model.Layers[i];
            _queryKeyValue[0] = new Projection(layer.Query, _queries, QDim);
            _queryKeyValue[1] = new Projection(layer.Key, _keys, KvDim);
            _queryKeyValue[2] = new Projection(layer.Value, _values, ValueStride);
            _attentionOutput = new Projection(layer.Output, _blockOutput, Hidden);
            _gateProjection = new Projection(layer.Gate, null, 16);
            _upProjection = new Projection(layer.Up, _up, Ffn);
            _downProjection = new Projection(layer.Down, _blockOutput, Hidden);
            _nextNorm = i + 1 < LayerCount ? _model.Layers[i + 1].InputNorm : _model.FinalNorm;

            Next(_attentionOutput);
            _workers.Run(_projectQueryKeyValue);
            Next(_gateProjection, _upProjection);
            _workers.Run(_attend);
            Next(_downProjection);
            _workers.Run(_projectAttention);
            if (i + 1 < LayerCount)
            {
                var next = _model.Layers[i + 1];
                Next(new Projection(next.Query, null, 0), new Projection(next.Key, null, 0), new Projection(next.Value, null, 0));
            }
            else
            {
                Next(_dense1, _dense2);
            }

            _workers.Run(_gateUp);
            Next();
            _workers.Run(_projectDown);
        }

        _workers.Run(_poolAndProject);
        return TensorSteps.L2(_projected, _model.NormalizeEpsilon);
    }

    private void Next(params ReadOnlySpan<Projection> projections)
    {
        _nextCount = projections.Length;
        projections.CopyTo(_next);
    }

    // ---- regions -----------------------------------------------------------------------------------------

    /// <summary>x = token_table[ids] * sqrt(768), dequantised and scaled in one FMA; then layer 0's h = rms_norm(x).</summary>
    private void EmbedTokens(int worker)
    {
        var (from, to) = Workers.Split(_tokens, worker, _threads);
        var table = _model.Embed;
        var scale = table.Scale * _model.EmbedScale;
        var offset = -table.ZeroPoint * scale;
        var multiplier = Vector256.Create(scale);
        var addend = Vector256.Create(offset);
        var tokenTable = table.Data;
        var inputNorm = _inputNorm.Values;
        for (var r = from; r < to; r++)
        {
            var row = tokenTable.Slice(_ids[r] * Hidden, Hidden);
            var hidden = _hidden.AsSpan(r * Hidden, Hidden);
            ref var rowStart = ref Unsafe.As<sbyte, byte>(ref MemoryMarshal.GetReference(row));
            ref var hiddenStart = ref MemoryMarshal.GetReference(hidden);
            for (var c = 0; c < Hidden; c += 8)
            {
                Vector256.StoreUnsafe(Fma.MultiplyAdd(Kernels.ToFloat(ref Unsafe.Add(ref rowStart, c)), multiplier, addend), ref hiddenStart, (nuint)c);
            }

            _rowSums[r] = Norm(hidden, _normed.AsSpan(r * Hidden, Hidden), inputNorm, _model.Epsilon);
        }
    }

    /// <summary>q = h @ Wq; k = h @ Wk; v = h @ Wv.</summary>
    private void ProjectQueryKeyValue(int worker)
    {
        Products(worker, _normed, _queryKeyValue);
    }

    /// <summary>
    ///     q, k = rms_norm(q), rms_norm(k), then rope, row-parallel (k rows also transposed); then
    ///     a = softmax(q @ k.T / 16) @ v over query-row tiles.
    /// </summary>
    private void Attend(int worker)
    {
        var tokens = _tokens;
        var stride = _scoreStride;
        var queryNorm = _layer.QueryNorm.Values;
        var keyNorm = _layer.KeyNorm.Values;
        var cos = _layer.Cos;
        var sin = _layer.Sin;
        var (from, to) = Workers.Split(tokens * (Heads + 1), worker, _threads);
        for (var u = from; u < to; u++)
        {
            if (u < tokens * Heads)
            {
                NormRope(_queries.AsSpan(u * HeadDim, HeadDim), queryNorm, cos, sin, u / Heads);
            }
            else
            {
                var position = u - tokens * Heads;
                var key = _keys.AsSpan(position * KvDim, KvDim);
                NormRope(key, keyNorm, cos, sin, position);
                for (var d = 0; d < KvDim; d++)
                {
                    _keysTransposed[d * stride + position] = key[d];
                }
            }
        }

        _barrier.Wait();

        var rows = tokens * Heads;
        var (firstTile, endTile) = Workers.Split(Kernels.Tiles(rows), worker, _threads);
        var lookahead = new Lookahead();
        lookahead.Init(_next, _nextCount, worker, _threads);
        var step = (lookahead.Rows + (endTile - firstTile) - 1) / Math.Max(1, endTile - firstTile);
        var scores = _scores.AsSpan(worker * AttentionGroup * 6 * stride);
        var keysTransposed = MemoryMarshal.AsBytes(_keysTransposed.AsSpan());
        var values = MemoryMarshal.AsBytes(_values.AsSpan());
        var queryKey = new Epilogue { Scale = _model.AttentionScale };
        var probabilityValue = new Epilogue { Scale = 1f };
        // A group of tiles shares each 16-key block of k.T and each 16-column block of v while it is in L1.
        for (var group = firstTile; group < endTile; group += AttentionGroup)
        {
            var groupEnd = Math.Min(endTile, group + AttentionGroup);
            var first = Kernels.TileAt(rows, group).Start;
            var (lastStart, lastRows) = Kernels.TileAt(rows, groupEnd - 1);
            for (var block = 0; block < _paddedTokens; block += 16)
            {
                for (var tile = group; tile < groupEnd; tile++)
                {
                    var (start, count) = Kernels.TileAt(rows, tile);
                    Kernels.Block<FloatPanel, No, Plain>(_queries.AsSpan(start * HeadDim), HeadDim, keysTransposed[(block * 4)..], stride * 4, HeadDim,
                        scores[((start - first) * stride + block)..], stride, queryKey, count);
                }
            }

            for (var r = first; r < lastStart + lastRows; r++)
            {
                Softmax(scores.Slice((r - first) * stride, tokens));
            }

            for (var block = 0; block < HeadDim; block += 16)
            {
                for (var tile = group; tile < groupEnd; tile++)
                {
                    var (start, count) = Kernels.TileAt(rows, tile);
                    Kernels.Block<FloatPanel, No, Plain>(scores[((start - first) * stride)..], stride, values[(block * 4)..], ValueStride * 4, tokens,
                        _attention.AsSpan(start * HeadDim + block), HeadDim, probabilityValue, count);
                }
            }

            lookahead.Step(step * (groupEnd - group));
        }

        lookahead.Step(int.MaxValue);

        // Row sums of a, for the zero-point term of Wo.
        _barrier.Wait();
        var (rowFrom, rowTo) = Workers.Split(tokens, worker, _threads);
        for (var r = rowFrom; r < rowTo; r++)
        {
            _rowSums[r] = RowSum(_attention.AsSpan(r * QDim, QDim));
        }
    }

    /// <summary>x = x + rms_norm(a @ Wo); h = rms_norm(x) for the feed-forward.</summary>
    private void ProjectAttention(int worker)
    {
        Products(worker, _attention, new ReadOnlySpan<Projection>(in _attentionOutput));
        _barrier.Wait();
        ResidualRows(worker, _layer.PostAttentionNorm, _layer.PreFeedForwardNorm);
    }

    /// <summary>
    ///     gelu_tanh(h @ Wgate) * (h @ Wup). Gate and up share each column block: the gate block goes to a per-worker
    ///     buffer, then each up tile is multiplied by gelu_tanh(gate) while in L1.
    /// </summary>
    private void GateUp(int worker)
    {
        var tokens = _tokens;
        var gateWeight = _gateProjection.Weight;
        var upWeight = _upProjection.Weight;
        var gate = _gate.AsSpan(worker * tokens * 16, tokens * 16);
        var tiles = Kernels.Tiles(tokens);
        var lookahead = new Lookahead();
        lookahead.Init(_next, _nextCount, worker, _threads);
        var (from, to) = Workers.Split(_gateProjection.Blocks, worker, _threads);
        var step = (lookahead.Rows + 2 * tiles * (to - from) - 1) / Math.Max(1, 2 * tiles * (to - from));
        var gateEpilogue = new Epilogue { Scale = gateWeight.Scale, ZeroPointScale = _gateProjection.ZeroPointScale };
        var upEpilogue = new Epilogue { Scale = upWeight.Scale, ZeroPointScale = _upProjection.ZeroPointScale };
        var gateData = MemoryMarshal.AsBytes(gateWeight.Data);
        var upData = MemoryMarshal.AsBytes(upWeight.Data);
        for (var block = from; block < to; block++)
        {
            for (var tile = 0; tile < tiles; tile++)
            {
                var (start, rows) = Kernels.TileAt(tokens, tile);
                gateEpilogue.RowSums = _rowSums.AsSpan(start);
                var left = _normed.AsSpan(start * Hidden);
                if (tile == 0)
                {
                    Kernels.Block<Int8Panel, Yes, Affine>(left, Hidden, gateData[(block * 16)..], Ffn, Hidden, gate[(start * 16)..], 16, gateEpilogue, rows);
                }
                else
                {
                    Kernels.Block<Int8Panel, No, Affine>(left, Hidden, gateData[(block * 16)..], Ffn, Hidden, gate[(start * 16)..], 16, gateEpilogue, rows);
                }

                lookahead.Step(step);
            }

            for (var tile = 0; tile < tiles; tile++)
            {
                var (start, rows) = Kernels.TileAt(tokens, tile);
                upEpilogue.RowSums = _rowSums.AsSpan(start);
                var left = _normed.AsSpan(start * Hidden);
                var up = _up.AsSpan(start * Ffn + block * 16);
                if (tile == 0)
                {
                    Kernels.Block<Int8Panel, Yes, Affine>(left, Hidden, upData[(block * 16)..], Ffn, Hidden, up, Ffn, upEpilogue, rows);
                }
                else
                {
                    Kernels.Block<Int8Panel, No, Affine>(left, Hidden, upData[(block * 16)..], Ffn, Hidden, up, Ffn, upEpilogue, rows);
                }

                GeluMul(worker, gate[(start * 16)..], up, rows);
                lookahead.Step(step);
            }
        }

        lookahead.Step(int.MaxValue);

        // The product is the left matrix of Wdown; its row sums serve the zero-point term.
        _barrier.Wait();
        var (rowFrom, rowTo) = Workers.Split(tokens, worker, _threads);
        for (var r = rowFrom; r < rowTo; r++)
        {
            _rowSums[r] = RowSum(_up.AsSpan(r * Ffn, Ffn));
        }
    }

    /// <summary>f = (gelu_tanh(h @ Wgate) * (h @ Wup)) @ Wdown; x = x + rms_norm(f); then the next layer's h = rms_norm(x), or the final norm.</summary>
    private void ProjectDown(int worker)
    {
        Products(worker, _up, new ReadOnlySpan<Projection>(in _downProjection));
        _barrier.Wait();
        ResidualRows(worker, _layer.PostFeedForwardNorm, _nextNorm);
    }

    /// <summary>p = mean(x over tokens); e = (p @ G) @ F, each product on the single pooled row.</summary>
    private void PoolAndProject(int worker)
    {
        var (from, to) = Workers.Split(Hidden / 8, worker, _threads);
        var pooled = _pooled.AsSpan(from * 8, (to - from) * 8);
        var normed = _normed.AsSpan(0, _tokens * Hidden);
        var scale = Vector256.Create(_poolScale);
        ref var pooledStart = ref MemoryMarshal.GetReference(pooled);
        for (var c = 0; c < pooled.Length; c += 8)
        {
            var column = normed[(from * 8 + c)..];
            ref var columnStart = ref MemoryMarshal.GetReference(column);
            var acc = Vector256<float>.Zero;
            for (var r = 0; r < _tokens; r++)
            {
                acc += Vector256.LoadUnsafe(ref columnStart, (nuint)(r * Hidden));
            }

            Vector256.StoreUnsafe(acc * scale, ref pooledStart, (nuint)c);
        }

        _barrier.Wait();
        Single(worker, _pooled, Kernels.Sum(_pooled), _dense1);
        _barrier.Wait();
        Single(worker, _expanded, Kernels.Sum(_expanded), _dense2);
    }

    // ---- shared pieces -------------------------------------------------------------------------------------

    /// <summary>left [tokens, depth] times each projection's matrix, the column blocks of all projections split over the workers.</summary>
    private void Products(int worker, float[] left, ReadOnlySpan<Projection> projections)
    {
        var tokens = _tokens;
        var tiles = Kernels.Tiles(tokens);
        var total = 0;
        foreach (var p in projections)
        {
            total += p.Blocks;
        }

        var (from, to) = Workers.Split(total, worker, _threads);
        var lookahead = new Lookahead();
        lookahead.Init(_next, _nextCount, worker, _threads);
        var step = (lookahead.Rows + (to - from) * tiles - 1) / Math.Max(1, (to - from) * tiles);
        var epilogue = new Epilogue();
        for (var global = from; global < to; global++)
        {
            var block = global;
            var index = 0;
            while (block >= projections[index].Blocks)
            {
                block -= projections[index].Blocks;
                index++;
            }

            var projection = projections[index];
            var weight = projection.Weight;
            var depth = weight.Rows;
            var columns = weight.Columns;
            var outputStride = projection.OutputStride;
            var weights = MemoryMarshal.AsBytes(weight.Data)[(block * 16)..];
            epilogue.Scale = weight.Scale;
            epilogue.ZeroPointScale = projection.ZeroPointScale;
            for (var tile = 0; tile < tiles; tile++)
            {
                var (start, rows) = Kernels.TileAt(tokens, tile);
                epilogue.RowSums = _rowSums.AsSpan(start);
                var output = projection.Output.AsSpan(start * outputStride + block * 16);
                if (tile == 0)
                {
                    Kernels.Block<Int8Panel, Yes, Affine>(left.AsSpan(start * depth), depth, weights, columns, depth, output, outputStride, epilogue, rows);
                }
                else
                {
                    Kernels.Block<Int8Panel, No, Affine>(left.AsSpan(start * depth), depth, weights, columns, depth, output, outputStride, epilogue, rows);
                }

                lookahead.Step(step);
            }
        }

        lookahead.Step(int.MaxValue);
    }

    /// <summary>One row times a matrix (the dense head), column blocks split over the workers.</summary>
    private void Single(int worker, float[] left, float sum, in Projection projection)
    {
        var weight = projection.Weight;
        var (from, to) = Workers.Split(projection.Blocks, worker, _threads);
        var epilogue = new Epilogue { Scale = weight.Scale, ZeroPointScale = projection.ZeroPointScale, RowSums = new ReadOnlySpan<float>(in sum) };
        var weights = MemoryMarshal.AsBytes(weight.Data);
        for (var block = from; block < to; block++)
        {
            Kernels.Block<Int8Panel, Yes, Affine>(left, weight.Rows, weights[(block * 16)..], weight.Columns, weight.Rows,
                projection.Output.AsSpan(block * 16), weight.Columns, epilogue, 1);
        }
    }

    /// <summary>For this worker's rows: x += rms_norm(blockOutput) * post; h = rms_norm(x) * next; rowSums = sum of the h row.</summary>
    private void ResidualRows(int worker, NormWeight post, NormWeight next)
    {
        var postWeight = post.Values;
        var nextWeight = next.Values;
        var epsilon = _model.Epsilon;
        var (from, to) = Workers.Split(_tokens, worker, _threads);
        for (var r = from; r < to; r++)
        {
            var hidden = _hidden.AsSpan(r * Hidden, Hidden);
            var output = _blockOutput.AsSpan(r * Hidden, Hidden);
            Residual(hidden, output, postWeight, epsilon);
            _rowSums[r] = Norm(hidden, _normed.AsSpan(r * Hidden, Hidden), nextWeight, epsilon);
        }
    }

    private void GeluMul(int worker, ReadOnlySpan<float> gate, Span<float> up, int rows)
    {
        TensorSteps.GeluMulTile(gate, up, Ffn, rows, _scratch.AsSpan(worker * Ffn, Ffn));
    }

    private static float RowSum(ReadOnlySpan<float> row) => TensorSteps.Sum(row);

    private static void Softmax(Span<float> scores) => TensorSteps.Softmax(scores);

    /// <summary>hidden += row * inverseRms(row) * weight.</summary>
    internal static void Residual(Span<float> hidden, ReadOnlySpan<float> row, ReadOnlySpan<float> weight, float epsilon)
    {
        var length = hidden.Length;
        row = row[..length];
        weight = weight[..length];
        ref var hiddenStart = ref MemoryMarshal.GetReference(hidden);
        ref var rowStart = ref MemoryMarshal.GetReference(row);
        ref var weightStart = ref MemoryMarshal.GetReference(weight);
        var inverse = Vector256.Create(InverseRms(row, epsilon));
        for (var c = 0; c < length; c += 8)
        {
            var value = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref rowStart, (nuint)c) * inverse, Vector256.LoadUnsafe(ref weightStart, (nuint)c), Vector256.LoadUnsafe(ref hiddenStart, (nuint)c));
            Vector256.StoreUnsafe(value, ref hiddenStart, (nuint)c);
        }
    }

    /// <summary>1 / sqrt(mean(row^2) + epsilon); row.Length is a multiple of 16.</summary>
    internal static float InverseRms(ReadOnlySpan<float> row, float epsilon)
    {
        ref var start = ref MemoryMarshal.GetReference(row);
        var acc0 = Vector256<float>.Zero;
        var acc1 = Vector256<float>.Zero;
        for (var c = 0; c + 16 <= row.Length; c += 16)
        {
            var value0 = Vector256.LoadUnsafe(ref start, (nuint)c);
            var value1 = Vector256.LoadUnsafe(ref start, (nuint)(c + 8));
            acc0 = Fma.MultiplyAdd(value0, value0, acc0);
            acc1 = Fma.MultiplyAdd(value1, value1, acc1);
        }

        return 1f / MathF.Sqrt(Vector256.Sum(acc0 + acc1) / row.Length + epsilon);
    }

    /// <summary>normed = row * inverseRms(row) * weight; returns the sum of normed.</summary>
    internal static float Norm(ReadOnlySpan<float> row, Span<float> normed, ReadOnlySpan<float> weight, float epsilon)
    {
        var length = row.Length;
        normed = normed[..length];
        weight = weight[..length];
        ref var rowStart = ref MemoryMarshal.GetReference(row);
        ref var normedStart = ref MemoryMarshal.GetReference(normed);
        ref var weightStart = ref MemoryMarshal.GetReference(weight);
        var inverse = Vector256.Create(InverseRms(row, epsilon));
        var sum = Vector256<float>.Zero;
        for (var c = 0; c < length; c += 8)
        {
            var value = Vector256.LoadUnsafe(ref rowStart, (nuint)c) * inverse * Vector256.LoadUnsafe(ref weightStart, (nuint)c);
            Vector256.StoreUnsafe(value, ref normedStart, (nuint)c);
            sum += value;
        }

        return Vector256.Sum(sum);
    }

    /// <summary>One head: rms_norm with weight, then rope at position.</summary>
    private void NormRope(Span<float> head, ReadOnlySpan<float> weight, QTable cos, QTable sin, int position)
    {
        head = head[..HeadDim];
        weight = weight[..HeadDim];
        var cosRow = cos.Data.Slice(position * HalfDim, HalfDim);
        var sinRow = sin.Data.Slice(position * HalfDim, HalfDim);
        var inverse = Vector256.Create(InverseRms(head, _model.Epsilon));
        ref var headStart = ref MemoryMarshal.GetReference(head);
        ref var weightStart = ref MemoryMarshal.GetReference(weight);
        ref var cosStart = ref Unsafe.As<sbyte, byte>(ref MemoryMarshal.GetReference(cosRow));
        ref var sinStart = ref Unsafe.As<sbyte, byte>(ref MemoryMarshal.GetReference(sinRow));
        var cosZeroPoint = Vector256.Create((float)cos.ZeroPoint);
        var cosScale = Vector256.Create(cos.Scale);
        var sinZeroPoint = Vector256.Create((float)sin.ZeroPoint);
        var sinScale = Vector256.Create(sin.Scale);
        for (var i = 0; i < HalfDim; i += 8)
        {
            var first = Vector256.LoadUnsafe(ref headStart, (nuint)i) * inverse * Vector256.LoadUnsafe(ref weightStart, (nuint)i);
            var second = Vector256.LoadUnsafe(ref headStart, (nuint)(i + HalfDim)) * inverse * Vector256.LoadUnsafe(ref weightStart, (nuint)(i + HalfDim));
            var cosine = (Kernels.ToFloat(ref Unsafe.Add(ref cosStart, i)) - cosZeroPoint) * cosScale;
            var sine = (Kernels.ToFloat(ref Unsafe.Add(ref sinStart, i)) - sinZeroPoint) * sinScale;
            Vector256.StoreUnsafe(first * cosine - second * sine, ref headStart, (nuint)i);
            Vector256.StoreUnsafe(second * cosine + first * sine, ref headStart, (nuint)(i + HalfDim));
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _workers.Dispose();
    }
}
