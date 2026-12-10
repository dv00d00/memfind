using System.IO.MemoryMappedFiles;

namespace GemmaCpu;

/// <summary>The weights file, mapped read-only; every weight is a slice of the view, never a copy.</summary>
internal sealed unsafe class MappedWeights : IDisposable
{
    private readonly MemoryMappedFile _file;
    private readonly MemoryMappedViewAccessor? _view;

    // The view is reachable only through a pointer; this class is the one place that holds it.
    private readonly byte* _base;
    private bool _disposed;

    public MappedWeights(string path)
    {
        Length = new FileInfo(path).Length;
        _file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
        try
        {
            _view = _file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* mapped = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref mapped);
            _base = mapped + _view.PointerOffset;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public long Length { get; }

    /// <summary>length values of T at byte offset in the file.</summary>
    public ReadOnlySpan<T> Slice<T>(long offset, int length)
        where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (offset < 0 || length < 0 || offset > Length - (long)length * sizeof(T))
        {
            throw new ArgumentOutOfRangeException(nameof(offset), $"[{offset}, +{length} x {sizeof(T)}) is outside the {Length}-byte file");
        }

        return new ReadOnlySpan<T>(_base + offset, length);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_base != null)
        {
            _view!.SafeMemoryMappedViewHandle.ReleasePointer();
        }

        _view?.Dispose();
        _file.Dispose();
    }
}

/// <summary>An int8 matrix [Rows, Columns] read in place from the weights file: value = (q - ZeroPoint) * Scale.</summary>
internal readonly struct QMatrix
{
    public MappedWeights File { get; init; }
    public long Offset { get; init; }
    public int Rows { get; init; }
    public int Columns { get; init; }
    public float Scale { get; init; }
    public int ZeroPoint { get; init; }
    public string Name { get; init; }

    public ReadOnlySpan<sbyte> Data => File.Slice<sbyte>(Offset, Rows * Columns);
}

/// <summary>An int8 RoPE table [2048, 128] with its scale and zero point.</summary>
internal readonly struct QTable
{
    public MappedWeights File { get; init; }
    public long Offset { get; init; }
    public float Scale { get; init; }
    public int ZeroPoint { get; init; }

    public ReadOnlySpan<sbyte> Data => File.Slice<sbyte>(Offset, GemmaModel.MaxPositions * GemmaModel.HalfDim);
}

/// <summary>The float weight of one RMS norm.</summary>
internal readonly struct NormWeight
{
    public MappedWeights File { get; init; }
    public long Offset { get; init; }
    public int Length { get; init; }

    public ReadOnlySpan<float> Values => File.Slice<float>(Offset, Length);
}

internal sealed class Layer
{
    public QMatrix Query, Key, Value, Output, Gate, Up, Down;
    public NormWeight InputNorm, QueryNorm, KeyNorm, PostAttentionNorm, PreFeedForwardNorm, PostFeedForwardNorm;
    public QTable Cos, Sin;
    public bool Global;
}

/// <summary>
///     EmbeddingGemma-300m as the onnx-community int8 export describes it. Every weight is a slice of the
///     memory-mapped weights file; the graph is walked to find each one and to check the data flow the engine
///     hard-codes.
/// </summary>
internal sealed class GemmaModel : IDisposable
{
    public const int Hidden = 768;
    public const int Heads = 3;
    public const int HeadDim = 256;
    public const int HalfDim = HeadDim / 2;
    public const int QDim = Heads * HeadDim;
    public const int KvDim = HeadDim;
    public const int Ffn = 1152;
    public const int LayerCount = 24;
    public const int Vocab = 262144;
    public const int DenseDim = 3072;
    public const int MaxPositions = 2048;

    public QMatrix Embed;
    public float EmbedScale;
    public readonly Layer[] Layers = new Layer[LayerCount];
    public NormWeight FinalNorm;
    public QMatrix Dense1, Dense2;
    public float Epsilon;
    public float AttentionScale;
    public float PoolClamp;
    public float NormalizeEpsilon;

    private readonly MappedWeights _weights;
    private bool _disposed;
    public readonly List<string> Checks = [];

    private GemmaModel(string onnxPath)
    {
        var g = OnnxGraph.Read(onnxPath);
        var location = g.Initializers.Values.First(t => t.Location != null).Location!;
        _weights = new MappedWeights(Path.Combine(Path.GetDirectoryName(onnxPath)!, location));
        try
        {
            Walk(g, location, _weights.Length);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    private void Walk(OnnxGraph g, string location, long fileLength)
    {
        void Expect(bool ok, string what)
        {
            if (!ok)
            {
                throw new InvalidDataException("graph check failed: " + what);
            }
        }

        long External(OnnxTensor t, int type, params long[] dims)
        {
            Expect(t.DataType == type, $"{t.Name} type {t.DataType}, expected {type}");
            Expect(t.Dims.SequenceEqual(dims), $"{t.Name} dims [{string.Join(",", t.Dims)}], expected [{string.Join(",", dims)}]");
            Expect(t.Location == location, $"{t.Name} is not in {location}");
            var size = t.Elements * (type == OnnxTensor.Float ? 4 : 1);
            Expect(t.Length == size && t.Offset >= 0 && t.Offset <= fileLength - t.Length, $"{t.Name} offset {t.Offset} length {t.Length}");
            return t.Offset;
        }

        // The int8 weight of a MatMul is the output of a DequantizeLinear whose scale and zero point are
        // shared initializers (the export deduplicates equal scalars across tensors), so follow the node.
        QMatrix Weight(OnnxNode matmul, int rows, int columns)
        {
            Expect(matmul.Op == "MatMul", $"{matmul} is a MatMul");
            var dq = g.Producers[matmul.Inputs[1]];
            Expect(dq.Op == "DequantizeLinear", $"{matmul} weight comes from DequantizeLinear");
            var q = g.Initializers[dq.Inputs[0]];
            return new QMatrix
            {
                File = _weights,
                Offset = External(q, OnnxTensor.Int8, rows, columns),
                Rows = rows,
                Columns = columns,
                Scale = g.Initializers[dq.Inputs[1]].Scalar(),
                ZeroPoint = (int)g.Initializers[dq.Inputs[2]].Scalar(),
                Name = q.Name,
            };
        }

        QTable Table(string dequantized)
        {
            var dq = g.Producers[dequantized];
            Expect(dq.Op == "DequantizeLinear", $"{dequantized} comes from DequantizeLinear");
            return new QTable
            {
                File = _weights,
                Offset = External(g.Initializers[dq.Inputs[0]], OnnxTensor.Int8, MaxPositions, HalfDim),
                Scale = g.Initializers[dq.Inputs[1]].Scalar(),
                ZeroPoint = (int)g.Initializers[dq.Inputs[2]].Scalar(),
            };
        }

        NormWeight Norm(OnnxNode node, string input, int dim)
        {
            Expect(node.Op == "SimplifiedLayerNormalization", $"{node} op");
            Expect(node.Inputs[0] == input, $"{node} reads {input}, not {node.Inputs[0]}");
            Expect(node.IntAttr("axis") == -1 && node.IntAttr("stash_type") == 1, $"{node} axis/stash_type");
            var eps = node.FloatAttr("epsilon");
            if (Epsilon == 0)
            {
                Epsilon = eps;
            }

            Expect(eps == Epsilon, $"{node} epsilon {eps}");
            return new NormWeight { File = _weights, Offset = External(g.Initializers[node.Inputs[1]], OnnxTensor.Float, dim), Length = dim };
        }

        float Constant(OnnxNode node, int input)
        {
            return g.Initializers[node.Inputs[input]].Scalar();
        }

        Expect(g.Inputs.SequenceEqual(["input_ids", "attention_mask"]), "inputs are input_ids, attention_mask");

        // Embedding: Gather(DequantizeLinear(table), input_ids) * constant.
        var gather = g.Node("/model/embed_tokens/Gather");
        Expect(gather.Op == "Gather" && gather.Inputs[1] == "input_ids", "Gather reads input_ids");
        var embedDq = g.Producers[gather.Inputs[0]];
        Expect(embedDq.Op == "DequantizeLinear", "token table is dequantized");
        Embed = new QMatrix
        {
            File = _weights,
            Offset = External(g.Initializers[embedDq.Inputs[0]], OnnxTensor.Int8, Vocab, Hidden),
            Rows = Vocab,
            Columns = Hidden,
            Scale = g.Initializers[embedDq.Inputs[1]].Scalar(),
            ZeroPoint = (int)g.Initializers[embedDq.Inputs[2]].Scalar(),
            Name = "embed_tokens",
        };
        var embedMul = g.Node("/model/embed_tokens/Mul");
        Expect(embedMul.Op == "Mul" && embedMul.Inputs[0] == gather.Outputs[0], "Mul scales the gathered rows");
        EmbedScale = Constant(embedMul, 1);
        Checks.Add($"embed: int8 [{Vocab},{Hidden}] scale {Embed.Scale} zp {Embed.ZeroPoint}, times {EmbedScale}");

        // Positions: CumSum(attention_mask) - 1, so 0..S-1 for one unpadded sequence.
        var cumsum = g.Node("/model/dynamic_position_ids/CumSum");
        Expect(cumsum.Op == "CumSum" && cumsum.Inputs[0] == "attention_mask", "positions are a cumulative sum of the mask");
        var positionSub = g.Node("/model/dynamic_position_ids/Sub");
        Expect(positionSub.Op == "Sub" && Constant(positionSub, 1) == 1, "positions start at 0");

        // Attention bias: (1 - mask) * -FLT_MAX, the same for every layer: no sliding window in the graph.
        var maskMul = g.Node("/model/attn_mask_reformat/Mul");
        Expect(maskMul.Op == "Mul" && Constant(maskMul, 1) == float.MinValue, "padding bias is -FLT_MAX");
        var expand = g.Node("/model/attn_mask_reformat/Expand");
        Expect(expand.Op == "Expand", "padding bias is expanded");
        var bias = expand.Outputs[0];

        var residual = embedMul.Outputs[0];
        var globals = new List<int>();
        for (var i = 0; i < LayerCount; i++)
        {
            var p = $"/model/layers.{i}";
            var l = Layers[i] = new Layer();
            var inNorm = g.Node($"{p}/input_layernorm/LayerNorm");
            l.InputNorm = Norm(inNorm, residual, Hidden);
            var x = inNorm.Outputs[0];
            var q = g.Node($"{p}/attn/q_proj/MatMul");
            var k = g.Node($"{p}/attn/k_proj/MatMul");
            var v = g.Node($"{p}/attn/v_proj/MatMul");
            Expect(q.Inputs[0] == x && k.Inputs[0] == x && v.Inputs[0] == x, $"{p} q/k/v read the input norm");
            l.Query = Weight(q, Hidden, QDim);
            l.Key = Weight(k, Hidden, KvDim);
            l.Value = Weight(v, Hidden, KvDim);

            var qNorm = g.Node($"{p}/attn/q_norm/SimplifiedLayerNormalization");
            var kNorm = g.Node($"{p}/attn/k_norm/SimplifiedLayerNormalization");
            Expect(Reshaped(g, qNorm.Inputs[0], q.Outputs[0]), $"{p} q_norm reads q per head");
            Expect(Reshaped(g, kNorm.Inputs[0], k.Outputs[0]), $"{p} k_norm reads k");
            l.QueryNorm = Norm(qNorm, qNorm.Inputs[0], HeadDim);
            l.KeyNorm = Norm(kNorm, kNorm.Inputs[0], HeadDim);

            var qRope = g.Node($"{p}/attn/q_rotary/RotaryEmbedding");
            var kRope = g.Node($"{p}/attn/k_rotary/RotaryEmbedding");
            foreach (var r in new[] { qRope, kRope })
            {
                Expect(r.Op == "RotaryEmbedding" && r.IntAttr("interleaved") == 0 && r.IntAttr("rotary_embedding_dim") == 0, $"{r} rotates halves of the whole head");
                Expect(r.Inputs[1] == "/model/dynamic_position_ids/Slice/output_0", $"{r} uses the mask positions");
                Expect(r.Inputs[2] == qRope.Inputs[2] && r.Inputs[3] == qRope.Inputs[3], $"{p} q and k share a cache");
            }

            Expect(Reshaped(g, qRope.Inputs[0], qNorm.Outputs[0]), $"{p} q rotary reads q_norm");
            Expect(Reshaped(g, kRope.Inputs[0], kNorm.Outputs[0]), $"{p} k rotary reads k_norm");
            l.Global = qRope.Inputs[2].Contains("global");
            Expect(l.Global || qRope.Inputs[2].Contains("local"), $"{p} cache name");
            if (l.Global)
            {
                globals.Add(i);
            }

            l.Cos = Table(qRope.Inputs[2]);
            l.Sin = Table(qRope.Inputs[3]);

            var mha = g.Node($"{p}/attn/MultiHeadAttention");
            Expect(mha.Op == "MultiHeadAttention" && mha.Inputs[0] == qRope.Outputs[0], $"{p} attention query is q rotary");
            Expect(mha.Inputs[5] == bias, $"{p} attention uses the padding bias");
            Expect(mha.IntAttr("num_heads") == Heads, $"{p} heads");
            var scale = mha.FloatAttr("scale");
            if (i == 0)
            {
                AttentionScale = scale;
            }

            Expect(scale == AttentionScale, $"{p} attention scale {scale}, layer 0 has {AttentionScale}");
            // K and V reach attention through repeat_kv (one kv head expanded to three).
            Expect(Upstream(g, mha.Inputs[1], kRope.Outputs[0]), $"{p} attention key is k rotary");
            Expect(Upstream(g, mha.Inputs[2], v.Outputs[0]), $"{p} attention value is v");

            var o = g.Node($"{p}/attn/o_proj/MatMul");
            Expect(o.Inputs[0] == mha.Outputs[0], $"{p} o_proj reads attention");
            l.Output = Weight(o, QDim, Hidden);
            var postAttn = g.Node($"{p}/post_attention_layernorm/LayerNorm");
            l.PostAttentionNorm = Norm(postAttn, o.Outputs[0], Hidden);
            var add1 = g.Node($"{p}/Add_1");
            Expect(add1.Op == "Add" && add1.Inputs.ToHashSet().SetEquals([residual, postAttn.Outputs[0]]), $"{p} Add_1 is the attention residual");

            var preFf = g.Node($"{p}/pre_feedforward_layernorm/LayerNorm");
            l.PreFeedForwardNorm = Norm(preFf, add1.Outputs[0], Hidden);
            var gate = g.Node($"{p}/mlp/gate_proj/MatMul");
            var up = g.Node($"{p}/mlp/up_proj/MatMul");
            Expect(gate.Inputs[0] == preFf.Outputs[0] && up.Inputs[0] == preFf.Outputs[0], $"{p} gate/up read the pre-ff norm");
            l.Gate = Weight(gate, Hidden, Ffn);
            l.Up = Weight(up, Hidden, Ffn);
            var gelu = g.Node($"{p}/mlp/act_fn/FastGelu");
            Expect(gelu.Op == "Gelu" && gelu.StringAttr("approximate") == "tanh" && gelu.Inputs[0] == gate.Outputs[0], $"{p} tanh Gelu of gate");
            var mul = g.Node($"{p}/mlp/Mul");
            Expect(mul.Op == "Mul" && mul.Inputs.ToHashSet().SetEquals([gelu.Outputs[0], up.Outputs[0]]), $"{p} Gelu(gate) * up");
            var down = g.Node($"{p}/mlp/down_proj/MatMul");
            Expect(down.Inputs[0] == mul.Outputs[0], $"{p} down reads the product");
            l.Down = Weight(down, Ffn, Hidden);
            var postFf = g.Node($"{p}/post_feedforward_layernorm/LayerNorm");
            l.PostFeedForwardNorm = Norm(postFf, down.Outputs[0], Hidden);
            var add2 = g.Node($"{p}/Add_2");
            Expect(add2.Op == "Add" && add2.Inputs.ToHashSet().SetEquals([add1.Outputs[0], postFf.Outputs[0]]), $"{p} Add_2 is the feed-forward residual");
            residual = add2.Outputs[0];
        }

        var final = g.Node("/model/layers.24/final_norm_layernorm/LayerNorm");
        FinalNorm = Norm(final, residual, Hidden);
        Expect(final.Outputs[0] == "last_hidden_state", "final norm gives last_hidden_state");

        var masked = g.Node("/model/st/pool_0/masked_embeddings");
        Expect(masked.Op == "Mul" && masked.Inputs[0] == "last_hidden_state", "pooling reads last_hidden_state");
        var clamp = g.Node("/model/st/pool_0/clamp_min");
        Expect(clamp.Op == "Clip", "pooling clamps the token count");
        PoolClamp = Constant(clamp, 1);
        var dense1 = g.Node("/model/st/dense_1/MatMul");
        var squeeze = g.Node("/model/st/pool_0/squeeze");
        Expect(squeeze.Op == "Squeeze" && dense1.Inputs[0] == squeeze.Outputs[0], "dense_1 reads the mean");
        Dense1 = Weight(dense1, Hidden, DenseDim);
        var dense2 = g.Node("/model/st/dense_2/MatMul");
        Expect(dense2.Inputs[0] == dense1.Outputs[0], "dense_2 follows dense_1 with nothing between");
        Dense2 = Weight(dense2, DenseDim, Hidden);
        var pow = g.Node("/model/st/normalize_3/Pow");
        Expect(pow.Op == "Pow" && pow.Inputs[0] == dense2.Outputs[0] && Constant(pow, 1) == 2, "normalize squares dense_2");
        var addEpsilon = g.Node("/model/st/normalize_3/AddEpsilon");
        Expect(addEpsilon.Op == "Add", "normalize adds epsilon");
        NormalizeEpsilon = Constant(addEpsilon, 1);
        var div = g.Node("/model/st/normalize_3/Div");
        Expect(div.Op == "Div" && div.Outputs[0] == "sentence_embedding", "Div gives sentence_embedding");

        Checks.Add($"layers: {LayerCount}, global rope at [{string.Join(",", globals)}], attention scale {AttentionScale}, epsilon {Epsilon}");
        Checks.Add($"pool clamp {PoolClamp}, normalize epsilon {NormalizeEpsilon} (inside the square root)");
        Checks.Add($"rope tables: scale {Layers[0].Cos.Scale} zp {Layers[0].Cos.ZeroPoint}");
    }

    public static GemmaModel Load(string onnxPath)
    {
        return new GemmaModel(onnxPath);
    }

    /// <summary>True when value is target, or a Reshape of it.</summary>
    private static bool Reshaped(OnnxGraph g, string value, string target)
    {
        return value == target || (g.Producers.TryGetValue(value, out var n) && n.Op == "Reshape" && n.Inputs[0] == target);
    }

    private static bool Upstream(OnnxGraph g, string value, string target)
    {
        var seen = new HashSet<string>();
        var stack = new Stack<string>([value]);
        while (stack.Count > 0)
        {
            var v = stack.Pop();
            if (v == target)
            {
                return true;
            }

            if (seen.Add(v) && g.Producers.TryGetValue(v, out var node))
            {
                foreach (var input in node.Inputs.Where(i => i.Length > 0))
                {
                    stack.Push(input);
                }
            }
        }

        return false;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _weights?.Dispose();
    }
}
