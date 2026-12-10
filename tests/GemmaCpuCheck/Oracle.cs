using GemmaCpu;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.Tokenizers;

namespace GemmaCpuCheck;

/// <summary>ONNX Runtime on the original graph, with the options memfind uses for a query session.</summary>
internal sealed class Oracle : IDisposable
{
    private readonly InferenceSession _session;
    private readonly RunOptions _run = new();

    public Oracle(string model, int threads, bool folded, bool pinned = false)
    {
        using var options = new SessionOptions();
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        options.IntraOpNumThreads = threads;
        options.InterOpNumThreads = 1;
        options.AddSessionConfigEntry("session.disable_prepacking", "1");
        if (folded)
        {
            options.AddSessionConfigEntry("session.disable_quant_qdq", "1");
        }

        if (pinned)
        {
            // The pool's threads (all but the caller) on the other physical cores of the first CCD, as the
            // engine pins its workers. ORT numbers logical processors from 1.
            var cpus = Topology.Plan(threads, "compact").Skip(1).Select(c => (c + 1).ToString());
            options.AddSessionConfigEntry("session.intra_op_thread_affinities", string.Join(';', cpus));
        }

        _session = new InferenceSession(model, options);
    }

    public float[] Run(int[] ids, string output = "sentence_embedding")
    {
        var shape = new long[] { 1, ids.Length };
        var idv = ids.Select(i => (long)i).ToArray();
        var mask = Enumerable.Repeat(1L, ids.Length).ToArray();
        using var a = OrtValue.CreateTensorValueFromMemory(idv, shape);
        using var b = OrtValue.CreateTensorValueFromMemory(mask, shape);
        using var outputs = _session.Run(_run, ["input_ids", "attention_mask"], [a, b], [output]);
        return outputs[0].GetTensorDataAsSpan<float>().ToArray();
    }

    public void Dispose()
    {
        _session.Dispose();
        _run.Dispose();
    }
}

/// <summary>memfind's query tokenisation: SentencePiece, BOS added, no EOS, query prefix, 512 tokens at most.</summary>
internal sealed class QueryTokenizer
{
    public const string Prefix = "task: search result | query: ";
    public const int MaxTokens = 512;
    private const int SepId = 1;
    private readonly SentencePieceTokenizer _sp;

    public QueryTokenizer(string path)
    {
        using var stream = File.OpenRead(path);
        _sp = SentencePieceTokenizer.Create(stream, true, false);
    }

    public int[] Encode(string query)
    {
        var text = Prefix + query;
        var ids = _sp.EncodeToIds(text, MaxTokens, out _, out var consumed).ToArray();
        if (ids.Length == MaxTokens && consumed < text.Length)
        {
            ids[^1] = SepId;
        }

        return ids;
    }
}
