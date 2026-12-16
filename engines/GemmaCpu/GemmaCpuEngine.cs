using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using GemmaCpu.ForwardPass;
using GemmaCpu.Threads;
using GemmaCpu.Weights;

namespace GemmaCpu;

/// <summary>
///     EmbeddingGemma-300m int8 (onnx-community <c>model_quantized.onnx</c>) on an x64 CPU with AVX2 and FMA.
///     One caller at a time: <see cref="Embed" /> runs the forward pass on the engine's own worker threads.
/// </summary>
public sealed class GemmaCpuEngine : IDisposable
{
    public const string Version = "gemma-cpu 1";

    private readonly GemmaModel _model;
    private readonly FusedEngine _engine;
    private bool _disposed;

    private GemmaCpuEngine(GemmaModel model, FusedEngine engine)
    {
        _model = model;
        _engine = engine;
    }

    public static bool IsSupported => RuntimeInformation.ProcessArchitecture == Architecture.X64 && Avx2.IsSupported && Fma.IsSupported;

    public int Dim => GemmaModel.Hidden;

    /// <summary>Maps the model and its external weights; throws on a graph the engine does not know.</summary>
    public static GemmaCpuEngine Open(string onnxPath, int threads)
    {
        if (!IsSupported)
        {
            throw new PlatformNotSupportedException("gemma-cpu needs an x64 CPU with AVX2 and FMA");
        }

        var model = GemmaModel.Load(onnxPath);
        try
        {
            var engine = new FusedEngine(model, threads);
            return new GemmaCpuEngine(model, engine);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>The L2-normalised sentence embedding of <paramref name="ids" />, as the graph's sentence_embedding.</summary>
    /// <exception cref="ArgumentOutOfRangeException">
    ///     <paramref name="ids" /> is empty or longer than <see cref="GemmaModel.MaxPositions" />, or holds an id outside [0, <see cref="GemmaModel.Vocab" />).
    /// </exception>
    /// <exception cref="ObjectDisposedException">The engine is disposed.</exception>
    public float[] Embed(ReadOnlySpan<int> ids)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (ids.Length < 1 || ids.Length > GemmaModel.MaxPositions)
        {
            throw new ArgumentOutOfRangeException(nameof(ids), ids.Length, $"the length must be in [1, {GemmaModel.MaxPositions}]");
        }

        foreach (var id in ids)
        {
            if ((uint)id >= GemmaModel.Vocab)
            {
                throw new ArgumentOutOfRangeException(nameof(ids), id, $"ids must be in [0, {GemmaModel.Vocab})");
            }
        }

        var mask = _engine.Pool.PinCaller();
        try
        {
            var tokenIds = ids.ToArray();
            return _engine.Embed(tokenIds);
        }
        finally
        {
            Workers.RestoreCaller(mask);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _engine.Dispose();
        _model.Dispose();
    }
}
