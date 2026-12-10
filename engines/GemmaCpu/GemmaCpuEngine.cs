using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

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

    private GemmaCpuEngine(GemmaModel model, FusedEngine engine)
    {
        _model = model;
        _engine = engine;
    }

    public static bool IsSupported =>
        RuntimeInformation.ProcessArchitecture == Architecture.X64 && Avx2.IsSupported && Fma.IsSupported;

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
            return new GemmaCpuEngine(model, new FusedEngine(model, threads));
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>The L2-normalised sentence embedding of <paramref name="ids" />, as the graph's sentence_embedding.</summary>
    public float[] Embed(ReadOnlySpan<int> ids)
    {
        return _engine.Embed(ids.ToArray());
    }

    public void Dispose()
    {
        _engine.Dispose();
        _model.Dispose();
    }
}
