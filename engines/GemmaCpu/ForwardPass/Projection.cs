using GemmaCpu.Weights;

namespace GemmaCpu.ForwardPass;

/// <summary>One int8 weight matrix as the kernels see it, and where its product goes.</summary>
internal readonly struct Projection(QMatrix weight, float[]? output, int outputStride)
{
    public QMatrix Weight { get; } = weight;
    public float[]? Output { get; } = output;
    public int OutputStride { get; } = outputStride;
    public int Blocks => Weight.Columns / 16;
    public float ZeroPointScale => Weight.Scale * Weight.ZeroPoint;
}
