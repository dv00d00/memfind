namespace GemmaCpu.Weights;

internal sealed class Layer
{
    public QMatrix Query;
    public QMatrix Key;
    public QMatrix Value;
    public QMatrix Output;
    public QMatrix Gate;
    public QMatrix Up;
    public QMatrix Down;
    public NormWeight InputNorm;
    public NormWeight QueryNorm;
    public NormWeight KeyNorm;
    public NormWeight PostAttentionNorm;
    public NormWeight PreFeedForwardNorm;
    public NormWeight PostFeedForwardNorm;
    public QTable Cos;
    public QTable Sin;
    public bool Global;
}
