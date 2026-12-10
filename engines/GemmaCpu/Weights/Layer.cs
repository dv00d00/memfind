namespace GemmaCpu.Weights;

internal sealed class Layer
{
    public QMatrix Query, Key, Value, Output, Gate, Up, Down;
    public NormWeight InputNorm, QueryNorm, KeyNorm, PostAttentionNorm, PreFeedForwardNorm, PostFeedForwardNorm;
    public QTable Cos, Sin;
    public bool Global;
}
