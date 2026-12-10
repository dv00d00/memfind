using GemmaCpu;
using static GemmaCpu.Weights.GemmaModel;

namespace GemmaCpuCheck;

/// <summary>
///     The scalar forward pass: one plain loop per graph operation, in graph order, float32 like the ONNX graph.
///     It is the readable specification the fast engine is checked against, next to ONNX Runtime.
/// </summary>
internal static class Reference
{
    public static float[] Embed(GemmaModel m, int[] ids, float[]? lastHidden = null)
    {
        var s = ids.Length;
        var h = new float[s * Hidden];
        for (var t = 0; t < s; t++)
        {
            var row = m.Embed.Data.Slice(ids[t] * Hidden, Hidden);
            for (var c = 0; c < Hidden; c++)
            {
                h[t * Hidden + c] = (row[c] - m.Embed.ZeroPoint) * m.Embed.Scale * m.EmbedScale;
            }
        }

        var x = new float[s * Hidden];
        var q = new float[s * QDim];
        var k = new float[s * KvDim];
        var v = new float[s * KvDim];
        var attn = new float[s * QDim];
        var o = new float[s * Hidden];
        var gate = new float[s * Ffn];
        var up = new float[s * Ffn];
        var down = new float[s * Hidden];
        var scores = new float[s];

        foreach (var l in m.Layers)
        {
            RmsNorm(h, x, s, Hidden, l.InputNorm.Values, m.Epsilon);
            MatMul(x, s, l.Query, q);
            MatMul(x, s, l.Key, k);
            MatMul(x, s, l.Value, v);
            RmsNorm(q, q, s * Heads, HeadDim, l.QueryNorm.Values, m.Epsilon);
            RmsNorm(k, k, s, HeadDim, l.KeyNorm.Values, m.Epsilon);
            for (var t = 0; t < s; t++)
            {
                for (var hd = 0; hd < Heads; hd++)
                {
                    Rope(q, (t * Heads + hd) * HeadDim, t, l);
                }

                Rope(k, t * KvDim, t, l);
            }

            // One key/value head shared by the three query heads; the padding bias is zero for a real token.
            for (var hd = 0; hd < Heads; hd++)
            {
                for (var i = 0; i < s; i++)
                {
                    var max = float.NegativeInfinity;
                    for (var j = 0; j < s; j++)
                    {
                        var dot = 0f;
                        for (var d = 0; d < HeadDim; d++)
                        {
                            dot += q[(i * Heads + hd) * HeadDim + d] * k[j * KvDim + d];
                        }

                        scores[j] = dot * m.AttentionScale;
                        max = MathF.Max(max, scores[j]);
                    }

                    var sum = 0f;
                    for (var j = 0; j < s; j++)
                    {
                        scores[j] = MathF.Exp(scores[j] - max);
                        sum += scores[j];
                    }

                    for (var d = 0; d < HeadDim; d++)
                    {
                        var acc = 0f;
                        for (var j = 0; j < s; j++)
                        {
                            acc += scores[j] * v[j * KvDim + d];
                        }

                        attn[(i * Heads + hd) * HeadDim + d] = acc / sum;
                    }
                }
            }

            MatMul(attn, s, l.Output, o);
            RmsNorm(o, o, s, Hidden, l.PostAttentionNorm.Values, m.Epsilon);
            for (var i = 0; i < h.Length; i++)
            {
                h[i] += o[i];
            }

            RmsNorm(h, x, s, Hidden, l.PreFeedForwardNorm.Values, m.Epsilon);
            MatMul(x, s, l.Gate, gate);
            MatMul(x, s, l.Up, up);
            for (var i = 0; i < gate.Length; i++)
            {
                gate[i] = GeluTanh(gate[i]) * up[i];
            }

            MatMul(gate, s, l.Down, down);
            RmsNorm(down, down, s, Hidden, l.PostFeedForwardNorm.Values, m.Epsilon);
            for (var i = 0; i < h.Length; i++)
            {
                h[i] += down[i];
            }
        }

        RmsNorm(h, h, s, Hidden, m.FinalNorm.Values, m.Epsilon);
        if (lastHidden != null)
        {
            Array.Copy(h, lastHidden, h.Length);
        }

        var pooled = new float[Hidden];
        for (var t = 0; t < s; t++)
        {
            for (var c = 0; c < Hidden; c++)
            {
                pooled[c] += h[t * Hidden + c];
            }
        }

        var count = MathF.Max(s, m.PoolClamp);
        for (var c = 0; c < Hidden; c++)
        {
            pooled[c] /= count;
        }

        var d1 = new float[DenseDim];
        var d2 = new float[Hidden];
        MatMul(pooled, 1, m.Dense1, d1);
        MatMul(d1, 1, m.Dense2, d2);
        var norm = 0f;
        for (var c = 0; c < Hidden; c++)
        {
            norm += d2[c] * d2[c];
        }

        norm = MathF.Sqrt(norm + m.NormalizeEpsilon);
        for (var c = 0; c < Hidden; c++)
        {
            d2[c] /= norm;
        }

        return d2;
    }

    /// <summary>x [rows, dim] normalised by its root mean square, times the weight. Like ONNX Runtime, sums in double.</summary>
    public static void RmsNorm(float[] x, float[] y, int rows, int dim, ReadOnlySpan<float> w, float eps)
    {
        for (var r = 0; r < rows; r++)
        {
            double ms = 0;
            for (var c = 0; c < dim; c++)
            {
                ms += (double)x[r * dim + c] * x[r * dim + c];
            }

            var inv = (float)Math.Sqrt(ms / dim + eps);
            for (var c = 0; c < dim; c++)
            {
                y[r * dim + c] = x[r * dim + c] / inv * w[c];
            }
        }
    }

    /// <summary>Simulated int8 activations: 0 = off, else the block size (GEMMA_FAKEQUANT).</summary>
    public static int FakeQuant = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_FAKEQUANT"), out var f) ? f : 0;

    /// <summary>Which products FakeQuant applies to, by name fragment (GEMMA_FAKEQUANT_ONLY), or all.</summary>
    public static string? FakeOnly = Environment.GetEnvironmentVariable("GEMMA_FAKEQUANT_ONLY");

    /// <summary>y [rows, Columns] = x [rows, Rows] times the dequantised weight [Rows, Columns].</summary>
    public static void MatMul(float[] x, int rows, in QMatrix w, float[] y)
    {
        if (FakeQuant > 0 && rows > 1 && (FakeOnly == null || w.Name.Contains(FakeOnly)))
        {
            x = (float[])x.Clone();
            for (var r = 0; r < rows; r++)
            {
                for (var b0 = 0; b0 < w.Rows; b0 += FakeQuant)
                {
                    var max = 0f;
                    for (var i = b0; i < b0 + FakeQuant; i++)
                    {
                        max = MathF.Max(max, MathF.Abs(x[r * w.Rows + i]));
                    }

                    var d = max / 127f;
                    for (var i = b0; i < b0 + FakeQuant; i++)
                    {
                        x[r * w.Rows + i] = d == 0 ? 0 : MathF.Round(x[r * w.Rows + i] / d) * d;
                    }
                }
            }
        }

        var acc = new float[w.Columns];
        var data = w.Data;
        for (var r = 0; r < rows; r++)
        {
            Array.Clear(acc);
            for (var k = 0; k < w.Rows; k++)
            {
                var xk = x[r * w.Rows + k];
                var row = data.Slice(k * w.Columns, w.Columns);
                for (var n = 0; n < w.Columns; n++)
                {
                    acc[n] += xk * ((row[n] - w.ZeroPoint) * w.Scale);
                }
            }

            Array.Copy(acc, 0, y, r * w.Columns, w.Columns);
        }
    }

    /// <summary>com.microsoft RotaryEmbedding, interleaved = 0: the two halves of the head rotate as pairs.</summary>
    private static void Rope(float[] x, int at, int pos, Layer l)
    {
        var cosRow = l.Cos.Data.Slice(pos * HalfDim, HalfDim);
        var sinRow = l.Sin.Data.Slice(pos * HalfDim, HalfDim);
        for (var i = 0; i < HalfDim; i++)
        {
            var cos = (cosRow[i] - l.Cos.ZeroPoint) * l.Cos.Scale;
            var sin = (sinRow[i] - l.Sin.ZeroPoint) * l.Sin.Scale;
            var a = x[at + i];
            var b = x[at + i + HalfDim];
            x[at + i] = a * cos - b * sin;
            x[at + i + HalfDim] = b * cos + a * sin;
        }
    }

    public static float GeluTanh(float x)
    {
        const float alpha = 0.7978845608028654f; // sqrt(2 / pi)
        const float gamma = 0.044715f;
        return 0.5f * x * (1f + MathF.Tanh(alpha * (x + gamma * x * x * x)));
    }
}
