using System.Numerics.Tensors;

namespace GemmaCpu;

/// <summary>
///     The element-wise steps written with System.Numerics.Tensors.TensorPrimitives (MIT, .NET 10), as the
///     alternative to the hand loops in FusedEngine. GEMMA_TP=1 makes the engine use these.
/// </summary>
internal static unsafe class Tp
{
    /// <summary>GEMMA_TP: "all" = every step below; "0" = hand loops only; default "best" = only where it measured faster.</summary>
    public static readonly string Mode = Environment.GetEnvironmentVariable("GEMMA_TP") ?? "best";

    public static readonly bool On = Mode == "all";

    /// <summary>Softmax, row sums and Gelu: the steps TensorPrimitives did faster than the hand loops.</summary>
    public static readonly bool Best = Mode is "all" or "best";

    /// <summary>y = x * invRms(x) * w; returns the sum of y.</summary>
    public static float Norm(float* x, float* y, float* w, int dim, float eps)
    {
        var xs = new ReadOnlySpan<float>(x, dim);
        var ys = new Span<float>(y, dim);
        var inv = 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(xs) / dim + eps);
        TensorPrimitives.Multiply(xs, new ReadOnlySpan<float>(w, dim), ys);
        TensorPrimitives.Multiply(ys, inv, ys);
        return TensorPrimitives.Sum(ys);
    }

    /// <summary>h += d * invRms(d) * w, with tmp as scratch.</summary>
    public static void Residual(float* h, float* d, float* w, float* tmp, int dim, float eps)
    {
        var ds = new ReadOnlySpan<float>(d, dim);
        var ts = new Span<float>(tmp, dim);
        var hs = new Span<float>(h, dim);
        var inv = 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(ds) / dim + eps);
        TensorPrimitives.Multiply(ds, new ReadOnlySpan<float>(w, dim), ts);
        TensorPrimitives.MultiplyAdd(ts, inv, hs, hs);
    }

    /// <summary>
    ///     TensorPrimitives.SoftMax in .NET 10 does not subtract the maximum (scores of 150-250 gave NaN), so the
    ///     maximum is subtracted first.
    /// </summary>
    public static void Softmax(float* x, int n)
    {
        var s = new Span<float>(x, n);
        TensorPrimitives.Subtract(s, TensorPrimitives.Max(s), s);
        TensorPrimitives.SoftMax(s, s);
    }

    public static float Sum(float* x, int n) => TensorPrimitives.Sum(new ReadOnlySpan<float>(x, n));

    /// <summary>c = GeluTanh(gate) * c for n values: x * sigmoid(2 sqrt(2/pi) (x + 0.044715 x^3)).</summary>
    public static void GeluMul(float* gate, float* c, float* tmp, int n)
    {
        var g = new ReadOnlySpan<float>(gate, n);
        var t = new Span<float>(tmp, n);
        var cs = new Span<float>(c, n);
        TensorPrimitives.Multiply(g, g, t);                       // x^2
        TensorPrimitives.Multiply(t, 0.044715f, t);               // (no span * scalar + scalar overload)
        TensorPrimitives.Add(t, 1f, t);                           // 1 + 0.044715 x^2
        TensorPrimitives.Multiply(t, g, t);                       // x + 0.044715 x^3
        TensorPrimitives.Multiply(t, 2f * 0.7978845608028654f, t);
        TensorPrimitives.Sigmoid(t, t);
        TensorPrimitives.Multiply(t, g, t);
        TensorPrimitives.Multiply(t, cs, cs);
    }

    /// <summary>
    ///     c[r, 0..16) = GeluTanh(gate[r]) * c[r] for one tile: the sigmoid argument for the whole tile is built by
    ///     hand in tmp (contiguous), then one TensorPrimitives.Sigmoid call covers rows * 16 values.
    /// </summary>
    public static void GeluMulTile(float* gate, float* c, int ldc, int rows, float* tmp)
    {
        var k = System.Runtime.Intrinsics.Vector256.Create(2f * 0.7978845608028654f);
        var g3 = System.Runtime.Intrinsics.Vector256.Create(0.044715f);
        var n = rows * 16;
        for (var i = 0; i < n; i += 8)
        {
            var x = System.Runtime.Intrinsics.X86.Avx.LoadVector256(gate + i);
            System.Runtime.Intrinsics.X86.Avx.Store(tmp + i, k * System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(g3 * x * x, x, x));
        }

        TensorPrimitives.Sigmoid(new ReadOnlySpan<float>(tmp, n), new Span<float>(tmp, n));
        for (var r = 0; r < rows; r++)
        {
            for (var i = 0; i < 16; i += 8)
            {
                var x = System.Runtime.Intrinsics.X86.Avx.LoadVector256(gate + r * 16 + i);
                var s = System.Runtime.Intrinsics.X86.Avx.LoadVector256(tmp + r * 16 + i);
                var y = c + r * ldc + i;
                System.Runtime.Intrinsics.X86.Avx.Store(y, x * s * System.Runtime.Intrinsics.X86.Avx.LoadVector256(y));
            }
        }
    }

    /// <summary>Token row: float(q) * mul + add, through ConvertChecked, Multiply and Add.</summary>
    public static void EmbedRow(sbyte* row, float* h, int dim, float mul, float add)
    {
        var hs = new Span<float>(h, dim);
        TensorPrimitives.ConvertChecked<sbyte, float>(new ReadOnlySpan<sbyte>(row, dim), hs);
        TensorPrimitives.Multiply(hs, mul, hs);
        TensorPrimitives.Add(hs, add, hs);
    }

    /// <summary>x / sqrt(sum x^2 + eps), into a new array.</summary>
    public static float[] L2(float* x, int dim, float eps)
    {
        var xs = new ReadOnlySpan<float>(x, dim);
        var result = new float[dim];
        TensorPrimitives.Multiply(xs, 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(xs) + eps), result);
        return result;
    }
}
