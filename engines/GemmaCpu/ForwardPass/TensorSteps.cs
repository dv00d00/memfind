using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace GemmaCpu.ForwardPass;

/// <summary>The element-wise steps written with System.Numerics.Tensors.TensorPrimitives (MIT, .NET 10).</summary>
internal static class TensorSteps
{
    /// <summary>
    ///     TensorPrimitives.SoftMax in .NET 10 does not subtract the maximum (scores of 150-250 gave NaN), so the
    ///     maximum is subtracted first.
    /// </summary>
    public static void Softmax(Span<float> scores)
    {
        TensorPrimitives.Subtract(scores, TensorPrimitives.Max(scores), scores);
        TensorPrimitives.SoftMax(scores, scores);
    }

    public static float Sum(ReadOnlySpan<float> values) => TensorPrimitives.Sum(values);

    /// <summary>
    ///     up[r, 0..16) = GeluTanh(gate[r]) * up[r] for one tile: the sigmoid argument for the whole tile is built by
    ///     hand in scratch (contiguous), then one TensorPrimitives.Sigmoid call covers rows * 16 values.
    /// </summary>
    public static void GeluMulTile(ReadOnlySpan<float> gate, Span<float> up, int upStride, int rows, Span<float> scratch)
    {
        var count = rows * 16;
        scratch = scratch[..count];
        gate = gate[..count];
        ref var gateStart = ref MemoryMarshal.GetReference(gate);
        ref var scratchStart = ref MemoryMarshal.GetReference(scratch);
        var twiceAlpha = Vector256.Create(2f * 0.7978845608028654f);
        var gamma = Vector256.Create(0.044715f);
        for (var i = 0; i < count; i += 8)
        {
            var gateValue = Vector256.LoadUnsafe(ref gateStart, (nuint)i);
            Vector256.StoreUnsafe(twiceAlpha * System.Runtime.Intrinsics.X86.Fma.MultiplyAdd(gamma * gateValue * gateValue, gateValue, gateValue), ref scratchStart, (nuint)i);
        }

        TensorPrimitives.Sigmoid(scratch, scratch);
        for (var r = 0; r < rows; r++)
        {
            var upRow = up.Slice(r * upStride, 16);
            ref var upStart = ref MemoryMarshal.GetReference(upRow);
            for (var i = 0; i < 16; i += 8)
            {
                var gateValue = Vector256.LoadUnsafe(ref gateStart, (nuint)(r * 16 + i));
                var sigmoid = Vector256.LoadUnsafe(ref scratchStart, (nuint)(r * 16 + i));
                Vector256.StoreUnsafe(gateValue * sigmoid * Vector256.LoadUnsafe(ref upStart, (nuint)i), ref upStart, (nuint)i);
            }
        }
    }

    /// <summary>row / sqrt(sum row^2 + epsilon), into a new array.</summary>
    public static float[] L2(ReadOnlySpan<float> row, float epsilon)
    {
        var result = new float[row.Length];
        TensorPrimitives.Multiply(row, 1f / MathF.Sqrt(TensorPrimitives.SumOfSquares(row) + epsilon), result);
        return result;
    }
}
