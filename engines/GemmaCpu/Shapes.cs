using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace GemmaCpu;

/// <summary>A matrix shape as a type: K and the row stride become constants in the code the JIT generates.</summary>
internal interface IShape
{
    static abstract int K { get; }
    static abstract int Ldb { get; }
}

internal struct K768N768 : IShape
{
    public static int K => 768;
    public static int Ldb => 768;
}

internal struct K768N256 : IShape
{
    public static int K => 768;
    public static int Ldb => 256;
}

internal struct K768N1152 : IShape
{
    public static int K => 768;
    public static int Ldb => 1152;
}

internal struct K1152N768 : IShape
{
    public static int K => 1152;
    public static int Ldb => 768;
}

/// <summary>
///     Milestone 5: the int8-weight tile kernel with K and the row stride of B known to the JIT. The loop bound,
///     the pointer step and the prefetch distance become immediates; the A rows still come in as pointers.
/// </summary>
internal static unsafe class ShapedKernels
{
    [MethodImpl(Hot.Options)]
    public static void Tile<TR, TS, TE>(float* a, int lda, byte* b, float* c, int ldc, Epilogue* e)
        where TR : struct, IRows
        where TS : struct, IShape
        where TE : struct, IEpilogue
    {
        var c00 = Vector256<float>.Zero;
        var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero;
        var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero;
        var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero;
        var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero;
        var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero;
        var c51 = Vector256<float>.Zero;
        var a0 = a;
        var a1 = a + lda;
        var a2 = a + 2 * lda;
        var a3 = a + 3 * lda;
        var a4 = a + 4 * lda;
        var a5 = a + 5 * lda;
        for (var i = 0; i < TS.K; i++)
        {
            var b0 = Int8Panel.Lo(b);
            var b1 = Int8Panel.Hi(b);
            b += TS.Ldb;
            var x = Vector256.Create(a0[i]);
            c00 = Fma.MultiplyAdd(x, b0, c00);
            c01 = Fma.MultiplyAdd(x, b1, c01);
            if (TR.N > 1)
            {
                x = Vector256.Create(a1[i]);
                c10 = Fma.MultiplyAdd(x, b0, c10);
                c11 = Fma.MultiplyAdd(x, b1, c11);
            }
            if (TR.N > 2)
            {
                x = Vector256.Create(a2[i]);
                c20 = Fma.MultiplyAdd(x, b0, c20);
                c21 = Fma.MultiplyAdd(x, b1, c21);
            }
            if (TR.N > 3)
            {
                x = Vector256.Create(a3[i]);
                c30 = Fma.MultiplyAdd(x, b0, c30);
                c31 = Fma.MultiplyAdd(x, b1, c31);
            }
            if (TR.N > 4)
            {
                x = Vector256.Create(a4[i]);
                c40 = Fma.MultiplyAdd(x, b0, c40);
                c41 = Fma.MultiplyAdd(x, b1, c41);
            }
            if (TR.N > 5)
            {
                x = Vector256.Create(a5[i]);
                c50 = Fma.MultiplyAdd(x, b0, c50);
                c51 = Fma.MultiplyAdd(x, b1, c51);
            }
        }

        TE.Store(e, c, 0, c00, c01);
        if (TR.N > 1)
        {
            TE.Store(e, c + ldc, 1, c10, c11);
        }
        if (TR.N > 2)
        {
            TE.Store(e, c + 2 * ldc, 2, c20, c21);
        }
        if (TR.N > 3)
        {
            TE.Store(e, c + 3 * ldc, 3, c30, c31);
        }
        if (TR.N > 4)
        {
            TE.Store(e, c + 4 * ldc, 4, c40, c41);
        }
        if (TR.N > 5)
        {
            TE.Store(e, c + 5 * ldc, 5, c50, c51);
        }
    }
}

/// <summary>
///     The same shape as static readonly fields read from the environment, so the C# compiler cannot fold them:
///     only the JIT can, and only when the class is initialised before it compiles the kernel.
/// </summary>
internal static class Dims
{
    public static readonly int K = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_DIM_K"), out var k) ? k : 768;
    public static readonly int Ldb = int.TryParse(Environment.GetEnvironmentVariable("GEMMA_DIM_LDB"), out var n) ? n : 1152;
}

internal static unsafe class StaticShapeKernels
{
    [MethodImpl(Hot.Options)]
    public static void Tile<TR, TE>(float* a, int lda, byte* b, float* c, int ldc, Epilogue* e)
        where TR : struct, IRows
        where TE : struct, IEpilogue
    {
        var c00 = Vector256<float>.Zero;
        var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero;
        var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero;
        var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero;
        var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero;
        var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero;
        var c51 = Vector256<float>.Zero;
        var a0 = a;
        var a1 = a + lda;
        var a2 = a + 2 * lda;
        var a3 = a + 3 * lda;
        var a4 = a + 4 * lda;
        var a5 = a + 5 * lda;
        for (var i = 0; i < Dims.K; i++)
        {
            var b0 = Int8Panel.Lo(b);
            var b1 = Int8Panel.Hi(b);
            b += Dims.Ldb;
            var x = Vector256.Create(a0[i]);
            c00 = Fma.MultiplyAdd(x, b0, c00);
            c01 = Fma.MultiplyAdd(x, b1, c01);
            if (TR.N > 1)
            {
                x = Vector256.Create(a1[i]);
                c10 = Fma.MultiplyAdd(x, b0, c10);
                c11 = Fma.MultiplyAdd(x, b1, c11);
            }
            if (TR.N > 2)
            {
                x = Vector256.Create(a2[i]);
                c20 = Fma.MultiplyAdd(x, b0, c20);
                c21 = Fma.MultiplyAdd(x, b1, c21);
            }
            if (TR.N > 3)
            {
                x = Vector256.Create(a3[i]);
                c30 = Fma.MultiplyAdd(x, b0, c30);
                c31 = Fma.MultiplyAdd(x, b1, c31);
            }
            if (TR.N > 4)
            {
                x = Vector256.Create(a4[i]);
                c40 = Fma.MultiplyAdd(x, b0, c40);
                c41 = Fma.MultiplyAdd(x, b1, c41);
            }
            if (TR.N > 5)
            {
                x = Vector256.Create(a5[i]);
                c50 = Fma.MultiplyAdd(x, b0, c50);
                c51 = Fma.MultiplyAdd(x, b1, c51);
            }
        }

        TE.Store(e, c, 0, c00, c01);
        if (TR.N > 1)
        {
            TE.Store(e, c + ldc, 1, c10, c11);
        }
        if (TR.N > 2)
        {
            TE.Store(e, c + 2 * ldc, 2, c20, c21);
        }
        if (TR.N > 3)
        {
            TE.Store(e, c + 3 * ldc, 3, c30, c31);
        }
        if (TR.N > 4)
        {
            TE.Store(e, c + 4 * ldc, 4, c40, c41);
        }
        if (TR.N > 5)
        {
            TE.Store(e, c + 5 * ldc, 5, c50, c51);
        }
    }
}
