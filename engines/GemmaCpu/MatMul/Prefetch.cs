using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace GemmaCpu.MatMul;

/// <summary>Cache hints for the mapped weights.</summary>
internal static unsafe class Prefetch
{
    // Sse.Prefetch0/1 take only a pointer. Every ref passed here points into the mapped weights, which never move.
    // Without it (no kernel prefetch, or no lookahead) a pass measured -21% to +9% p50, inside the noise; rerun pending.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ToL1(ref byte line) => Sse.Prefetch0(Unsafe.AsPointer(ref line));

    /// <summary>Every 64-byte line that holds part of bytes, into L2.</summary>
    public static void ToL2(ReadOnlySpan<sbyte> bytes)
    {
        var start = (byte*)Unsafe.AsPointer(ref Unsafe.As<sbyte, byte>(ref MemoryMarshal.GetReference(bytes)));
        var end = start + bytes.Length;
        for (var line = (byte*)((nint)start & ~63); line < end; line += 64)
        {
            Sse.Prefetch1(line);
        }
    }
}
