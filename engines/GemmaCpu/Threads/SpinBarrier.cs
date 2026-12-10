using System.Runtime.InteropServices;

namespace GemmaCpu.Threads;

/// <summary>
///     A spin barrier for the workers of one region; the three fields sit on separate cache lines.
///     System.Threading.Barrier measured -13.6% to +13.6% p50 against it on a loaded machine, inside the noise; rerun pending.
/// </summary>
[StructLayout(LayoutKind.Explicit, Size = 256)]
internal sealed class SpinBarrier
{
    [FieldOffset(64)]
    private int _arrived;

    [FieldOffset(128)]
    private int _generation;

    [FieldOffset(192)]
    private readonly int _count;

    public SpinBarrier(int count)
    {
        _count = count;
    }

    public void Wait()
    {
        var generation = Volatile.Read(ref _generation);
        if (Interlocked.Increment(ref _arrived) == _count)
        {
            _arrived = 0;
            Volatile.Write(ref _generation, generation + 1);
            return;
        }

        while (Volatile.Read(ref _generation) == generation)
        {
            Thread.SpinWait(1);
        }
    }
}
