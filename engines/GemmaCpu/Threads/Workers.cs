using System.Diagnostics;

namespace GemmaCpu.Threads;

/// <summary>
///     A fork-join pool for one caller. Workers spin on a generation counter so a parallel region starts in well
///     under a microsecond; after SpinMilliseconds without work each one blocks on its own semaphore.
///     The work is a delegate the caller creates once, so a region allocates nothing.
///     ThreadPool work items in its place measured +31% to +65% p50 on a full pass (4 and 8 threads), above the noise.
/// </summary>
internal sealed class Workers : IDisposable
{
    public const double SpinMilliseconds = 2;
    private readonly int _count;
    private readonly Thread[] _threads;
    private readonly SemaphoreSlim[] _wake;
    private readonly int[] _asleep;
    private int _generation;
    private int _pending;
    private Action<int>? _work;
    private volatile bool _stop;
    private readonly int _cpu0;
    private bool _disposed;

    public static readonly string PinMode = Environment.GetEnvironmentVariable("GEMMA_PIN") ?? "compact";

    public Workers(int count)
    {
        _count = count;
        var cpus = PinMode == "none" || !OperatingSystem.IsWindows() ? null : Topology.Plan(count, PinMode);
        if (cpus != null && cpus.Length < count)
        {
            // More workers than physical cores: run unpinned.
            cpus = null;
        }

        _cpu0 = cpus?[0] ?? -1;

        _threads = new Thread[count - 1];
        _wake = new SemaphoreSlim[count];
        _asleep = new int[count * 16];
        for (var i = 1; i < count; i++)
        {
            var index = i;
            _wake[i] = new SemaphoreSlim(0);
            _threads[i - 1] = new Thread(() =>
            {
                if (cpus != null)
                {
                    Topology.Pin(cpus[index]);
                }

                Loop(index);
            })
            {
                IsBackground = true,
                Name = $"gemma-{i}",
            };
            _threads[i - 1].Start();
        }
    }

    public int Count => _count;

    /// <summary>
    ///     Pins the caller, which runs worker 0's share, for one forward pass; returns its previous affinity mask
    ///     for <see cref="RestoreCaller" />, or 0 when the workers run unpinned.
    /// </summary>
    public nuint PinCaller()
    {
        // In memfind's host the caller is whichever pipe thread got the query, and it goes on to other work.
        return _cpu0 >= 0 ? Topology.Pin(_cpu0) : 0;
    }

    public static void RestoreCaller(nuint mask)
    {
        if (mask != 0)
        {
            Topology.Restore(mask);
        }
    }

    /// <summary>Runs work(i) for i in [0, Count) and returns when all are done. The caller runs i = 0.</summary>
    public void Run(Action<int> work)
    {
        if (_count == 1)
        {
            work(0);
            return;
        }

        _work = work;
        Volatile.Write(ref _pending, _count - 1);
        Interlocked.Increment(ref _generation);
        for (var i = 1; i < _count; i++)
        {
            if (Interlocked.CompareExchange(ref _asleep[i * 16], 0, 1) == 1)
            {
                _wake[i].Release();
            }
        }

        work(0);
        while (Volatile.Read(ref _pending) != 0)
        {
            Thread.SpinWait(1);
        }
    }

    private void Loop(int index)
    {
        var seen = 0;
        var spinTicks = (long)(SpinMilliseconds * Stopwatch.Frequency / 1000);
        while (true)
        {
            var start = Stopwatch.GetTimestamp();
            var spins = 0;
            while (Volatile.Read(ref _generation) == seen)
            {
                Thread.SpinWait(1);
                if ((++spins & 255) == 0 && Stopwatch.GetTimestamp() - start > spinTicks)
                {
                    Volatile.Write(ref _asleep[index * 16], 1);
                    if (Volatile.Read(ref _generation) != seen && Interlocked.CompareExchange(ref _asleep[index * 16], 0, 1) == 1)
                    {
                        break; // work arrived before anyone saw us asleep
                    }

                    _wake[index].Wait(); // either the caller released us, or it won the exchange and will
                    start = Stopwatch.GetTimestamp();
                }
            }

            if (_stop)
            {
                return;
            }

            seen = Volatile.Read(ref _generation);
            _work!(index);
            Interlocked.Decrement(ref _pending);
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _stop = true;
        Interlocked.Increment(ref _generation);
        for (var i = 1; i < _count; i++)
        {
            if (Interlocked.CompareExchange(ref _asleep[i * 16], 0, 1) == 1)
            {
                _wake[i].Release();
            }
        }

        foreach (var t in _threads)
        {
            t.Join();
        }
    }

    /// <summary>The share [from, to) of units that worker of count takes.</summary>
    public static (int From, int To) Split(int units, int worker, int count)
    {
        var baseShare = units / count;
        var extra = units % count;
        var from = worker * baseShare + Math.Min(worker, extra);
        return (from, from + baseShare + (worker < extra ? 1 : 0));
    }
}
