using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;

namespace GemmaCpu.Threads;

/// imports
internal static partial class Topology
{
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GetLogicalProcessorInformationEx(int relation, byte[]? buffer, ref uint length);

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentThread();

    [LibraryImport("kernel32.dll")]
    private static partial nuint SetThreadAffinityMask(nint thread, nuint mask);
}

/// <summary>Physical cores and L3 domains from GetLogicalProcessorInformationEx, and thread pinning.</summary>
internal static partial class Topology
{
    private const int RelationProcessorCore = 0;
    private const int RelationCache = 2;

    /// <summary>One affinity mask per physical core, in the order Windows lists them.</summary>
    public static List<ulong> Cores() => Masks(RelationProcessorCore, 0);

    /// <summary>One mask per L3 cache (a Zen 3 CCD).</summary>
    public static List<ulong> L3() => Masks(RelationCache, 3);

    private static List<ulong> Masks(int relation, int level)
    {
        uint length = 0;
        GetLogicalProcessorInformationEx(relation, null, ref length);
        var buffer = new byte[length];
        if (!GetLogicalProcessorInformationEx(relation, buffer, ref length))
        {
            throw new InvalidOperationException("GetLogicalProcessorInformationEx failed");
        }

        var masks = new List<ulong>();
        for (var at = 0; at < length; )
        {
            var item = buffer.AsSpan(at);
            var sizeField = item[4..];
            var size = BinaryPrimitives.ReadInt32LittleEndian(sizeField);
            if (relation == RelationProcessorCore)
            {
                // PROCESSOR_RELATIONSHIP: Flags, EfficiencyClass, Reserved[20], GroupCount, GroupMask[] at +24.
                var groupMask = item[(8 + 24)..];
                var mask = BinaryPrimitives.ReadUInt64LittleEndian(groupMask);
                masks.Add(mask);
            }
            else if (item[8] == level)
            {
                // CACHE_RELATIONSHIP: Level, Associativity, LineSize, CacheSize, Type, Reserved[18], GroupCount, GroupMask at +32.
                var groupMask = item[(8 + 32)..];
                var mask = BinaryPrimitives.ReadUInt64LittleEndian(groupMask);
                masks.Add(mask);
            }

            at += size;
        }

        return masks;
    }

    /// <summary>
    ///     The logical processor to pin each of n workers to: one per physical core, first filling one L3 domain
    ///     ("compact") or alternating between domains ("spread").
    /// </summary>
    public static int[] Plan(int n, string mode)
    {
        var cores = Cores();
        var l3 = L3();
        var byDomain = l3.Select(d => cores.Where(c => (c & d) != 0).Select(BitOperations.TrailingZeroCount).ToList()).ToList();
        var order = new List<int>();
        if (mode == "spread")
        {
            for (var i = 0; order.Count < cores.Count; i++)
            {
                foreach (var d in byDomain.Where(d => i < d.Count))
                {
                    order.Add(d[i]);
                }
            }
        }
        else if (mode == "compact1")
        {
            // The last L3 domain first: Windows puts more of its own background work on the first cores.
            var lastDomainFirst = Enumerable.Reverse(byDomain).SelectMany(d => d);
            order.AddRange(lastDomainFirst);
        }
        else
        {
            var firstDomainFirst = byDomain.SelectMany(d => d);
            order.AddRange(firstDomainFirst);
        }

        return order.Take(n).ToArray();
    }

    /// <summary>Pins the calling thread to one logical processor; returns its previous affinity mask, 0 on failure.</summary>
    public static nuint Pin(int logical)
    {
        var thread = GetCurrentThread();
        var mask = (nuint)(1UL << logical);
        return SetThreadAffinityMask(thread, mask);
    }

    public static void Restore(nuint mask)
    {
        var thread = GetCurrentThread();
        SetThreadAffinityMask(thread, mask);
    }
}
