using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using GemmaCpu;

namespace GemmaCpuCheck;

/// <summary>
///     The engine's guards, without ONNX Runtime: graphs it must refuse (written with a copy of the weights to a
///     scratch directory, never next to the real model), input bounds, disposal and the caller's affinity.
/// </summary>
internal static partial class SelfTest
{
    private const int Threads = 4;
    private static int _failed;

    public static int Run(string dir)
    {
        Directory.CreateDirectory(dir);
        Graphs(dir);
        Engine();
        Console.WriteLine(_failed == 0 ? "selftest: PASS" : $"selftest: FAIL ({_failed} failed)");
        return _failed == 0 ? 0 : 1;
    }

    private static void Graphs(string dir)
    {
        var model = File.ReadAllBytes(Inputs.OnnxPath);
        var g = OnnxGraph.Read(Inputs.OnnxPath);
        var external = g.Initializers.Values.Where(t => t.Location != null).ToList();
        var weights = Path.Combine(dir, external[0].Location!);
        File.Copy(Path.Combine(Inputs.ModelDir, external[0].Location!), weights, true);
        var last = external.MaxBy(t => t.Offset)!.Name;

        var sub = Write(dir, "sub.onnx", NodeEdit(model, "/model/layers.0/Add_1", f => f.Number == 4 ? "Sub"u8.ToArray() : null));
        var scale = Write(
            dir,
            "scale.onnx",
            NodeEdit(model, "/model/layers.0/attn/MultiHeadAttention", f =>
                f.Number == 5 && Proto.Name(f.Bytes) == "scale" ? Edit(f.Bytes, a => a.Number == 2 ? BitConverter.GetBytes(0.5f) : null) : null
            )
        );
        var negative = Write(dir, "negative.onnx", OffsetEdit(model, last, "-1"));
        var overflow = Write(dir, "overflow.onnx", OffsetEdit(model, last, (long.MaxValue - 1).ToString()));

        Throws<InvalidDataException>("layer 0 residual Add -> Sub is refused", () => GemmaCpuEngine.Open(sub, Threads).Dispose());
        Throws<InvalidDataException>("layer 0 attention scale 0.5 is refused", () => GemmaCpuEngine.Open(scale, Threads).Dispose());
        Throws<InvalidDataException>($"offset -1 on {last} is refused", () => GemmaCpuEngine.Open(negative, Threads).Dispose());
        Throws<InvalidDataException>($"offset {long.MaxValue - 1} on {last} is refused", () => GemmaCpuEngine.Open(overflow, Threads).Dispose());

        for (var i = 0; i < 8; i++)
        {
            try
            {
                GemmaCpuEngine.Open(sub, Threads).Dispose();
            }
            catch (InvalidDataException) { }
        }

        try
        {
            File.Delete(weights);
            Check("the weights copy can be deleted after 8 refused opens", !File.Exists(weights));
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            Check("the weights copy can be deleted after 8 refused opens", false, e.Message);
        }
    }

    private static void Engine()
    {
        var e = GemmaCpuEngine.Open(Inputs.OnnxPath, Threads);
        var ids = Inputs.RandomIds(23);

        if (OperatingSystem.IsWindows())
        {
            var before = AffinityMask();
            e.Embed(ids);
            var after = AffinityMask();
            Check("the caller's affinity mask is restored after Embed", before == after, $"before {before:X}, after {after:X}");
        }

        var expected = e.Embed(ids);
        Throws<ArgumentOutOfRangeException>("id -1", () => e.Embed([2, -1, 5]));
        Throws<ArgumentOutOfRangeException>($"id {GemmaModel.Vocab}", () => e.Embed([2, GemmaModel.Vocab, 5]));
        Throws<ArgumentOutOfRangeException>("length 0", () => e.Embed([]));
        Throws<ArgumentOutOfRangeException>($"length {GemmaModel.MaxPositions + 1}", () => e.Embed(new int[GemmaModel.MaxPositions + 1]));
        var again = e.Embed(ids);
        Check("a valid Embed after the refused ones is bitwise unchanged", MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(again.AsSpan())));

        e.Dispose();
        e.Dispose();
        Check("Dispose twice", true);
        Throws<ObjectDisposedException>("Embed after Dispose", () => e.Embed(ids));
    }

    private static string Write(string dir, string name, byte[] model)
    {
        var path = Path.Combine(dir, name);
        File.WriteAllBytes(path, model);
        return path;
    }

    private static byte[] NodeEdit(byte[] model, string node, Func<ProtoField, byte[]?> edit)
    {
        return Edit(model, m => m.Number == 7 ? Edit(m.Bytes, f => f.Number == 1 && OnnxNode.Parse(f.Bytes).Name == node ? Edit(f.Bytes, edit) : null) : null);
    }

    private static byte[] OffsetEdit(byte[] model, string tensor, string offset)
    {
        return Edit(model, m =>
            m.Number == 7
                ? Edit(m.Bytes, f =>
                    f.Number == 5 && OnnxTensor.Parse(f.Bytes).Name == tensor
                        ? Edit(f.Bytes, t =>
                            t.Number == 13 && Proto.Name(t.Bytes) == "offset" ? Edit(t.Bytes, e => e.Number == 2 ? Encoding.UTF8.GetBytes(offset) : null) : null
                        )
                        : null
                )
                : null
        );
    }

    /// <summary>The message re-encoded, with each field's payload replaced where edit returns one.</summary>
    private static byte[] Edit(ReadOnlyMemory<byte> message, Func<ProtoField, byte[]?> edit)
    {
        var o = new MemoryStream();
        foreach (var f in Proto.Fields(message))
        {
            var payload = edit(f);
            Varint(o, (ulong)((f.Number << 3) | f.WireType));
            switch (f.WireType)
            {
                case 0:
                    Varint(o, f.Value);
                    break;
                case 1:
                    o.Write(BitConverter.GetBytes(f.Value));
                    break;
                case 5:
                    o.Write(payload ?? BitConverter.GetBytes((uint)f.Value));
                    break;
                case 2:
                    var bytes = payload ?? f.Bytes.ToArray();
                    Varint(o, (ulong)bytes.Length);
                    o.Write(bytes);
                    break;
            }
        }

        return o.ToArray();
    }

    private static void Varint(Stream o, ulong v)
    {
        for (; v >= 0x80; v >>= 7)
        {
            o.WriteByte((byte)(v | 0x80));
        }

        o.WriteByte((byte)v);
    }

    private static void Check(string name, bool ok, string detail = "")
    {
        Console.WriteLine($"  {(ok ? "PASS" : "FAIL")} {name}{(detail.Length > 0 ? ": " + detail : "")}");
        _failed += ok ? 0 : 1;
    }

    private static void Throws<T>(string name, Action action)
        where T : Exception
    {
        try
        {
            action();
            Check(name, false, "no exception");
        }
        catch (Exception e)
        {
            Check(name, e.GetType() == typeof(T), $"{e.GetType().Name}: {e.Message}");
        }
    }

    /// <summary>The calling thread's affinity mask: set to the process mask, which returns the old one, then put back.</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("windows")]
    private static ulong AffinityMask()
    {
        var thread = GetCurrentThread();
        var old = SetThreadAffinityMask(thread, (nuint)(nint)Process.GetCurrentProcess().ProcessorAffinity);
        SetThreadAffinityMask(thread, old);
        return old;
    }

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentThread();

    [LibraryImport("kernel32.dll")]
    private static partial nuint SetThreadAffinityMask(nint thread, nuint mask);
}
