using System.Text;

namespace GemmaCpu;

/// <summary>A minimal reader for the parts of an ONNX ModelProto the engine needs: nodes and initializers.</summary>
internal sealed class OnnxGraph
{
    public readonly List<OnnxNode> Nodes = [];
    public readonly Dictionary<string, OnnxTensor> Initializers = [];
    public readonly Dictionary<string, OnnxNode> Producers = [];
    public readonly List<string> Inputs = [];
    public readonly List<string> Outputs = [];

    public static OnnxGraph Read(string path)
    {
        var model = File.ReadAllBytes(path);
        var g = new OnnxGraph();
        var graph = default(ReadOnlyMemory<byte>);
        foreach (var f in Proto.Fields(model))
        {
            if (f.Number == 7)
            {
                graph = f.Bytes;
            }
        }

        foreach (var f in Proto.Fields(graph))
        {
            switch (f.Number)
            {
                case 1:
                    var node = OnnxNode.Parse(f.Bytes);
                    g.Nodes.Add(node);
                    foreach (var o in node.Outputs)
                    {
                        g.Producers[o] = node;
                    }

                    break;
                case 5:
                    var t = OnnxTensor.Parse(f.Bytes);
                    g.Initializers[t.Name] = t;
                    break;
                case 11:
                    g.Inputs.Add(Proto.Name(f.Bytes));
                    break;
                case 12:
                    g.Outputs.Add(Proto.Name(f.Bytes));
                    break;
            }
        }

        return g;
    }

    public OnnxNode Node(string name)
    {
        return Nodes.Single(n => n.Name == name);
    }
}

internal sealed class OnnxNode
{
    public string Name = "";
    public string Op = "";
    public string Domain = "";
    public readonly List<string> Inputs = [];
    public readonly List<string> Outputs = [];
    public readonly Dictionary<string, object> Attributes = [];

    public static OnnxNode Parse(ReadOnlyMemory<byte> buf)
    {
        var n = new OnnxNode();
        foreach (var f in Proto.Fields(buf))
        {
            switch (f.Number)
            {
                case 1:
                    n.Inputs.Add(f.String);
                    break;
                case 2:
                    n.Outputs.Add(f.String);
                    break;
                case 3:
                    n.Name = f.String;
                    break;
                case 4:
                    n.Op = f.String;
                    break;
                case 7:
                    n.Domain = f.String;
                    break;
                case 5:
                    string name = "";
                    object? value = null;
                    foreach (var a in Proto.Fields(f.Bytes))
                    {
                        switch (a.Number)
                        {
                            case 1:
                                name = a.String;
                                break;
                            case 2:
                                value = BitConverter.Int32BitsToSingle((int)a.Value);
                                break;
                            case 3:
                                value = (long)a.Value;
                                break;
                            case 4:
                                value = a.String;
                                break;
                        }
                    }

                    n.Attributes[name] = value ?? "";
                    break;
            }
        }

        return n;
    }

    public float FloatAttr(string name) => (float)Attributes[name];

    public long IntAttr(string name) => (long)Attributes[name];

    public string StringAttr(string name) => (string)Attributes[name];

    public override string ToString() => $"{Op} {Name}";
}

internal sealed class OnnxTensor
{
    public string Name = "";
    public int DataType;
    public long[] Dims = [];
    public byte[]? Raw;
    public float[]? FloatData;
    public long[]? Int64Data;
    public string? Location;
    public long Offset;
    public long Length;

    public const int Float = 1,
        Int8 = 3,
        Int64 = 7;

    public long Elements => Dims.Aggregate(1L, (a, b) => a * b);

    public static OnnxTensor Parse(ReadOnlyMemory<byte> buf)
    {
        var t = new OnnxTensor();
        var dims = new List<long>();
        foreach (var f in Proto.Fields(buf))
        {
            switch (f.Number)
            {
                case 1:
                    if (f.WireType == 0)
                    {
                        dims.Add((long)f.Value);
                    }
                    else
                    {
                        dims.AddRange(Proto.PackedVarints(f.Bytes).Select(v => (long)v));
                    }

                    break;
                case 2:
                    t.DataType = (int)f.Value;
                    break;
                case 4:
                    t.FloatData =
                        f.WireType == 5
                            ? [BitConverter.Int32BitsToSingle((int)f.Value)]
                            : System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(f.Bytes.Span).ToArray();
                    break;
                case 7:
                    t.Int64Data = f.WireType == 0 ? [(long)f.Value] : Proto.PackedVarints(f.Bytes).Select(v => (long)v).ToArray();
                    break;
                case 8:
                    t.Name = f.String;
                    break;
                case 9:
                    t.Raw = f.Bytes.ToArray();
                    break;
                case 13:
                    string key = "",
                        value = "";
                    foreach (var e in Proto.Fields(f.Bytes))
                    {
                        if (e.Number == 1)
                        {
                            key = e.String;
                        }
                        else if (e.Number == 2)
                        {
                            value = e.String;
                        }
                    }

                    switch (key)
                    {
                        case "location":
                            t.Location = value;
                            break;
                        case "offset":
                            t.Offset = long.Parse(value);
                            break;
                        case "length":
                            t.Length = long.Parse(value);
                            break;
                    }

                    break;
            }
        }

        t.Dims = dims.ToArray();
        return t;
    }

    /// <summary>The value of a one-element float or int8 tensor stored inside the graph.</summary>
    public float Scalar()
    {
        if (Elements != 1 || Location != null)
        {
            throw new InvalidDataException($"{Name} is not an inline scalar");
        }

        return DataType switch
        {
            Float => FloatData?[0] ?? BitConverter.ToSingle(Raw!, 0),
            Int8 => (sbyte)Raw![0],
            Int64 => Int64Data?[0] ?? BitConverter.ToInt64(Raw!, 0),
            _ => throw new InvalidDataException($"{Name}: type {DataType}"),
        };
    }
}

internal readonly struct ProtoField
{
    public readonly int Number;
    public readonly int WireType;
    public readonly ulong Value;
    public readonly ReadOnlyMemory<byte> Bytes;

    public ProtoField(int number, int wireType, ulong value, ReadOnlyMemory<byte> bytes)
    {
        Number = number;
        WireType = wireType;
        Value = value;
        Bytes = bytes;
    }

    public string String => Encoding.UTF8.GetString(Bytes.Span);
}

internal static class Proto
{
    public static IEnumerable<ProtoField> Fields(ReadOnlyMemory<byte> buf)
    {
        var i = 0;
        while (i < buf.Length)
        {
            var key = Varint(buf.Span, ref i);
            var number = (int)(key >> 3);
            var wire = (int)(key & 7);
            switch (wire)
            {
                case 0:
                    yield return new ProtoField(number, wire, Varint(buf.Span, ref i), default);
                    break;
                case 1:
                    yield return new ProtoField(number, wire, BitConverter.ToUInt64(buf.Span.Slice(i, 8)), default);
                    i += 8;
                    break;
                case 2:
                    var n = (int)Varint(buf.Span, ref i);
                    yield return new ProtoField(number, wire, 0, buf.Slice(i, n));
                    i += n;
                    break;
                case 5:
                    yield return new ProtoField(number, wire, BitConverter.ToUInt32(buf.Span.Slice(i, 4)), default);
                    i += 4;
                    break;
                default:
                    throw new InvalidDataException($"wire type {wire}");
            }
        }
    }

    public static List<ulong> PackedVarints(ReadOnlyMemory<byte> buf)
    {
        var list = new List<ulong>();
        var i = 0;
        while (i < buf.Length)
        {
            list.Add(Varint(buf.Span, ref i));
        }

        return list;
    }

    public static string Name(ReadOnlyMemory<byte> valueInfo)
    {
        return Fields(valueInfo).First(f => f.Number == 1).String;
    }

    private static ulong Varint(ReadOnlySpan<byte> buf, ref int i)
    {
        ulong v = 0;
        var shift = 0;
        while (true)
        {
            var b = buf[i++];
            v |= (ulong)(b & 0x7f) << shift;
            if (b < 0x80)
            {
                return v;
            }

            shift += 7;
        }
    }
}
