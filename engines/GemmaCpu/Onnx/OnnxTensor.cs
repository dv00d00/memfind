namespace GemmaCpu.Onnx;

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

    public const int Float = 1;
    public const int Int8 = 3;
    public const int Int64 = 7;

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
                        var packed = Proto.PackedVarints(f.Bytes);
                        var packedDims = packed.Select(v => (long)v);
                        dims.AddRange(packedDims);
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
                    string key = "";
                    string value = "";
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
