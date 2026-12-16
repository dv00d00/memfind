using System.Text;

namespace GemmaCpu.Onnx;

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
                    var varint = Varint(buf.Span, ref i);
                    yield return new ProtoField(number, wire, varint, default);
                    break;
                case 1:
                    var fixed64Bytes = buf.Span.Slice(i, 8);
                    var fixed64 = BitConverter.ToUInt64(fixed64Bytes);
                    yield return new ProtoField(number, wire, fixed64, default);
                    i += 8;
                    break;
                case 2:
                    var n = (int)Varint(buf.Span, ref i);
                    yield return new ProtoField(number, wire, 0, buf.Slice(i, n));
                    i += n;
                    break;
                case 5:
                    var fixed32Bytes = buf.Span.Slice(i, 4);
                    var fixed32 = BitConverter.ToUInt32(fixed32Bytes);
                    yield return new ProtoField(number, wire, fixed32, default);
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
            var value = Varint(buf.Span, ref i);
            list.Add(value);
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
