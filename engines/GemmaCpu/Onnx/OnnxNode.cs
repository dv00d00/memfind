namespace GemmaCpu.Onnx;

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
