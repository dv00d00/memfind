namespace GemmaCpu.Onnx;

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
                    var input = Proto.Name(f.Bytes);
                    g.Inputs.Add(input);
                    break;
                case 12:
                    var output = Proto.Name(f.Bytes);
                    g.Outputs.Add(output);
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
