using System.Text.Json.Serialization;

namespace MemFind.Memories;

internal sealed class IndexFile
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = "";

    [JsonPropertyName("dim")]
    public int Dim { get; set; }

    [JsonPropertyName("builtAt")]
    public string BuiltAt { get; set; } = "";

    [JsonPropertyName("items")]
    public List<IndexItem> Items { get; set; } = [];
}
