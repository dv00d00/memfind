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

internal sealed class IndexItem
{
    [JsonPropertyName("file")]
    public string File { get; set; } = "";

    [JsonPropertyName("line")]
    public int Line { get; set; }

    [JsonPropertyName("ts")]
    public DateTimeOffset? Timestamp { get; set; }

    [JsonPropertyName("theme")]
    public string Theme { get; set; } = "";

    [JsonPropertyName("title")]
    public string Title { get; set; } = "";

    [JsonPropertyName("description")]
    public string Description { get; set; } = "";

    [JsonPropertyName("textHash")]
    public string TextHash { get; set; } = "";

    [JsonPropertyName("vec")]
    public float[] Vec { get; set; } = [];
}
