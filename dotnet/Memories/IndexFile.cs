using System.Text.Json.Serialization;

namespace MemFind.Memories;

/// <summary>Only the fields needed to import embeddings from a legacy JSON index.</summary>
internal sealed class IndexFile
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = "";

    [JsonPropertyName("dim")]
    public int Dim { get; set; }

    [JsonPropertyName("items")]
    public List<LegacyItem> Items { get; set; } = [];

    internal sealed class LegacyItem
    {
        [JsonPropertyName("file")]
        public string File { get; set; } = "";

        [JsonPropertyName("textHash")]
        public string TextHash { get; set; } = "";

        [JsonPropertyName("vec")]
        public float[] Vec { get; set; } = [];
    }
}

internal sealed class IndexItem
{
    public string File { get; set; } = "";
    public int Line { get; set; }
    public DateTimeOffset? Timestamp { get; set; }
    public string Theme { get; set; } = "";
    public string Title { get; set; } = "";
    public string Description { get; set; } = "";
    public string TextHash { get; set; } = "";
    public byte[] Vec { get; set; } = [];
}
