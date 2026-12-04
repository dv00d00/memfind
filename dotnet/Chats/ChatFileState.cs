using System.Text.Json.Serialization;

namespace MemFind.Chats;

internal sealed class ChatFileState
{
    [JsonPropertyName("path")]
    public string Path { get; set; } = "";

    [JsonPropertyName("length")]
    public long Length { get; set; }

    [JsonPropertyName("lines")]
    public long Lines { get; set; }

    [JsonPropertyName("lastWriteUtc")]
    public string LastWriteUtc { get; set; } = "";

    [JsonPropertyName("itemsFrom")]
    public long ItemsFrom { get; set; }

    [JsonPropertyName("itemsCount")]
    public int ItemsCount { get; set; }
}
