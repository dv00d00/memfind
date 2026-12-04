using System.Text.Json.Serialization;

namespace MemFind.Chats;

internal sealed class ChatState
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = "";

    [JsonPropertyName("dim")]
    public int Dim { get; set; }

    [JsonPropertyName("metaVersion")]
    public int MetaVersion { get; set; }

    [JsonPropertyName("includeAgents")]
    public bool IncludeAgents { get; set; }

    [JsonPropertyName("sources")]
    public TranscriptSources Sources { get; set; } = TranscriptSources.All;

    [JsonPropertyName("files")]
    public List<ChatFileState> Files { get; set; } = [];
}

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
