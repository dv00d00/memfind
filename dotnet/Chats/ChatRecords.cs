using System.Text.Json.Serialization;
using MemFind.Search;

namespace MemFind.Chats;

internal sealed class ParseResult
{
    public long Consumed;
    public List<ChatItem> Items = [];
    public long Lines;
}

internal sealed class ChatItem
{
    public int Characters;
    public int Chunk;
    public string Cwd = "";
    public string File = "";
    public long Line;
    public string Preview = "";
    public string Role = "";
    public string Session = "";
    public string Source = "";

    /// <summary>The whole chunk; kept only by a parse without an embedder (the full-text index).</summary>
    public string Text = "";

    public int[] Tokens = [];
    public string Ts = "";
    public string Uuid = "";
}

internal sealed record ChatHit(
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("file")] string File,
    [property: JsonPropertyName("line")] long Line,
    [property: JsonPropertyName("uuid")] string Uuid,
    [property: JsonPropertyName("chunk")] int Chunk,
    [property: JsonPropertyName("session")] string Session,
    [property: JsonPropertyName("cwd")] string Cwd,
    [property: JsonPropertyName("role")] string Role,
    [property: JsonPropertyName("ts")] string Ts,
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("models")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        List<HitLeg>? Models
);

internal struct TranscriptMessage
{
    public string Role;
    public string Model;
    public string Ts;
    public string Cwd;
    public string Session;
    public string Uuid;
    public string Text;

    public static TranscriptMessage Empty =>
        new()
        {
            Role = "",
            Model = "",
            Ts = "",
            Cwd = "",
            Session = "",
            Uuid = "",
            Text = "",
        };
}
