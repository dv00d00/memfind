using System.Text.Json.Serialization;
using MemFind.Search;

namespace MemFind.Chats;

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
