using System.Text.Json.Serialization;
using MemFind.Search;

namespace MemFind.Memories;

internal sealed record MemoryHit(
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("file")] string File,
    [property: JsonPropertyName("line")] int Line,
    [property: JsonPropertyName("ts")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        DateTimeOffset? Ts,
    [property: JsonPropertyName("theme")] string Theme,
    [property: JsonPropertyName("title")] string Title,
    [property: JsonPropertyName("description")] string Description,
    [property: JsonPropertyName("models")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        List<HitLeg>? Models
);
