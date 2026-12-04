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

internal sealed record MemoryDoc(
    string File,
    string Theme,
    string Title,
    string Description,
    string Hook,
    string Type,
    int Line = 0,
    DateTimeOffset? Timestamp = null
)
{
    public string Text
    {
        get
        {
            var parts = new List<string>(3);
            if (!string.IsNullOrWhiteSpace(Title))
            {
                parts.Add(Title.Trim());
            }

            if (!string.IsNullOrWhiteSpace(Description))
            {
                parts.Add(Description.Trim());
            }

            if (!string.IsNullOrWhiteSpace(Hook))
            {
                parts.Add(Hook.Trim());
            }

            return string.Join(". ", parts);
        }
    }
}
