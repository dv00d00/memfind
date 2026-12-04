using System.Text.Json.Serialization;

namespace MemFind.Documents;

internal sealed record ShownPassage(
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("lineFrom")]
    int LineFrom,
    [property: JsonPropertyName("lineTo")] int LineTo,
    [property: JsonPropertyName("heading")]
    string Heading,
    [property: JsonPropertyName("anchor")] bool Anchor,
    [property: JsonPropertyName("text")] string Text
);