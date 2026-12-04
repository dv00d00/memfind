using System.Text.Json.Serialization;

namespace MemFind.Documents;

internal sealed record CollectionInfo(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("root")] string Root,
    [property: JsonPropertyName("files")] int Files,
    [property: JsonPropertyName("passages")]
    int Passages,
    [property: JsonPropertyName("models")] List<string> Models
);