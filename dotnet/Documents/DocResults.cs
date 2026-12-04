using System.Text.Json.Serialization;
using MemFind.Search;

namespace MemFind.Documents;

/// <summary>
///     A document passage hit. <c>source_url</c>, <c>captured</c> and the other front-matter fields keep the names
///     they have in the document; <c>text</c> is the whole cleaned passage, for use as retrieved context.
/// </summary>
internal sealed record DocHit(
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("collection")] string Collection,
    [property: JsonPropertyName("file")] string File,
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("line")] int Line,
    [property: JsonPropertyName("lineFrom")] int LineFrom,
    [property: JsonPropertyName("lineTo")] int LineTo,
    [property: JsonPropertyName("heading")] string Heading,
    [property: JsonPropertyName("title")] string Title,
    [property: JsonPropertyName("publisher")] string Publisher,
    [property: JsonPropertyName("source_url")] string SourceUrl,
    [property: JsonPropertyName("captured")] string Captured,
    [property: JsonPropertyName("last_updated")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        string? LastUpdated,
    [property: JsonPropertyName("source_page")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        string? SourcePage,
    [property: JsonPropertyName("source_file")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        string? SourceFile,
    [property: JsonPropertyName("topic")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        string? Topic,
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("models")]
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
        List<HitLeg>? Models
);

internal sealed record ShownPassage(
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("lineFrom")] int LineFrom,
    [property: JsonPropertyName("lineTo")] int LineTo,
    [property: JsonPropertyName("heading")] string Heading,
    [property: JsonPropertyName("anchor")] bool Anchor,
    [property: JsonPropertyName("text")] string Text
);

internal sealed record CollectionInfo(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("root")] string Root,
    [property: JsonPropertyName("files")] int Files,
    [property: JsonPropertyName("passages")] int Passages,
    [property: JsonPropertyName("models")] List<string> Models
);
