using System.Text.Json.Serialization;

namespace MemFind;

[JsonSourceGenerationOptions(WriteIndented = false)]
[JsonSerializable(typeof(IndexFile))]
[JsonSerializable(typeof(ChatState))]
[JsonSerializable(typeof(ChatHeader))]
[JsonSerializable(typeof(MemoryHit))]
[JsonSerializable(typeof(ChatHit))]
[JsonSerializable(typeof(ChatRequest))]
[JsonSerializable(typeof(ChatReply))]
[JsonSerializable(typeof(Show.Shown))]
[JsonSerializable(typeof(DocHit))]
[JsonSerializable(typeof(CollectionInfo))]
[JsonSerializable(typeof(ShownPassage))]
internal sealed partial class Ctx : JsonSerializerContext;

/// <summary>
/// A document passage hit. <c>source_url</c>, <c>captured</c> and the other front-matter fields keep the names
/// they have in the document; <c>text</c> is the whole cleaned passage, for use as retrieved context.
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
    [property: JsonPropertyName("last_updated"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? LastUpdated,
    [property: JsonPropertyName("source_page"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? SourcePage,
    [property: JsonPropertyName("source_file"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? SourceFile,
    [property: JsonPropertyName("topic"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Topic,
    [property: JsonPropertyName("text")] string Text,
    [property: JsonPropertyName("models"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] List<HitLeg>? Models
);

internal sealed record CollectionInfo(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("root")] string Root,
    [property: JsonPropertyName("files")] int Files,
    [property: JsonPropertyName("passages")] int Passages,
    [property: JsonPropertyName("models")] List<string> Models
);

internal sealed record ShownPassage(
    [property: JsonPropertyName("path")] string Path,
    [property: JsonPropertyName("lineFrom")] int LineFrom,
    [property: JsonPropertyName("lineTo")] int LineTo,
    [property: JsonPropertyName("heading")] string Heading,
    [property: JsonPropertyName("anchor")] bool Anchor,
    [property: JsonPropertyName("text")] string Text
);

/// <summary>One leg of a fused hit; scores in every hit record are rounded to 4 decimals.</summary>
internal sealed record HitLeg(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("rank")] int Rank
)
{
    public static List<HitLeg>? From(List<Index.Leg>? legs) =>
        legs?.Select(leg => new HitLeg(leg.Model, Math.Round(leg.Score, 4), leg.Rank)).ToList();
}

internal sealed record MemoryHit(
    [property: JsonPropertyName("source")] string Source,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("file")] string File,
    [property: JsonPropertyName("line")] int Line,
    [property: JsonPropertyName("ts"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] DateTimeOffset? Ts,
    [property: JsonPropertyName("theme")] string Theme,
    [property: JsonPropertyName("title")] string Title,
    [property: JsonPropertyName("description")] string Description,
    [property: JsonPropertyName("models"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] List<HitLeg>? Models
);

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
    [property: JsonPropertyName("models"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] List<HitLeg>? Models
);
