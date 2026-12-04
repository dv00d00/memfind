using System.Text.Json.Serialization;

namespace MemFind.Search;

/// <summary>One leg of a fused hit; scores in every hit record are rounded to 4 decimals.</summary>
internal sealed record HitLeg(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("score")] double Score,
    [property: JsonPropertyName("rank")] int Rank
)
{
    public static List<HitLeg>? From(List<RankFusion.Leg>? legs)
    {
        return legs
            ?.Select(leg => new HitLeg(leg.Model, Math.Round(leg.Score, 4), leg.Rank))
            .ToList();
    }
}
