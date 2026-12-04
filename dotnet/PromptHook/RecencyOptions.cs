namespace MemFind.PromptHook;

/// <summary>Additive RRF bonus for chats; the power-law bonus halves at HalfLifeDays.</summary>
internal sealed record RecencyOptions
{
    public double Boost { get; init; } = .001;
    public double HalfLifeDays { get; init; } = 21;
}
