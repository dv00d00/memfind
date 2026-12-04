namespace MemFind.Usage;

internal sealed record SearchHit(
    string Source,
    string File,
    long Line,
    int? Chunk,
    string? Type,
    double? Score
);
