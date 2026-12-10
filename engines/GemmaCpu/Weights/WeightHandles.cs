namespace GemmaCpu.Weights;

/// <summary>An int8 matrix [Rows, Columns] read in place from the weights file: value = (q - ZeroPoint) * Scale.</summary>
internal readonly struct QMatrix
{
    public MappedWeights File { get; init; }
    public long Offset { get; init; }
    public int Rows { get; init; }
    public int Columns { get; init; }
    public float Scale { get; init; }
    public int ZeroPoint { get; init; }
    public string Name { get; init; }

    public ReadOnlySpan<sbyte> Data => File.Slice<sbyte>(Offset, Rows * Columns);
}

/// <summary>An int8 RoPE table [2048, 128] with its scale and zero point.</summary>
internal readonly struct QTable
{
    public MappedWeights File { get; init; }
    public long Offset { get; init; }
    public float Scale { get; init; }
    public int ZeroPoint { get; init; }

    public ReadOnlySpan<sbyte> Data => File.Slice<sbyte>(Offset, GemmaModel.MaxPositions * GemmaModel.HalfDim);
}

/// <summary>The float weight of one RMS norm.</summary>
internal readonly struct NormWeight
{
    public MappedWeights File { get; init; }
    public long Offset { get; init; }
    public int Length { get; init; }

    public ReadOnlySpan<float> Values => File.Slice<float>(Offset, Length);
}
