using Microsoft.ML.Tokenizers;

namespace MemFind.Search;

/// <summary>A model's SentencePiece tokenizer, one per thread, truncating as every embedder of the model does.</summary>
internal sealed class TokenEncoder : IDisposable
{
    private readonly int _sepId;
    private readonly ThreadLocal<Encoder> _tokenizers;

    public TokenEncoder(ModelSpec spec, string tokenizerPath)
    {
        _sepId = spec.SepId;
        _tokenizers = new ThreadLocal<Encoder>(
            () =>
            {
                using var stream = File.OpenRead(tokenizerPath);
                var sentencePiece = SentencePieceTokenizer.Create(stream, true, spec.AddEos);
                return (text, maxTokens, out charsConsumed) =>
                    sentencePiece.EncodeToIds(text, maxTokens, out _, out charsConsumed);
            },
            false
        );
    }

    public void Dispose()
    {
        _tokenizers.Dispose();
    }

    public int[] Encode(string text, int maxTokens)
    {
        var encode = _tokenizers.Value!;
        var ids = encode(text, maxTokens, out var charsConsumed);

        var result = new int[ids.Count];
        for (var i = 0; i < result.Length; i++)
        {
            result[i] = ids[i];
        }

        if (result.Length == maxTokens && charsConsumed < text.Length)
        {
            result[^1] = _sepId;
        }

        return result;
    }

    private delegate IReadOnlyList<int> Encoder(string text, int maxTokens, out int charsConsumed);
}
