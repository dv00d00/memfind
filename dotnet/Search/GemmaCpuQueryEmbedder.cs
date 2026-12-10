using GemmaCpu;

namespace MemFind.Search;

/// <summary>Query vectors from the GemmaCpu engine, fed the ids <see cref="Embedder.EmbedQuery" /> feeds ONNX Runtime.</summary>
internal sealed class GemmaCpuQueryEmbedder : IQueryEmbedder
{
    private readonly GemmaCpuEngine _engine;
    private readonly ModelSpec _spec;
    private readonly TokenEncoder _tokenizers;
    private string? _query;
    private float[] _queryVector = [];

    private GemmaCpuQueryEmbedder(ModelSpec spec, GemmaCpuEngine engine, TokenEncoder tokenizers)
    {
        _spec = spec;
        _engine = engine;
        _tokenizers = tokenizers;
    }

    /// <summary>Opens the engine on the model files <see cref="Embedder.Load" /> keeps, and embeds one query so a failure surfaces here.</summary>
    public static GemmaCpuQueryEmbedder Open(ModelSpec spec, int threads)
    {
        var dir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "memfind",
            spec.Name
        );
        var engine = GemmaCpuEngine.Open(Path.Combine(dir, spec.ModelFile), threads);
        var embedder = new GemmaCpuQueryEmbedder(spec, engine, new TokenEncoder(spec, Path.Combine(dir, spec.TokenizerFile)));
        try
        {
            if (engine.Dim != spec.Dim)
            {
                throw new InvalidDataException($"the engine embeds to {engine.Dim} dimensions, {spec.Key} needs {spec.Dim}");
            }

            embedder.EmbedQuery("");
            return embedder;
        }
        catch
        {
            embedder.Dispose();
            throw;
        }
    }

    public float[] EmbedQuery(string query)
    {
        if (query != _query)
        {
            var vector = _engine.Embed(_tokenizers.Encode(_spec.QueryPrefix + query, _spec.MaxTokens));
            Embedder.Normalize(vector);
            _queryVector = vector;
            _query = query;
        }

        return _queryVector;
    }

    public void Dispose()
    {
        _engine.Dispose();
        _tokenizers.Dispose();
    }
}
