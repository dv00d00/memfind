namespace MemFind.Search;

/// <summary>
///     One embedding model: what to fetch, how to tokenize, which output tensor carries the embedding.
///     Read from here, never probed off the session — a model that also exposes an unpooled tensor
///     would otherwise be read at the wrong shape and return plausible garbage.
/// </summary>
internal sealed record ModelSpec(
    string Key,
    string Name,
    string Suffix,
    int Dim,
    int MaxTokens,
    int ChatMaxTokens,
    string QueryPrefix,
    string DocPrefix,
    string TokenizerFile,
    int PadId,
    int SepId,
    string OutputName,
    string ModelFile,
    (string Url, string File)[] Files,
    double Floor,
    bool AddEos = false,
    string[]? Sha256 = null
)
{
    public static readonly ModelSpec Gemma = new(
        "gemma",
        "embeddinggemma-300m-int8",
        ".gemma",
        768,
        512,
        256,
        "task: search result | query: ",
        "title: none | text: ",
        "tokenizer.model",
        0,
        1,
        "sentence_embedding",
        "model_quantized.onnx",
        [
            (
                "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/main/onnx/model_quantized.onnx",
                "model_quantized.onnx"
            ),
            // ORT resolves the external weights by the name in the graph, so both files keep
            // their published names and live side by side.
            (
                "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/main/onnx/model_quantized.onnx_data",
                "model_quantized.onnx_data"
            ),
            (
                "https://huggingface.co/onnx-community/embeddinggemma-300m-ONNX/resolve/main/tokenizer.model",
                "tokenizer.model"
            ),
        ],
        0.38
    );

    public static readonly ModelSpec Default = Gemma;

    /// <summary>Every model, in CLI order.</summary>
    public static readonly ModelSpec[] All = [Gemma];

    public static string Keys => string.Join('|', All.Select(m => m.Key));

    public static ModelSpec? ByKey(string key)
    {
        return All.FirstOrDefault(m => m.Key == key);
    }

    public static ModelSpec? ByName(string name)
    {
        return All.FirstOrDefault(m => m.Name == name);
    }

    /// <summary>A document passage with its title: gemma's "title: ... | text: ..." prompt.</summary>
    public string Document(string text, string title)
    {
        return title.Length == 0 ? DocPrefix + text : $"title: {title} | text: {text}";
    }
}
