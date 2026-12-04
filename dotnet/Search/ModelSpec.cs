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

    /// <summary>
    ///     EmbeddingGemma 2 (google/embeddinggemma-2, Apache-2.0), text path only: the int8 ONNX conversion by
    ///     onnx-community, pinned to one revision and checked by SHA-256, with Google's own tokenizer. Its
    ///     tokenizer appends EOS: token ids then match llama.cpp's GGUF build exactly and the vectors agree at cosine 0.9999.
    /// </summary>
    public static readonly ModelSpec Gemma2 = new(
        "gemma2",
        "embeddinggemma-2-int8",
        ".gemma2",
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
                "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/daa72c51243991dfcaf9f9137d2c573d8f7790c0/onnx/model_quantized.onnx",
                "model_quantized.onnx"
            ),
            (
                "https://huggingface.co/onnx-community/embeddinggemma-2-ONNX/resolve/daa72c51243991dfcaf9f9137d2c573d8f7790c0/onnx/model_quantized.onnx_data",
                "model_quantized.onnx_data"
            ),
            (
                "https://huggingface.co/google/embeddinggemma-2/resolve/f9972ac22e696a105c482202646979e33e4b5a1e/tokenizer.model",
                "tokenizer.model"
            ),
        ],
        // The null p99.5 (non-label prompt x memory pairs, 256 replay prompts), as docs/rag.md records; its
        // cosines sit far higher than gemma's.
        0.74,
        true,
        [
            "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
            "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
            "e594c8a90eb08d8bda498ff4747977dc827ae0c3c56b5c0d41a605a22d02ef03",
        ]
    );

    public static readonly ModelSpec Default = Gemma;

    /// <summary>Every model, in CLI order.</summary>
    public static readonly ModelSpec[] All = [Gemma, Gemma2];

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
