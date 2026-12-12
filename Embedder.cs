using System.Runtime.InteropServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.ML.Tokenizers;

namespace MemFind;

/// <summary>
/// One embedding model: what to fetch, how to tokenize, which output tensor carries the embedding.
/// Read from here, never probed off the session — a model that also exposes an unpooled tensor
/// would otherwise be read at the wrong shape and return plausible garbage.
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
        Key: "gemma",
        Name: "embeddinggemma-300m-int8",
        Suffix: ".gemma",
        Dim: 768,
        MaxTokens: 512,
        ChatMaxTokens: 256,
        QueryPrefix: "task: search result | query: ",
        DocPrefix: "title: none | text: ",
        TokenizerFile: "tokenizer.model",
        PadId: 0,
        SepId: 1,
        OutputName: "sentence_embedding",
        ModelFile: "model_quantized.onnx",
        Files:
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
        Floor: 0.38
    );

    /// <summary>
    /// EmbeddingGemma 2 (google/embeddinggemma-2, Apache-2.0), text path only: the int8 ONNX conversion by
    /// onnx-community, pinned to one revision and checked by SHA-256, with Google's own tokenizer. Its
    /// tokenizer appends EOS: token ids then match llama.cpp's GGUF build exactly and the vectors agree at cosine 0.9999.
    /// </summary>
    public static readonly ModelSpec Gemma2 = new(
        Key: "gemma2",
        Name: "embeddinggemma-2-int8",
        Suffix: ".gemma2",
        Dim: 768,
        MaxTokens: 512,
        ChatMaxTokens: 256,
        QueryPrefix: "task: search result | query: ",
        DocPrefix: "title: none | text: ",
        TokenizerFile: "tokenizer.model",
        PadId: 0,
        SepId: 1,
        OutputName: "sentence_embedding",
        ModelFile: "model_quantized.onnx",
        Files:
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
        Floor: 0.74,
        AddEos: true,
        Sha256:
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

    public static ModelSpec? ByKey(string key) => All.FirstOrDefault(m => m.Key == key);

    public static ModelSpec? ByName(string name) => All.FirstOrDefault(m => m.Name == name);

    /// <summary>A document passage with its title: gemma's "title: ... | text: ..." prompt.</summary>
    public string Document(string text, string title) =>
        title.Length == 0 ? DocPrefix + text : $"title: {title} | text: {text}";
}

internal sealed class Embedder : IDisposable
{
    public static bool AllowDownloads { get; set; } = true;
    /// <summary>Sequences per Run on the CPU; MEMFIND_BATCH overrides it and GpuBatchSize.</summary>
    public static readonly int BatchSize =
        int.TryParse(Environment.GetEnvironmentVariable("MEMFIND_BATCH"), out var batch) && batch > 0 ? batch : 64;

    /// <summary>
    /// Sequences per Run on CUDA. Measured on an 8 GB RTX 5060, 512-token passages: EmbeddingGemma 2 int8 ran
    /// at 16.5 passages/s with 64 per batch (device memory overflows into shared memory) and 69 with 16.
    /// </summary>
    public static readonly int GpuBatchSize =
        int.TryParse(Environment.GetEnvironmentVariable("MEMFIND_BATCH"), out var gpuBatch) && gpuBatch > 0 ? gpuBatch : 16;

    private int _batch = BatchSize;

    private static int _threads = Math.Max(1, Environment.ProcessorCount / 2);
    private static int _queryThreads = 4;

    /// <summary>Intra-op threads per session and the degree of parallelism used while parsing.</summary>
    public static int Threads
    {
        get => _threads;
        set => _threads = _queryThreads = Math.Max(1, value);
    }

    public static int QueryThreads => _queryThreads;

    private delegate IReadOnlyList<int> Encoder(string text, int maxTokens, out int charsConsumed);

    private readonly InferenceSession _session;
    private readonly ThreadLocal<Encoder> _tokenizers;
    private Encoder? _queryEncoder;
    private readonly string[] _inputNames;
    // Inputs of other modalities (EmbeddingGemma 2's image/video/audio features), fed as empty tensors.
    private readonly (string Name, int[] Dims)[] _emptyInputs;
    private readonly string[] _outputNames;
    private readonly int _sepId;
    private readonly int _padId;
    private string? _query;
    private float[] _queryVector = [];

    public ModelSpec Spec { get; }
    public string Model => Spec.Name;
    public int Dim => Spec.Dim;
    public int IntraOpThreads { get; }

    private Embedder(ModelSpec spec, InferenceSession session, int threads, string tokenizerPath)
    {
        Spec = spec;
        _session = session;
        IntraOpThreads = threads;
        _tokenizers = new ThreadLocal<Encoder>(
            () =>
            {
                using var stream = File.OpenRead(tokenizerPath);
                var sentencePiece = SentencePieceTokenizer.Create(
                    stream,
                    addBeginningOfSentence: true,
                    addEndOfSentence: spec.AddEos
                );
                return (string text, int maxTokens, out int charsConsumed) =>
                    sentencePiece.EncodeToIds(text, maxTokens, out _, out charsConsumed);
            },
            trackAllValues: false
        );

        var wanted = new[] { "input_ids", "attention_mask", "token_type_ids" };
        _inputNames = wanted.Where(n => session.InputMetadata.ContainsKey(n)).ToArray();
        if (_inputNames.Length == 0)
            throw new InvalidOperationException(
                "model exposes none of input_ids/attention_mask/token_type_ids"
            );
        _emptyInputs = session.InputMetadata
            .Where(input => !wanted.Contains(input.Key))
            .Select(input => input.Value.ElementDataType == TensorElementType.Float && input.Value.Dimensions.Count(d => d < 0) == 1
                ? (input.Key, input.Value.Dimensions.Select(d => Math.Max(d, 0)).ToArray())
                : throw new InvalidOperationException(
                    $"model input {input.Key} ({input.Value.ElementDataType} [{string.Join(',', input.Value.Dimensions)}]) is not supported"))
            .ToArray();

        _outputNames = [spec.OutputName];
        _sepId = spec.SepId;
        _padId = spec.PadId;
    }

    /// <summary>Query vectors computed elsewhere (the serve host); a model listed here is never loaded.</summary>
    public static Dictionary<ModelSpec, float[]> QueryVectors { get; } = [];

    /// <summary>Starts a background load of the query session for <paramref name="spec"/>, once.</summary>
    public static void Preload(Dictionary<ModelSpec, Task<Embedder>> embedders, ModelSpec spec)
    {
        if (!embedders.ContainsKey(spec) && !QueryVectors.ContainsKey(spec))
            embedders[spec] = Task.Run(() => Load(spec, query: true));
    }

    /// <summary>The query vector for <paramref name="spec"/>: a precomputed one, else the query session's.</summary>
    public static float[] QueryVector(Dictionary<ModelSpec, Task<Embedder>> embedders, ModelSpec spec, string query) =>
        QueryVectors.TryGetValue(spec, out var vector) ? vector : ForQuery(embedders, spec).EmbedQuery(query);

    /// <summary>The query session for <paramref name="spec"/>: the preloaded one, else loaded now.</summary>
    public static Embedder ForQuery(Dictionary<ModelSpec, Task<Embedder>> embedders, ModelSpec spec)
    {
        if (!embedders.TryGetValue(spec, out var loading))
            embedders[spec] = loading = Task.FromResult(Load(spec, query: true));
        return loading.GetAwaiter().GetResult();
    }

    /// <summary>
    /// Waits for every load, used or not, so none is still inside ONNX Runtime at exit. A load
    /// nothing used may fail silently; one a search used has already thrown there.
    /// </summary>
    public static void DisposeAll(Dictionary<ModelSpec, Task<Embedder>> embedders)
    {
        foreach (var loading in embedders.Values)
        {
            try
            {
                loading.GetAwaiter().GetResult().Dispose();
            }
            catch (Exception) when (loading.IsFaulted) { }
        }
    }

    public static Embedder Load(ModelSpec spec, bool gpu = false, bool query = false)
    {
        var root = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "memfind"
        );

        var dir = Path.Combine(root, spec.Name);
        Directory.CreateDirectory(dir);

        for (var i = 0; i < spec.Files.Length; i++)
        {
            var (url, name) = spec.Files[i];
            var path = Path.Combine(dir, name);
            EnsureFile(path, url, spec.Sha256?[i]);
        }

        var threads = query ? _queryThreads : Threads;

        // Keep the options alive throughout native initialization, including background loads.
        // NativeAOT can otherwise collect them while another model's index is being decoded.
        using var options = new SessionOptions();
        options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;
        options.IntraOpNumThreads = threads;
        options.InterOpNumThreads = 1;
        var cuda = gpu && TryEnableCuda(options);
        // Gemma uses constant INT8 weights feeding FP32 ops. Let ORT fold their
        // dequantization once and prepack the same graph for indexing and queries.
        if (!cuda && spec == ModelSpec.Gemma)
            options.AddSessionConfigEntry("session.disable_quant_qdq", "1");
        else if (query)
            options.AddSessionConfigEntry("session.disable_prepacking", "1");

        if (cuda)
            Console.Error.WriteLine($"cuda enabled, batch {GpuBatchSize}");

        var model = Path.Combine(dir, spec.ModelFile);
        return new Embedder(
            spec,
            new InferenceSession(model, options),
            threads,
            Path.Combine(dir, spec.TokenizerFile)
        ) { _batch = cuda ? GpuBatchSize : BatchSize };
    }

    [DllImport("onnxruntime")]
    private static extern nint OrtGetApiBase();

    internal static unsafe string BuildInfo()
    {
        // OrtApiBase.GetApi, then OrtApi slot 254 = GetBuildInfoString (onnxruntime_c_api.h, since
        // API 15); the managed API does not expose it.
        var getApi = *(delegate* unmanaged<uint, nint*>*)OrtGetApiBase();
        var api = getApi(15);
        return Marshal.PtrToStringUTF8(((delegate* unmanaged<nint>)api[254])())!;
    }

    /// <summary>
    /// cuDNN ships separately from the ORT GPU package, and a missing one surfaces as a
    /// NOT_IMPLEMENTED on the first Run rather than at session load — too late to fall back. So
    /// both directories are found and put on PATH up front, or the CUDA provider is never appended.
    /// </summary>
    private static bool TryEnableCuda(SessionOptions options)
    {
        if (!OperatingSystem.IsWindows())
        {
            Console.Error.WriteLine("cuda auto-detection is only supported on Windows, using cpu");
            return false;
        }

        var cudnn = FindDirectory(
            Environment.GetEnvironmentVariable("MEMFIND_CUDNN"),
            "cudnn64_9.dll",
            [
                Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                    "memfind",
                    "cudnn"
                ),
                @"C:\Tools",
            ]
        );

        var cuda = FindDirectory(
            Environment.GetEnvironmentVariable("MEMFIND_CUDA"),
            "cudart64_13.dll",
            [@"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"]
        );

        // Check the CUDA 13 runtime libraries before enabling the provider.
        var missing = CudaLibraries.Where(dll => !File.Exists(Path.Combine(cuda ?? "", dll))).ToList();
        if (cudnn is null)
            missing.Add("cudnn64_9.dll");
        if (cudnn is null || cuda is null || missing.Count > 0)
        {
            Console.Error.WriteLine(
                $"WARNING: --gpu asked for, but CUDA is unavailable: {string.Join(", ", missing)} not found "
                    + $"(searched %MEMFIND_CUDA%, CUDA toolkit {cuda ?? "(none)"}; %MEMFIND_CUDNN%, "
                    + $"%LOCALAPPDATA%\\memfind\\cudnn, C:\\Tools). Embedding on the CPU."
            );
            return false;
        }

        Environment.SetEnvironmentVariable(
            "PATH",
            $"{cudnn};{cuda};{Environment.GetEnvironmentVariable("PATH")}"
        );

        try
        {
            options.AppendExecutionProvider_CUDA();
            // The CUDA EP warns on every session that shape ops stayed on the CPU, which is normal.
            options.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
            return true;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine($"WARNING: --gpu asked for, but the CUDA provider did not load ({e.GetType().Name}: {e.Message}). Embedding on the CPU.");
            return false;
        }
    }

    private static readonly string[] CudaLibraries = ["cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll", "cufft64_12.dll"];

    private static string? FindDirectory(string? preferred, string marker, string[] roots)
    {
        if (preferred is not null && File.Exists(Path.Combine(preferred, marker)))
            return preferred;

        foreach (var root in roots)
        {
            if (File.Exists(Path.Combine(root, marker)))
                return root;
            if (!Directory.Exists(root))
                continue;
            var hit = Directory
                .EnumerateFiles(root, marker, SearchOption.AllDirectories)
                .OrderDescending()
                .FirstOrDefault();
            if (hit is not null)
                return Path.GetDirectoryName(hit);
        }

        return null;
    }

    private static void EnsureFile(string path, string url, string? sha256 = null)
    {
        if (File.Exists(path) && new FileInfo(path).Length > 0)
            return;

        if (!AllowDownloads)
            throw new FileNotFoundException("model file unavailable in offline mode", path);

        Console.Error.WriteLine($"downloading {Path.GetFileName(path)} from {url}");

        var tmp = path + ".tmp";
        if (File.Exists(tmp))
            File.Delete(tmp);

        using var handler = new HttpClientHandler { AllowAutoRedirect = true };
        using var http = new HttpClient(handler) { Timeout = TimeSpan.FromMinutes(20) };

        using var response = http.Send(
            new HttpRequestMessage(HttpMethod.Get, url),
            HttpCompletionOption.ResponseHeadersRead
        );
        response.EnsureSuccessStatusCode();

        var total = response.Content.Headers.ContentLength ?? -1L;

        using (var source = response.Content.ReadAsStream())
        using (var target = File.Create(tmp))
        {
            var buffer = new byte[81920];
            long read = 0;
            long lastReport = 0;
            int n;
            while ((n = source.Read(buffer, 0, buffer.Length)) > 0)
            {
                target.Write(buffer, 0, n);
                read += n;
                if (read - lastReport >= 8 * 1024 * 1024)
                {
                    lastReport = read;
                    if (total > 0)
                        Console.Error.WriteLine($"  {read / 1048576} MB / {total / 1048576} MB");
                    else
                        Console.Error.WriteLine($"  {read / 1048576} MB");
                }
            }
        }

        if (sha256 is not null)
        {
            string actual;
            using (var stream = File.OpenRead(tmp))
                actual = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(stream));
            if (actual != sha256)
            {
                File.Delete(tmp);
                throw new InvalidDataException($"{Path.GetFileName(path)} from {url} has SHA-256 {actual}, expected {sha256}");
            }
        }
        File.Move(tmp, path, overwrite: true);
        Console.Error.WriteLine($"  saved {path}");
    }

    public int[] Encode(string text, int maxTokens) => Encode(text, maxTokens, _tokenizers.Value!);

    private int[] Encode(string text, int maxTokens, Encoder encode)
    {
        var ids = encode(text, maxTokens, out var charsConsumed);

        var result = new int[ids.Count];
        for (var i = 0; i < result.Length; i++)
            result[i] = ids[i];
        if (result.Length == maxTokens && charsConsumed < text.Length)
            result[^1] = _sepId;
        return result;
    }

    public float[] EmbedQuery(string query)
    {
        // Both resident pipe endpoints share the single-entry cache and ONNX session.
        lock (_session)
        {
            if (query != _query)
            {
                // Async pipe requests can resume on different threads. Retain a single tokenizer.
                _queryEncoder ??= _tokenizers.Value!;
                _queryVector = Embed(Spec.QueryPrefix + query, _queryEncoder);
                _query = query;
            }
            return _queryVector;
        }
    }

    public float[] EmbedDocument(string text) => Embed(Spec.DocPrefix + text, _tokenizers.Value!);

    private float[] Embed(string text, Encoder encode)
    {
        var tokens = new[] { Encode(text, Spec.MaxTokens, encode) };
        var vectors = new float[Dim];
        RunBatch(_session, tokens, 0, 1, vectors, 0);
        return vectors;
    }

    /// <summary>Embeds every token sequence into <paramref name="destination"/> at index * Dim.</summary>
    public void EmbedMany(
        IReadOnlyList<int[]> tokens,
        float[] destination,
        Action<int, long>? progress = null,
        IReadOnlyList<int>? characters = null
    )
    {
        var order = new int[tokens.Count];
        for (var i = 0; i < order.Length; i++)
            order[i] = i;
        Array.Sort(order, (a, b) => tokens[a].Length.CompareTo(tokens[b].Length));

        var batch = new int[_batch][];
        var pooled = new float[_batch * Dim];
        var done = 0;
        long chars = 0;

        for (var from = 0; from < order.Length; from += _batch)
        {
            var count = Math.Min(_batch, order.Length - from);
            for (var i = 0; i < count; i++)
                batch[i] = tokens[order[from + i]];

            RunBatch(_session, batch, 0, count, pooled, 0);

            for (var i = 0; i < count; i++)
                Array.Copy(pooled, (long)i * Dim, destination, (long)order[from + i] * Dim, Dim);

            done += count;
            if (characters is not null)
            {
                for (var i = 0; i < count; i++)
                {
                    chars += characters[order[from + i]];
                }
            }
            progress?.Invoke(done, chars);
        }
    }

    private void RunBatch(
        InferenceSession session,
        IReadOnlyList<int[]> batch,
        int offset,
        int count,
        float[] destination,
        int destinationIndex
    )
    {
        var maxLen = 1;
        for (var i = 0; i < count; i++)
            maxLen = Math.Max(maxLen, batch[offset + i].Length);

        var dims = new[] { count, maxLen };
        var inputs = new List<NamedOnnxValue>(_inputNames.Length + _emptyInputs.Length);

        foreach (var name in _inputNames)
        {
            var data = new long[count * maxLen];
            switch (name)
            {
                case "input_ids":
                    for (var i = 0; i < count; i++)
                    {
                        var ids = batch[offset + i];
                        var row = i * maxLen;
                        for (var j = 0; j < maxLen; j++)
                            data[row + j] = j < ids.Length ? ids[j] : _padId;
                    }
                    break;
                case "attention_mask":
                    for (var i = 0; i < count; i++)
                    {
                        var len = batch[offset + i].Length;
                        var row = i * maxLen;
                        data.AsSpan(row, len).Fill(1L);
                    }
                    break;
                default:
                    break;
            }
            inputs.Add(NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(data, dims)));
        }
        foreach (var (name, empty) in _emptyInputs)
            inputs.Add(NamedOnnxValue.CreateFromTensor(name, new DenseTensor<float>(Array.Empty<float>(), empty)));

        using var results = session.Run(inputs, _outputNames);
        var tensor = results.First().AsTensor<float>();

        if (tensor is DenseTensor<float> dense)
        {
            dense.Buffer.Span[..(count * Dim)].CopyTo(destination.AsSpan(destinationIndex * Dim));
        }
        else
        {
            for (var i = 0; i < count; i++)
            for (var j = 0; j < Dim; j++)
                destination[(destinationIndex + i) * Dim + j] = tensor[i, j];
        }

        for (var i = 0; i < count; i++)
            Normalize(destination.AsSpan((destinationIndex + i) * Dim, Dim));
    }

    private static void Normalize(Span<float> v)
    {
        double sum = 0;
        foreach (var x in v)
            sum += (double)x * x;
        var norm = Math.Sqrt(sum);
        if (norm <= 0)
            return;
        for (var i = 0; i < v.Length; i++)
            v[i] = (float)(v[i] / norm);
    }

    public void Dispose()
    {
        _session.Dispose();
        _tokenizers.Dispose();
    }
}
