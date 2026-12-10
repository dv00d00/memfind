// llama.cpp spike, not used by memfind yet; see tests/EmbedBench.

using System.Runtime.InteropServices;
using System.Text;
using static MemFind.Search.Llama.LlamaNative;

namespace MemFind.Search.Llama;

/// <summary>
///     EmbeddingGemma through llama.cpp on the CPU: a GGUF with mean pooling, llama.cpp's tokenizer and a
///     normalized query vector. Prototype beside <see cref="Embedder" />. The DLLs (llama, ggml, ggml-base,
///     ggml-cpu-*, libomp) sit beside the executable or in <c>libraries</c>.
/// </summary>
internal sealed unsafe class LlamaEmbedder : IQueryEmbedder
{
    private static readonly Lock InitLock = new();
    private static bool _initialized;

    private readonly int _bos;
    private readonly nint _context;
    private readonly int _eos;
    private readonly Lock _lock = new();
    private readonly nint _model;
    private readonly nint _vocab;

    private LlamaEmbedder(ModelSpec spec, nint model, nint context, bool addEos)
    {
        Spec = spec;
        AddEos = addEos;
        _model = model;
        _context = context;
        _vocab = llama_model_get_vocab(model);
        _bos = llama_vocab_bos(_vocab);
        _eos = llama_vocab_eos(_vocab);
        Dim = llama_model_n_embd_out(model);
        if (Dim != spec.Dim)
        {
            Dispose();
            throw new InvalidDataException($"the GGUF embeds to {Dim} dimensions, {spec.Key} needs {spec.Dim}");
        }
    }

    public ModelSpec Spec { get; }
    public bool AddEos { get; }
    public int Dim { get; }

    public void Dispose()
    {
        llama_free(_context);
        llama_model_free(_model);
    }

    public static LlamaEmbedder Load(ModelSpec spec, string gguf, int threads, bool addEos, string? libraries = null)
    {
        Init(libraries ?? AppContext.BaseDirectory);

        var modelParams = llama_model_default_params();
        modelParams.NGpuLayers = 0;
        var model = llama_model_load_from_file(gguf, modelParams);
        if (model == 0)
        {
            throw new InvalidOperationException($"llama.cpp could not load {gguf}");
        }

        // A bidirectional model sees the whole sequence in one ubatch, so batch and ubatch hold MaxTokens.
        var contextParams = llama_context_default_params();
        contextParams.NCtx = contextParams.NBatch = contextParams.NUbatch = (uint)spec.MaxTokens;
        contextParams.NSeqMax = 1;
        contextParams.NThreads = contextParams.NThreadsBatch = threads;
        contextParams.PoolingType = PoolingMean;
        contextParams.Embeddings = 1;
        var context = llama_init_from_model(model, contextParams);
        if (context == 0)
        {
            llama_model_free(model);
            throw new InvalidOperationException("llama.cpp could not create a context");
        }

        return new LlamaEmbedder(spec, model, context, addEos);
    }

    private static void Init(string libraries)
    {
        lock (InitLock)
        {
            if (_initialized)
            {
                return;
            }

            var commit = Marshal.PtrToStringUTF8((nint)ggml_commit()) ?? "";
            if (!commit.StartsWith(Pinned, StringComparison.Ordinal))
            {
                throw new InvalidOperationException(
                    $"llama.cpp commit {commit} is not the pinned {Pinned}; its param structs may differ"
                );
            }

            llama_log_set(&Log, null);
            llama_backend_init();

            // The build ships one CPU backend per instruction set. Load the best one this CPU runs, as
            // ggml_backend_load_all does, without loading the GPU backends.
            var best = Directory
                .EnumerateFiles(libraries, "ggml-cpu*.dll")
                .Select(path => (Path: path, Score: Score(path)))
                .MaxBy(candidate => candidate.Score);
            if (best.Score <= 0 || ggml_backend_load(best.Path) == 0)
            {
                throw new InvalidOperationException($"no ggml CPU backend in {libraries} runs on this CPU");
            }

            _initialized = true;
        }
    }

    private static int Score(string path)
    {
        var library = NativeLibrary.Load(path);
        try
        {
            return NativeLibrary.TryGetExport(library, "ggml_backend_score", out var score)
                ? ((delegate* unmanaged<int>)score)()
                : 0;
        }
        finally
        {
            NativeLibrary.Free(library);
        }
    }

    [UnmanagedCallersOnly]
    private static void Log(int level, byte* text, void* userData)
    {
        // GGML_LOG_LEVEL_ERROR; llama.cpp logs every load at INFO.
        if (level == 4)
        {
            Console.Error.Write(Marshal.PtrToStringUTF8((nint)text));
        }
    }

    /// <summary>BOS, the text, then EOS if asked; truncated like <see cref="Embedder.Encode" />.</summary>
    public int[] Tokenize(string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var ids = new int[bytes.Length + 2];
        int count;
        fixed (byte* utf8 = bytes)
        fixed (int* tokens = ids)
        {
            tokens[0] = _bos;
            count = llama_tokenize(_vocab, utf8, bytes.Length, tokens + 1, bytes.Length, false, false);
        }

        if (count < 0)
        {
            throw new InvalidOperationException($"llama_tokenize returned {count}");
        }

        count++;
        if (AddEos)
        {
            ids[count++] = _eos;
        }

        if (count > Spec.MaxTokens)
        {
            count = Spec.MaxTokens;
            ids[count - 1] = Spec.SepId;
        }

        return ids[..count];
    }

    public float[] EmbedQuery(string query)
    {
        return Embed(Tokenize(Spec.QueryPrefix + query));
    }

    public float[] Embed(int[] ids)
    {
        var vector = new float[Dim];
        lock (_lock)
        {
            fixed (int* tokens = ids)
            {
                var status = llama_encode(_context, new Batch { NTokens = ids.Length, Token = tokens });
                if (status != 0)
                {
                    throw new InvalidOperationException($"llama_encode returned {status}");
                }
            }

            new ReadOnlySpan<float>(llama_get_embeddings_seq(_context, 0), Dim).CopyTo(vector);
        }

        double sum = 0;
        foreach (var x in vector)
        {
            sum += (double)x * x;
        }

        var norm = Math.Sqrt(sum);
        for (var i = 0; i < vector.Length; i++)
        {
            vector[i] = (float)(vector[i] / norm);
        }

        return vector;
    }
}
