// llama.cpp spike, not used by memfind yet; see tests/EmbedBench.

using System.Runtime.InteropServices;

namespace MemFind.Search.Llama;

/// <summary>
///     The llama.cpp C API that <see cref="LlamaEmbedder" /> uses, bound to one build: b13095 (commit
///     de96f03cdc2114d6f00a2eae251e8ec800957907, include/llama.h). The two param structs change between
///     builds, so <see cref="Pinned" /> refuses any other ggml commit.
/// </summary>
internal static unsafe partial class LlamaNative
{
    public const string Pinned = "de96f03";

    private const string Llama = "llama";
    private const string Ggml = "ggml";
    private const string GgmlBase = "ggml-base";

    public const int PoolingMean = 1;

    // llama.h b13095 lines 331-368. 80 bytes on x64.
    [StructLayout(LayoutKind.Sequential)]
    public struct ModelParams
    {
        public nint Devices;
        public nint TensorBuftOverrides;
        public int NGpuLayers;
        public int SplitMode;
        public int LoadMode;
        public int LazyMode;
        public int MainGpu;
        public nint TensorSplit;
        public nint ProgressCallback;
        public nint ProgressCallbackUserData;
        public nint KvOverrides;
        public byte VocabOnly;
        public byte CheckTensors;
        public byte UseExtraBufts;
        public byte NoHost;
        public byte NoAlloc;
        public byte LoadMtp;
    }

    // llama.h b13095 lines 377-439. 176 bytes on x64.
    [StructLayout(LayoutKind.Sequential)]
    public struct ContextParams
    {
        public uint NCtx;
        public uint NBatch;
        public uint NUbatch;
        public uint NSeqMax;
        public uint NRsSeq;
        public uint NOutputsMax;
        public uint NOutputsMaxPerSeq;
        public int NThreads;
        public int NThreadsBatch;
        public int CtxType;
        public int RopeScalingType;
        public int PoolingType;
        public int AttentionType;
        public int FlashAttnType;
        public float RopeFreqBase;
        public float RopeFreqScale;
        public float YarnExtFactor;
        public float YarnAttnFactor;
        public float YarnBetaFast;
        public float YarnBetaSlow;
        public uint YarnOrigCtx;
        public nint CbEval;
        public nint CbEvalUserData;
        public int TypeK;
        public int TypeV;
        public nuint MoeCacheSize;
        public float MoeCacheCpuShare;
        public nint AbortCallback;
        public nint AbortCallbackData;
        public byte Embeddings;
        public byte OffloadKqv;
        public byte NoPerf;
        public byte OpOffload;
        public byte SwaFull;
        public byte KvUnified;
        public nint Samplers;
        public nuint NSamplers;
        public nint CtxOther;
    }

    // llama.h b13095 lines 275-284 (deprecated there, still exported).
    [StructLayout(LayoutKind.Sequential)]
    public struct Batch
    {
        public int NTokens;
        public int* Token;
        public float* Embd;
        public int* Pos;
        public int* NSeqId;
        public int** SeqId;
        public sbyte* Logits;
    }

    [LibraryImport(GgmlBase)]
    public static partial byte* ggml_commit();

    [LibraryImport(Ggml, StringMarshalling = StringMarshalling.Utf8)]
    public static partial nint ggml_backend_load(string path);

    [LibraryImport(Llama)]
    public static partial void llama_backend_init();

    [LibraryImport(Llama)]
    public static partial void llama_log_set(delegate* unmanaged<int, byte*, void*, void> callback, void* userData);

    [LibraryImport(Llama)]
    public static partial ModelParams llama_model_default_params();

    [LibraryImport(Llama)]
    public static partial ContextParams llama_context_default_params();

    [LibraryImport(Llama, StringMarshalling = StringMarshalling.Utf8)]
    public static partial nint llama_model_load_from_file(string path, ModelParams parameters);

    [LibraryImport(Llama)]
    public static partial nint llama_init_from_model(nint model, ContextParams parameters);

    [LibraryImport(Llama)]
    public static partial void llama_free(nint context);

    [LibraryImport(Llama)]
    public static partial void llama_model_free(nint model);

    [LibraryImport(Llama)]
    public static partial nint llama_model_get_vocab(nint model);

    [LibraryImport(Llama)]
    public static partial int llama_model_n_embd_out(nint model);

    [LibraryImport(Llama)]
    public static partial int llama_vocab_bos(nint vocab);

    [LibraryImport(Llama)]
    public static partial int llama_vocab_eos(nint vocab);

    [LibraryImport(Llama)]
    public static partial int llama_tokenize(
        nint vocab,
        byte* text,
        int textLength,
        int* tokens,
        int maxTokens,
        [MarshalAs(UnmanagedType.U1)] bool addSpecial,
        [MarshalAs(UnmanagedType.U1)] bool parseSpecial
    );

    [LibraryImport(Llama)]
    public static partial int llama_encode(nint context, Batch batch);

    [LibraryImport(Llama)]
    public static partial float* llama_get_embeddings_seq(nint context, int seqId);
}
