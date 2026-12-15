using System.Text.Json;
using System.Text.Json.Serialization;
using GemmaCpu;

namespace GemmaCpuCheck;

/// <summary>
///     The test inputs: prompts as memfind tokenises them (GEMMA_PROMPTS, a JSON list of strings, else the
///     sentences below), and fixed lengths of random ids.
/// </summary>
internal static class Inputs
{
    public static readonly string ModelDir = Environment.GetEnvironmentVariable("GEMMA_MODEL_DIR")
        ?? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "memfind", "embeddinggemma-300m-int8");

    public static string OnnxPath => Path.Combine(ModelDir, "model_quantized.onnx");

    public static string? PromptsPath => Environment.GetEnvironmentVariable("GEMMA_PROMPTS");

    public static readonly int[] FixedLengths = [23, 256, 512];

    public static readonly string[] Sentences =
    [
        "how do I rebuild the search index",
        "Why does the build fail with a missing reference after I renamed the project folder?",
        "notes on the database migration we discussed last week",
        "The quick brown fox jumps over the lazy dog while the farmer counts his sheep in the evening light.",
        "Which configuration file controls the timeout for background jobs, and what is its default value?",
        "résumé, naïve café: unicode text with accents and an emoji 🙂 in it",
        "Summarise the steps to set up a development machine: install the SDK, clone the repository, restore "
            + "packages, run the tests, and start the local server on port 8080.",
        string.Concat(Enumerable.Repeat("A long query that is repeated until it passes the token limit. ", 80)),
    ];

    public static List<int[]> Prompts()
    {
        // The bench children read ids the parent wrote, so no child holds the tokenizer in its memory.
        var idsPath = Environment.GetEnvironmentVariable("GEMMA_IDS");
        if (idsPath != null)
        {
            return JsonSerializer.Deserialize(File.ReadAllText(idsPath), PromptJson.Default.ListInt32Array)!;
        }

        var tok = new QueryTokenizer(Path.Combine(ModelDir, "tokenizer.model"));
        var prompts = PromptsPath is { } path ? JsonSerializer.Deserialize(File.ReadAllText(path), PromptJson.Default.ListString)! : [.. Sentences];
        return prompts.Select(tok.Encode).ToList();
    }

    /// <summary>BOS, then uniform random ids; the seed is the length, so every run sees the same ids.</summary>
    public static int[] RandomIds(int length)
    {
        var rng = new Random(length);
        var ids = new int[length];
        ids[0] = 2;
        for (var i = 1; i < length; i++)
        {
            ids[i] = rng.Next(3, GemmaModel.Vocab);
        }

        return ids;
    }

    public static (double Cos, double MaxAbs) Compare(float[] a, float[] b)
    {
        double dot = 0,
            na = 0,
            nb = 0,
            max = 0;
        for (var i = 0; i < a.Length; i++)
        {
            dot += (double)a[i] * b[i];
            na += (double)a[i] * a[i];
            nb += (double)b[i] * b[i];
            max = Math.Max(max, Math.Abs(a[i] - b[i]));
        }

        return (dot / Math.Sqrt(na * nb), max);
    }
}

[JsonSerializable(typeof(List<string>))]
[JsonSerializable(typeof(List<int[]>))]
internal sealed partial class PromptJson : JsonSerializerContext;
