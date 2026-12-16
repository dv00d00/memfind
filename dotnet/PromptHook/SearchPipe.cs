using System.IO.Pipes;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using MemFind.Chats;
using MemFind.Search;

namespace MemFind.PromptHook;

internal sealed record ChatRequest([property: JsonPropertyName("query")] string Query, [property: JsonPropertyName("k")] int K = 5);

internal sealed record ChatReply(
    [property: JsonPropertyName("hits")] ChatHit[]? Hits = null,
    [property: JsonPropertyName("error"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Error = null
);

/// <summary>One UTF-8 JSON line each way. The host, never the request, selects the store.</summary>
internal static class SearchPipe
{
    private const int MaxBytes = 16 * 1024;

    internal static string StoreKey(string store)
    {
        var path = Path.TrimEndingDirectorySeparator(Path.GetFullPath(store));
        if (OperatingSystem.IsWindows())
        {
            path = path.ToUpperInvariant();
        }

        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(path)))[..16];
    }

    internal static void Start(string vectorPipe, string store, ModelSpec spec, bool gpu, IQueryEmbedder model, Action touch)
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        var name = $"search-v1-{(gpu ? "gpu" : "cpu")}-{vectorPipe}";
        // Keep tokenizers on a fixed number of threads, as in the hook host.
        for (var i = 0; i < 2; i++)
        {
            new Thread(() => Listen(name, store, spec, model, touch)) { IsBackground = true }.Start();
        }
    }

    private static void Listen(string name, string store, ModelSpec spec, IQueryEmbedder model, Action touch)
    {
        var buffer = new byte[MaxBytes];
        while (true)
        {
            try
            {
                using var pipe = new NamedPipeServerStream(name, PipeDirection.InOut, 2, PipeTransmissionMode.Byte, PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
                pipe.WaitForConnection();
                using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                ChatReply reply;
                try
                {
                    var request = ReadRequest(pipe, buffer, deadline.Token).GetAwaiter().GetResult();
                    touch();
                    reply = Search(store, spec, model, request);
                    touch();
                }
                catch (JsonException)
                {
                    reply = new(Error: "invalid_request");
                }
                catch (Exception ex) when (ex is not OperationCanceledException)
                {
                    reply = new(Error: "search_failed");
                }
                JsonSerializer.SerializeAsync(pipe, reply, Ctx.Default.ChatReply, deadline.Token).GetAwaiter().GetResult();
                pipe.WriteAsync("\n"u8.ToArray(), deadline.Token).AsTask().GetAwaiter().GetResult();
            }
            catch (OperationCanceledException) { }
            catch (IOException)
            {
                Thread.Sleep(50);
            }
            catch (UnauthorizedAccessException)
            {
                return;
            }
        }
    }

    private static ChatReply Search(string store, ModelSpec spec, IQueryEmbedder model, ChatRequest request)
    {
        // QueryVectors is thread-local. Keep the lookup and cleanup on this thread.
        lock (model)
        {
            Embedder.QueryVectors[spec] = model.EmbedQuery(request.Query);
        }

        try
        {
            var hits = ChatIndex.Hits(store, spec, request.Query, request.K, [], lexical: true);
            return hits is null ? new(Error: "index_unavailable") : new(hits.Select(ChatIndex.ToHit).ToArray());
        }
        finally
        {
            Embedder.QueryVectors.Remove(spec);
        }
    }

    internal static async Task<ChatRequest> ReadRequest(Stream stream, byte[] buffer, CancellationToken token)
    {
        var used = 0;
        while (used < buffer.Length)
        {
            var n = await stream.ReadAsync(buffer.AsMemory(used), token);
            if (n == 0)
            {
                break;
            }
            var end = Array.IndexOf(buffer, (byte)'\n', used, n);
            if (end >= 0)
            {
                var request = JsonSerializer.Deserialize(buffer.AsSpan(0, end), Ctx.Default.ChatRequest);
                if (request is null || string.IsNullOrWhiteSpace(request.Query) || request.K is < 1 or > 100)
                {
                    break;
                }
                return request;
            }
            used += n;
        }
        throw new JsonException("Expected a bounded JSONL search request.");
    }
}
