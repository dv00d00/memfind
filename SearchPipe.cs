using System.IO.Pipes;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace MemFind;

internal sealed record ChatRequest(
    [property: JsonPropertyName("query")] string Query,
    [property: JsonPropertyName("k")] int K = 5);

internal sealed record ChatReply(
    [property: JsonPropertyName("hits")] ChatHit[]? Hits = null,
    [property: JsonPropertyName("error"), JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? Error = null);

/// <summary>One UTF-8 JSON line each way. The host, never the request, selects the store.</summary>
internal static class SearchPipe
{
    private const int MaxBytes = 16 * 1024;

    internal static string StoreKey(string store)
    {
        var path = Path.TrimEndingDirectorySeparator(Path.GetFullPath(store));
        if (OperatingSystem.IsWindows())
            path = path.ToUpperInvariant();
        return ContentHash.Utf8(path)[..16];
    }

    internal static void Start(string vectorPipe, string store, Embedder model, bool gpu, Action touch)
    {
        var name = $"search-v1-{(gpu ? "gpu" : "cpu")}-{vectorPipe}";
        for (var i = 0; i < 2; i++)
            _ = Listen(name, store, model, touch);
    }

    private static async Task Listen(string name, string store, Embedder model, Action touch)
    {
        // Private to this listener. QueryVectors is process-wide and cannot hold per-request data.
        Dictionary<ModelSpec, Task<Embedder>> sessions = new() { [model.Spec] = Task.FromResult(model) };
        var buffer = new byte[MaxBytes];
        while (true)
        {
            try
            {
                using var pipe = new NamedPipeServerStream(name, PipeDirection.InOut, 2,
                    PipeTransmissionMode.Byte, PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
                await pipe.WaitForConnectionAsync();
                using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(5));
                ChatReply reply;
                try
                {
                    var request = await ReadRequest(pipe, buffer, deadline.Token);
                    touch();
                    var hits = ChatIndex.Hits(store, [model.Spec], request.Query, request.K, sessions, lexical: true);
                    reply = hits is null ? new(Error: "index_unavailable") : new(hits.Select(ChatIndex.ToHit).ToArray());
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
                await JsonSerializer.SerializeAsync(pipe, reply, Ctx.Default.ChatReply, deadline.Token);
                await pipe.WriteAsync("\n"u8.ToArray(), deadline.Token);
            }
            catch (OperationCanceledException) { }
            catch (IOException) { await Task.Delay(50); }
        }
    }

    internal static async Task<ChatRequest> ReadRequest(Stream stream, byte[] buffer, CancellationToken token)
    {
        var used = 0;
        while (used < buffer.Length)
        {
            var n = await stream.ReadAsync(buffer.AsMemory(used), token);
            if (n == 0)
                break;
            var end = Array.IndexOf(buffer, (byte)'\n', used, n);
            if (end >= 0)
            {
                var request = JsonSerializer.Deserialize(buffer.AsSpan(0, end), Ctx.Default.ChatRequest);
                if (request is null || string.IsNullOrWhiteSpace(request.Query) || request.K is < 1 or > 100)
                    break;
                return request;
            }
            used += n;
        }
        throw new JsonException("Expected a bounded JSONL search request.");
    }
}
