using System.Buffers;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using MemFind.Chats;
using MemFind.Memories;
using MemFind.Search;
using Microsoft.ML.OnnxRuntime;
using Index = MemFind.Memories.Index;

namespace MemFind.PromptHook;

/// <summary>Advisory prompt context. Missing data, errors and timeout leave the prompt unchanged.</summary>
internal static class ContextHook
{
    internal const int MaxContext = 3000;

    // Candidates per source; the gate, exclusions and dedup then keep k of them.
    internal const int Candidates = 64;

    internal const string Header =
        "memfind: memories, past chats and subagent chats matching this prompt - Read the "
        + "relevant ones before searching the filesystem; source is the second column (memory = curated store, "
        + "chat = main session, agent = subagent transcript whose \"user\" is the brief); chat and agent hits are "
        + "speculative (`memfind show <path:line> -c 3` for context):";

    public static int Run(string store, ModelSpec[] specs, RecencyOptions recency, int k, int budgetMs, Stream stdout, bool lexical = false, bool hostGpu = false)
    {
        // The host's timeout starts before the runtime does; charge startup against the budget.
        var remaining = TimeSpan.FromMilliseconds(budgetMs) - (DateTime.Now - Process.GetCurrentProcess().StartTime);
        var deadline = Environment.TickCount64 + (long)remaining.TotalMilliseconds;
        Console.SetError(TextWriter.Null);
        var work = Task.Run(() => Context(store, specs, recency, k, lexical, hostGpu, deadline));
        try
        {
            if (remaining > TimeSpan.Zero && work.Wait(remaining) && work.Result.Output is { Length: > 0 } output)
            {
                stdout.Write(output);
                stdout.Flush();
            }
        }
        catch (Exception)
        {
            // Retrieval is optional. Never emit a partial context or block the user on failure.
        }

        if (!work.IsCompleted)
        {
            Environment.Exit(0);
        }

        // The transcript's earlier turns are complete by now. A detached backfill records their hits, so the
        // hook's exit never waits on the transcript read or on a locked hits.db.
        if (
            work.IsCompletedSuccessfully
            && work.Result.Transcript is { Length: > 0 } transcript
            && deadline > Environment.TickCount64
            && Directory.Exists(Path.Combine(store, ".memfind"))
        )
        {
            var clock = Stopwatch.StartNew();
            try
            {
                QueryHost.Detach([
                    "--store",
                    store,
                    "--claude-projects",
                    Paths.ClaudeProjects,
                    "--codex-sessions",
                    Paths.CodexSessions,
                    "--transcript",
                    transcript,
                    "backfill-hits",
                ]);
            }
            catch (Exception)
            {
                // Recording is optional; a later prompt or backfill-hits picks up whatever is missed.
            }

            // Context already wrote this prompt's path= line; the spawn cost gets a line of its own.
            try
            {
                if (Environment.GetEnvironmentVariable("MEMFIND_HOOK_LOG") is { Length: > 0 } log)
                {
                    File.AppendAllText(log, $"{DateTime.Now:O} hits={clock.Elapsed.TotalMilliseconds:0.0}\n");
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        }

        return 0;
    }

    /// <summary>
    ///     A turn the harness wrote, not the user: a background-task notification or a subagent's report. Claude Code
    ///     submits these through UserPromptSubmit too, and recall on their text is noise.
    /// </summary>
    internal static bool HarnessMade(string prompt)
    {
        var head = prompt.AsSpan(0, Math.Min(prompt.Length, 400));
        return head.Contains("<task-notification>", StringComparison.Ordinal)
            || head.Contains("<agent-message from=", StringComparison.Ordinal)
            || head.TrimStart().StartsWith("[SYSTEM NOTIFICATION", StringComparison.Ordinal);
    }

    private static (byte[]? Output, string Transcript) Context(string store, ModelSpec[] specs, RecencyOptions recency, int k, bool lexical, bool hostGpu, long deadline)
    {
        // Runs on the work task, so an open stdin is bounded by the caller's deadline.
        string input;
        using (var reader = new StreamReader(Console.OpenStandardInput(), Encoding.UTF8))
        {
            input = reader.ReadToEnd();
        }

        // Run records the hits of the transcript's earlier turns even when this prompt gets no context.
        string transcript;
        using (var document = JsonDocument.Parse(input))
        {
            var evt = document.RootElement;
            transcript = Get(evt, "hook_event_name") == "UserPromptSubmit" ? Get(evt, "transcript_path") : "";
            if (Query(evt) is null)
            {
                return (null, transcript);
            }
        }

        // MEMFIND_HOOK_HOST=off computes everything in this process, e.g. to compare against the host's output.
        var host = Environment.GetEnvironmentVariable("MEMFIND_HOOK_HOST") != "off";
        var path = "local";
        var allowLocalQueries = OperatingSystem.IsWindows();
        try
        {
            if (
                host
                && specs.Length == 1
                && QueryHost.Context(specs[0], hostGpu, new QueryHost.ContextRequest(input, Path.GetFullPath(store), k, Candidates, lexical, recency), deadline) is { } served
            )
            {
                path = "host-context";
                return (served, transcript);
            }

            Embedder.AllowDownloads = false;
            Embedder.AllowLocalQueries = allowLocalQueries;
            var output = Output(input, store, specs, recency, k, Candidates, lexical, (query, embedders) =>
            {
                foreach (var spec in specs)
                {
                    // A host this hook just started is not listening yet.
                    if (host && QueryHost.StartStatus(spec) is null && QueryHost.Served(store, spec, query, hostGpu) is { } vector)
                    {
                        Embedder.QueryVectors[spec] = vector;
                    }
                }

                if (allowLocalQueries)
                {
                    if (Embedder.QueryVectors.Count < specs.Length)
                    {
                        // ONNX Runtime writes directly to stderr, including during process exit.
                        OrtEnv.Instance().EnvLogLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_FATAL;
                    }

                    // Prepared guarantees an index per model, so every load can start now and overlap.
                    foreach (var spec in specs)
                    {
                        Embedder.Preload(embedders, spec);
                    }
                }
                else
                {
                    // On Unix, native ONNX shutdown can race a local load when the hook exits.
                    foreach (var spec in specs)
                    {
                        if (Embedder.QueryVectors.ContainsKey(spec))
                        {
                            continue;
                        }

                        if (!host || QueryHost.Served(store, spec, query, hostGpu, deadline) is not { } vector)
                        {
                            return false;
                        }

                        Embedder.QueryVectors[spec] = vector;
                    }
                }

                return true;
            });
            return (output, transcript);
        }
        finally
        {
            try
            {
                if (Environment.GetEnvironmentVariable("MEMFIND_HOOK_LOG") is { Length: > 0 } log)
                {
                    var fallback = allowLocalQueries ? "local" : "unavailable";
                    var models =
                        path == "local"
                            ? " " + string.Join(' ', specs.Select(s => $"{s.Key}={(QueryHost.StartStatus(s) ?? (Embedder.QueryVectors.ContainsKey(s) ? "host" : fallback))}"))
                            : "";
                    File.AppendAllText(log, $"{DateTime.Now:O} path={path}{models} ms={(DateTime.Now - Process.GetCurrentProcess().StartTime).TotalMilliseconds:0}\n");
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        }
    }

    /// <summary>The prompt to search for, or null when the event is not a prompt worth recalling for.</summary>
    private static string? Query(JsonElement evt)
    {
        var prompt = Get(evt, "prompt");
        if (Get(evt, "hook_event_name") != "UserPromptSubmit" || HarnessMade(prompt) || prompt.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length < 3)
        {
            return null;
        }

        // Never cut a surrogate pair: the host only accepts well-formed UTF-16.
        return prompt.Length > 2000 ? prompt[..(char.IsHighSurrogate(prompt[1999]) ? 1999 : 2000)] : prompt;
    }

    /// <summary>
    ///     The hook's stdout for one hook event (empty when nothing qualifies), in the hook process or the serve host.
    ///     <paramref name="vectors" /> supplies each model's query vector through <see cref="Embedder.QueryVectors" />
    ///     or a load into its dictionary; false gives up.
    /// </summary>
    internal static byte[] Output(
        string input,
        string store,
        ModelSpec[] specs,
        RecencyOptions recency,
        int k,
        int candidates,
        bool lexical,
        Func<string, Dictionary<ModelSpec, Task<Embedder>>, bool> vectors
    )
    {
        using var document = JsonDocument.Parse(input);
        var evt = document.RootElement;
        if (Query(evt) is not { } query)
        {
            return [];
        }

        var cache = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "memfind");
        if (!Prepared(cache, store, specs))
        {
            return [];
        }

        var embedders = new Dictionary<ModelSpec, Task<Embedder>>();
        try
        {
            if (!vectors(query, embedders))
            {
                return [];
            }

            // With --fts the BM25 leg only reorders: a hit still needs a model cosine above its floor.
            var memories = Index.Hits(store, specs[0], query, candidates, embedders, lexical) ?? [];
            var chats = ChatIndex.Hits(store, specs[0], query, candidates, embedders, lexical) ?? [];
            if (BuildContext(evt, memories, chats, specs, recency, k) is not { } context)
            {
                return [];
            }

            var buffer = new ArrayBufferWriter<byte>();
            using (var writer = new Utf8JsonWriter(buffer, new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }))
            {
                writer.WriteStartObject();
                writer.WriteStartObject("hookSpecificOutput");
                writer.WriteString("hookEventName", "UserPromptSubmit");
                writer.WriteString("additionalContext", context);
                writer.WriteEndObject();
                writer.WriteEndObject();
            }

            return buffer.WrittenSpan.ToArray();
        }
        finally
        {
            Embedder.DisposeAll(embedders);
        }
    }

    internal static bool Prepared(string cache, string store, ModelSpec[] specs)
    {
        if (!SearchDatabase.Exists(store) || specs.Any(spec => spec.Files.Any(file => !Ready(Path.Combine(cache, spec.Name, file.File)))))
        {
            return false;
        }

        using var db = SearchDatabase.Open(store, false);
        return SearchDatabase.Ready(db) && specs.All(spec => Index.Ready(db, spec) || ChatIndex.Ready(db, spec));
    }

    private static bool Ready(string file)
    {
        return File.Exists(file) && new FileInfo(file).Length > 0;
    }

    // The gate is each model's cosine against its own floor; RRF scores are only for ordering.
    internal static double? Similarity(float score, List<RankFusion.Leg>? legs, ModelSpec[] specs)
    {
        if (legs is null)
        {
            return specs.Length == 1 && score >= specs[0].Floor ? score : null;
        }

        double? best = null;
        foreach (var leg in legs)
        {
            var spec = specs.FirstOrDefault(m => m.Key == leg.Model);
            if (spec is not null && leg.Score >= spec.Floor && (best is null || leg.Score > best))
            {
                best = leg.Score;
            }
        }

        return best;
    }

    internal static double Rank(double score, DateTimeOffset? timestamp, RecencyOptions recency, DateTimeOffset now)
    {
        var ageDays = timestamp is { } ts ? Math.Max(0, (now - ts).TotalDays) : double.PositiveInfinity;
        return score + recency.Boost / Math.Sqrt(1 + 3 * ageDays / recency.HalfLifeDays);
    }

    internal static string? BuildContext(
        JsonElement evt,
        List<(IndexItem Item, float Score, List<RankFusion.Leg>? Legs)> memories,
        List<(ChatIndex.Row Row, float Score, List<RankFusion.Leg>? Legs)> chats,
        ModelSpec[] specs,
        RecencyOptions recency,
        int k,
        DateTimeOffset? now = null
    )
    {
        var clock = now ?? DateTimeOffset.UtcNow;
        var session = Get(evt, "session_id");
        var transcript = Get(evt, "transcript_path");
        var bodies = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var lines = new List<string>();

        var count = 0;
        foreach (var (item, similarity) in Gated(memories, null, specs, recency, clock))
        {
            if (count == k)
            {
                break;
            }

            if (!bodies.Add(Collapse(item.Description.Length > 0 ? item.Description : item.Title)))
            {
                continue;
            }

            // Codex memory passages are chunks of a longer file: anchor and shorten them like chat text.
            lines.Add(
                item.Line > 0
                    ? $"  {similarity:0.00}  memory  {item.File}:{item.Line}  {item.Title} - {Shorten(item.Description)}"
                    : $"  {similarity:0.00}  memory  {item.File}  {item.Title} - {item.Description}"
            );
            count++;
        }

        count = 0;
        foreach (var (row, similarity) in Gated(chats, row => Timestamp(row.Ts), specs, recency, clock))
        {
            if (count == k)
            {
                break;
            }

            if (
                (session.Length > 0 && row.Session == session)
                || (transcript.Length > 0 && Paths.Comparer.Equals(Path.GetFullPath(row.Path), Path.GetFullPath(transcript)))
                || !bodies.Add(Collapse(row.Text))
            )
            {
                continue;
            }

            var date = Timestamp(row.Ts)?.ToString("yyyy-MM-dd") ?? row.Ts;
            lines.Add($"  {similarity:0.00}  {row.Source, -6}  {row.Path}:{row.Line}  {date} {row.Role} [{row.Cwd}] - {Shorten(row.Text)}");
            count++;
        }

        var context = new StringBuilder(Header);
        var kept = 0;
        foreach (var line in lines)
        {
            if (context.Length + 1 + line.Length > MaxContext)
            {
                continue;
            }

            context.Append('\n').Append(line);
            kept++;
        }

        return kept == 0 ? null : context.ToString();
    }

    private static IEnumerable<(T Hit, double Similarity)> Gated<T>(
        List<(T Hit, float Score, List<RankFusion.Leg>? Legs)> hits,
        Func<T, DateTimeOffset?>? timestamp,
        ModelSpec[] specs,
        RecencyOptions recency,
        DateTimeOffset now
    )
    {
        return hits.OrderByDescending(h => h.Score)
            // Single-model chat ranks use one RRF leg, assigned before the relevance gate.
            .Select(
                (h, i) => (h.Hit, Similarity: Similarity(h.Score, h.Legs, specs), Score: timestamp is not null && h.Legs is null ? 1d / (RankFusion.RrfK + i + 1) : h.Score)
            )
            .Where(h => h.Similarity is not null)
            .OrderByDescending(h => timestamp is null ? h.Score : Rank(h.Score, timestamp(h.Hit), recency, now))
            .Select(h => (h.Hit, h.Similarity!.Value));
    }

    private static DateTimeOffset? Timestamp(string ts)
    {
        return DateTimeOffset.TryParse(ts, CultureInfo.InvariantCulture, DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal, out var parsed) ? parsed : null;
    }

    private static string Collapse(string text)
    {
        return string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }

    private static string Shorten(string text)
    {
        text = Collapse(text);
        // A lone high surrogate would make the JSON writer throw and drop the whole context.
        return text.Length > 160 ? text[..(char.IsHighSurrogate(text[159]) ? 159 : 160)] + "..." : text;
    }

    private static string Get(JsonElement element, string name)
    {
        return element.ValueKind == JsonValueKind.Object && element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? ""
            : "";
    }
}
