using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using MemFind.Chats;
using MemFind.Memories;
using MemFind.Search;
using Index = MemFind.Memories.Index;

namespace MemFind.PromptHook;

/// <summary>Advisory prompt context. Missing data, errors and timeout leave the prompt unchanged.</summary>
internal static partial class ContextHook
{
    internal const int MaxContext = 3000;

    // Candidates per source; the gate, exclusions and dedup then keep k of them.
    private const int Candidates = 64;

    internal const string Header =
        "memfind: memories, past chats and subagent chats matching this prompt - Read the "
        + "relevant ones before searching the filesystem; source is the second column (memory = curated store, "
        + "chat = main session, agent = subagent transcript whose \"user\" is the brief); chat and agent hits are "
        + "speculative (`memfind show <path:line> -c 3` for context):";

    private const uint DetachedProcess = 0x8;
    private const uint CreateNewProcessGroup = 0x200;

    private const int PipeInstances = 4;

    // Only reached when the pipe exists, i.e. while every instance is busy.
    private const int ConnectMs = 100;

    private const int ReplyMs = 1000;

    // Strict: a lone surrogate must not reach the host as U+FFFD and embed a different text.
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);
    private static readonly Dictionary<ModelSpec, string> Started = [];

    public static int Run(
        string store,
        ModelSpec[] specs,
        RecencyOptions recency,
        int k,
        int budgetMs,
        Stream stdout,
        bool lexical = false,
        bool hostGpu = false
    )
    {
        // The host's timeout starts before the runtime does; charge startup against the budget.
        var remaining =
            TimeSpan.FromMilliseconds(budgetMs)
            - (DateTime.Now - Process.GetCurrentProcess().StartTime);
        Console.SetError(TextWriter.Null);
        var work = Task.Run(() => Context(store, specs, recency, k, lexical, hostGpu));
        try
        {
            if (remaining > TimeSpan.Zero && work.Wait(remaining) && work.Result is { } context)
            {
                using var writer = new Utf8JsonWriter(
                    stdout,
                    new JsonWriterOptions { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping }
                );
                writer.WriteStartObject();
                writer.WriteStartObject("hookSpecificOutput");
                writer.WriteString("hookEventName", "UserPromptSubmit");
                writer.WriteString("additionalContext", context);
                writer.WriteEndObject();
                writer.WriteEndObject();
                writer.Flush();
                stdout.Flush();
            }
        }
        catch (Exception)
        {
            // Retrieval is optional. Never emit a partial context or block the user on failure.
        }

        if (!work.IsCompleted)
        {
            // A model load may still be inside ONNX Runtime: skip runtime shutdown and unload entirely.
            try
            {
                if (OperatingSystem.IsWindows())
                {
                    TerminateProcess(GetCurrentProcess(), 0);
                }
                else
                {
                    _exit(0);
                }
            }
            catch (Exception)
            {
                // A missing libc binding must still end the process with exit code 0.
            }

            Environment.Exit(0);
        }

        return 0;
    }

    [LibraryImport("kernel32.dll")]
    private static partial nint GetCurrentProcess();

    [LibraryImport("kernel32.dll")]
    private static partial int TerminateProcess(nint process, uint exitCode);

    [LibraryImport("libc")]
    private static partial void _exit(int status);

    [LibraryImport(
        "kernel32.dll",
        EntryPoint = "CreateProcessW",
        StringMarshalling = StringMarshalling.Utf16
    )]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CreateProcess(
        string? application,
        char[] commandLine,
        nint processAttributes,
        nint threadAttributes,
        [MarshalAs(UnmanagedType.Bool)] bool inheritHandles,
        uint flags,
        nint environment,
        string? directory,
        in StartupInfo startup,
        out ProcessInformation information
    );

    [LibraryImport("kernel32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool CloseHandle(nint handle);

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

    private static string? Context(
        string store,
        ModelSpec[] specs,
        RecencyOptions recency,
        int k,
        bool lexical,
        bool hostGpu
    )
    {
        // Runs on the work task, so an open stdin is bounded by the caller's deadline.
        string input;
        using (var reader = new StreamReader(Console.OpenStandardInput(), Encoding.UTF8))
        {
            input = reader.ReadToEnd();
        }

        using var document = JsonDocument.Parse(input);
        var evt = document.RootElement;
        var prompt = Get(evt, "prompt");
        if (
            Get(evt, "hook_event_name") != "UserPromptSubmit"
            || HarnessMade(prompt)
            || prompt.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries).Length < 3
        )
        {
            return null;
        }

        var cache = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "memfind"
        );
        if (!Prepared(cache, store, specs))
        {
            return null;
        }

        Embedder.AllowDownloads = false;
        // Never cut a surrogate pair: the host only accepts well-formed UTF-16.
        var query =
            prompt.Length > 2000
                ? prompt[..(char.IsHighSurrogate(prompt[1999]) ? 1999 : 2000)]
                : prompt;
        var embedders = new Dictionary<ModelSpec, Task<Embedder>>();
        try
        {
            foreach (var spec in specs)
            {
                if (Served(spec, query, hostGpu) is { } vector)
                {
                    Embedder.QueryVectors[spec] = vector;
                }
            }

            // Prepared guarantees an index per model, so every load can start now and overlap.
            foreach (var spec in specs)
            {
                Embedder.Preload(embedders, spec);
            }

            // With --fts the BM25 leg only reorders: a hit still needs a model cosine above its floor.
            var memories = Index.Hits(store, specs, query, Candidates, embedders, lexical) ?? [];
            var chats = ChatIndex.Hits(store, specs, query, Candidates, embedders, lexical) ?? [];
            return BuildContext(evt, memories, chats, specs, recency, k);
        }
        finally
        {
            Embedder.DisposeAll(embedders);
            try
            {
                if (Environment.GetEnvironmentVariable("MEMFIND_HOOK_LOG") is { Length: > 0 } log)
                {
                    File.AppendAllText(
                        log,
                        string.Create(
                            CultureInfo.InvariantCulture,
                            $"{DateTime.Now:O} {string.Join(' ', specs.Select(s => $"{s.Key}={(Embedder.QueryVectors.ContainsKey(s) ? "host" : Started.GetValueOrDefault(s) ?? "local")}"))} ms={(DateTime.Now - Process.GetCurrentProcess().StartTime).TotalMilliseconds:0}\n"
                        )
                    );
                }
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException) { }
        }
    }

    // A host from another exe, other model files, another --threads or device has another name, so the hook never sees it.
    internal static string PipeName(ModelSpec spec, bool gpu = false)
    {
        return $"memfind-{spec.Key}-{Environment.UserName}-{Tag(spec, gpu)}";
    }

    private static string Tag(ModelSpec spec, bool gpu)
    {
        var dir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "memfind",
            spec.Name
        );
        var key = new StringBuilder(Embedder.BuildInfo()).Append('|').Append(Embedder.QueryThreads);
        if (gpu)
        {
            key.Append("|cuda");
        }

        foreach (
            var file in spec
                .Files.Select(f => Path.Combine(dir, f.File))
                .Append(Environment.ProcessPath!)
        )
        {
            var info = new FileInfo(file);
            key.Append('|')
                .Append(info.Exists ? info.Length : -1)
                .Append('|')
                .Append(info.LastWriteTimeUtc.Ticks);
        }

        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(key.ToString())))[
            ..12
        ];
    }

    /// <summary>The query vector from a running `memfind serve` for this model, or null to embed in-process.</summary>
    private static float[]? Served(ModelSpec spec, string query, bool gpu)
    {
        try
        {
            var name = PipeName(spec, gpu);
            // Listing \\.\pipe\ does not open the pipe, so it costs the host no instance.
            if (!Directory.EnumerateFiles(@"\\.\pipe\", name).Any())
            {
                var spawn = Stopwatch.StartNew();
                // Process.Start always inherits handles, and a host holding the hook's stdout would stall
                // every prompt; ShellExecute avoids that but costs ~70 ms.
                var startup = new StartupInfo { Size = Marshal.SizeOf<StartupInfo>() };
                // Same --threads, so the host lands on this hook's tag; the exe's folder, so it never pins the
                // hook's working directory.
                if (
                    CreateProcess(
                        null,
                        string.Create(
                                CultureInfo.InvariantCulture,
                                $"\"{Environment.ProcessPath}\" serve --model {spec.Key} --threads {Embedder.QueryThreads}{(gpu ? " --gpu" : "")}\0"
                            )
                            .ToCharArray(),
                        0,
                        0,
                        false,
                        DetachedProcess | CreateNewProcessGroup,
                        0,
                        Path.GetDirectoryName(Environment.ProcessPath),
                        startup,
                        out var created
                    )
                )
                {
                    CloseHandle(created.Process);
                    CloseHandle(created.Thread);
                    Started[spec] = string.Create(
                        CultureInfo.InvariantCulture,
                        $"started({spawn.ElapsedMilliseconds}ms)"
                    );
                }

                return null;
            }

            var text = StrictUtf8.GetBytes(query);
            using var pipe = new NamedPipeClientStream(
                ".",
                name,
                PipeDirection.InOut,
                PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous
            );
            pipe.Connect(ConnectMs);
            var message = new byte[4 + text.Length];
            BinaryPrimitives.WriteInt32LittleEndian(message, text.Length);
            text.CopyTo(message, 4);
            using var reply = new CancellationTokenSource(ReplyMs);
            pipe.WriteAsync(message, reply.Token).AsTask().GetAwaiter().GetResult();
            var bytes = new byte[spec.Dim * sizeof(float)];
            pipe.ReadExactlyAsync(bytes, reply.Token).AsTask().GetAwaiter().GetResult();
            return MemoryMarshal.Cast<byte, float>(bytes).ToArray();
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>
    ///     Holds one model's query session (gemma unless --model names another; on CUDA with --gpu) and answers
    ///     <see cref="Served" /> until idle for <paramref name="idleMinutes" />.
    /// </summary>
    public static int Serve(int idleMinutes, ModelSpec spec, bool gpu)
    {
        var name = PipeName(spec, gpu);
        // One host per tag; a second one, e.g. from concurrent hooks, leaves quietly.
        using var single = new Mutex(false, @"Local\" + name);
        try
        {
            if (!single.WaitOne(0))
            {
                return 0;
            }
        }
        catch (AbandonedMutexException) { }

        // The hook's own load path, so a served CPU vector matches an in-process one bit for bit.
        var embedder = Embedder.Load(spec, gpu, true);
        var last = Environment.TickCount64;
        for (var i = 0; i < PipeInstances; i++)
        {
            new Thread(() =>
            {
                var length = new byte[4];
                while (true)
                {
                    try
                    {
                        using var pipe = new NamedPipeServerStream(
                            name,
                            PipeDirection.InOut,
                            PipeInstances,
                            PipeTransmissionMode.Byte,
                            PipeOptions.CurrentUserOnly
                        );
                        pipe.WaitForConnection();
                        pipe.ReadExactly(length);
                        var text = new byte[BinaryPrimitives.ReadInt32LittleEndian(length)];
                        pipe.ReadExactly(text);
                        float[] vector;
                        // EmbedQuery caches its last query and vector on the instance.
                        lock (embedder)
                        {
                            vector = embedder.EmbedQuery(Encoding.UTF8.GetString(text));
                        }

                        pipe.Write(MemoryMarshal.AsBytes(vector.AsSpan()));
                        Interlocked.Exchange(ref last, Environment.TickCount64);
                    }
                    catch (Exception)
                    {
                        // A hook killed at its deadline drops the connection; keep serving.
                    }
                }
            })
            {
                IsBackground = true,
            }.Start();
        }

        while (Environment.TickCount64 - Interlocked.Read(ref last) < idleMinutes * 60_000L)
        {
            Thread.Sleep(10_000);
        }

        return 0;
    }

    internal static bool Prepared(string cache, string store, ModelSpec[] specs)
    {
        return specs.All(spec =>
            spec.Files.All(file => Ready(Path.Combine(cache, spec.Name, file.File)))
            && (Ready(Index.PathFor(store, spec)) || Ready(ChatIndex.VecPath(store, spec)))
        );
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

    internal static double Rank(
        double score,
        DateTimeOffset? timestamp,
        RecencyOptions recency,
        DateTimeOffset now
    )
    {
        var ageDays = timestamp is { } ts
            ? Math.Max(0, (now - ts).TotalDays)
            : double.PositiveInfinity;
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
                    ? string.Create(
                        CultureInfo.InvariantCulture,
                        $"  {similarity:0.00}  memory  {item.File}:{item.Line}  {item.Title} - {Shorten(item.Description)}"
                    )
                    : string.Create(
                        CultureInfo.InvariantCulture,
                        $"  {similarity:0.00}  memory  {item.File}  {item.Title} - {item.Description}"
                    )
            );
            count++;
        }

        count = 0;
        foreach (
            var (row, similarity) in Gated(chats, row => Timestamp(row.Ts), specs, recency, clock)
        )
        {
            if (count == k)
            {
                break;
            }

            if (
                (session.Length > 0 && row.Session == session)
                || (
                    transcript.Length > 0
                    && Paths.Comparer.Equals(
                        Path.GetFullPath(row.Path),
                        Path.GetFullPath(transcript)
                    )
                )
                || !bodies.Add(Collapse(row.Text))
            )
            {
                continue;
            }

            var date =
                Timestamp(row.Ts)?.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) ?? row.Ts;
            lines.Add(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"  {similarity:0.00}  {row.Source, -6}  {row.Path}:{row.Line}  {date} {row.Role} [{row.Cwd}] - {Shorten(row.Text)}"
                )
            );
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
                (h, i) =>
                    (
                        h.Hit,
                        Similarity: Similarity(h.Score, h.Legs, specs),
                        Score: timestamp is not null && h.Legs is null
                            ? 1d / (RankFusion.RrfK + i + 1)
                            : h.Score
                    )
            )
            .Where(h => h.Similarity is not null)
            .OrderByDescending(h =>
                timestamp is null ? h.Score : Rank(h.Score, timestamp(h.Hit), recency, now)
            )
            .Select(h => (h.Hit, h.Similarity!.Value));
    }

    private static DateTimeOffset? Timestamp(string ts)
    {
        return DateTimeOffset.TryParse(
            ts,
            CultureInfo.InvariantCulture,
            DateTimeStyles.AssumeUniversal | DateTimeStyles.AdjustToUniversal,
            out var parsed
        )
            ? parsed
            : null;
    }

    private static string Collapse(string text)
    {
        return string.Join(' ', text.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }

    private static string Shorten(string text)
    {
        text = Collapse(text);
        // A lone high surrogate would make the JSON writer throw and drop the whole context.
        return text.Length > 160
            ? text[..(char.IsHighSurrogate(text[159]) ? 159 : 160)] + "..."
            : text;
    }

    private static string Get(JsonElement element, string name)
    {
        return
            element.ValueKind == JsonValueKind.Object
            && element.TryGetProperty(name, out var value)
            && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? ""
            : "";
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct StartupInfo
    {
        public int Size;
        public nint Reserved,
            Desktop,
            Title;
        public int X,
            Y,
            XSize,
            YSize,
            XCountChars,
            YCountChars,
            FillAttribute,
            Flags;
        public short ShowWindow,
            Reserved2Size;
        public nint Reserved2,
            StdInput,
            StdOutput,
            StdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ProcessInformation
    {
        public nint Process,
            Thread;
        public int ProcessId,
            ThreadId;
    }
}
