using System.Buffers.Binary;
using System.Diagnostics;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using GemmaCpu;
using MemFind.Chats;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace MemFind.PromptHook;

internal static class QueryHost
{
    /// <summary>What a context request carries besides the query vector the host computes.</summary>
    internal sealed record ContextRequest(string Input, string Store, int K, int Candidates, bool Lexical, RecencyOptions Recency);

    private const int PipeInstances = 4;

    private const int ConnectMs = 100;

    private const int ReplyMs = 1000;

    // An embed request starts with the query's byte length; a negative first word tags another request kind.
    private const int ContextKind = -1;

    // Strict: a lone surrogate must not reach the host as U+FFFD and embed a different text.
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);
    private static readonly Dictionary<ModelSpec, string> Started = [];

    internal static string? StartStatus(ModelSpec spec)
    {
        return Started.GetValueOrDefault(spec);
    }

    // Hosts are scoped to the store, app build, model files, ONNX Runtime, thread count and device.
    private static string PipeName(string store, ModelSpec spec, bool gpu)
    {
        var key = SearchPipe.StoreKey(store);
        return OperatingSystem.IsWindows() ? $"memfind-{spec.Key}-{Environment.UserName}-{key}-{Tag(spec, gpu)}" : $"memfind-{key}-{Tag(spec, gpu)}";
    }

    private static string Tag(ModelSpec spec, bool gpu)
    {
        var dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "memfind", spec.Name);
        var key = new StringBuilder(Embedder.BuildInfo()).Append('|').Append(Environment.UserName).Append('|').Append(Embedder.QueryThreads);
        if (gpu)
        {
            key.Append("|cuda");
        }

        foreach (var file in spec.Files.Select(f => Path.Combine(dir, f.File)).Append(EntryPath(Environment.ProcessPath!)))
        {
            var info = new FileInfo(file);
            key.Append('|').Append(info.Exists ? info.Length : -1).Append('|').Append(info.LastWriteTimeUtc.Ticks);
        }

        return Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(key.ToString())))[..12];
    }

    private static void WriteOptions(BinaryWriter writer, int k, int candidates, bool lexical, RecencyOptions recency)
    {
        writer.Write(k);
        writer.Write(candidates);
        writer.Write(lexical);
        writer.Write(RankFusion.LexicalWeight);
        writer.Write(recency.Boost);
        writer.Write(recency.HalfLifeDays);
    }

    // Resolve the exact host tag once at installation. Only the JSON and remaining budget vary per prompt.
    internal static int ConfigureHook(string store, ModelSpec spec, bool gpu, int k, bool lexical, RecencyOptions recency, int budgetMs)
    {
        if (store.Contains('"') || !File.Exists(Path.Combine(AppContext.BaseDirectory, "memfind.exe")))
        {
            Console.Error.WriteLine("configure-hook needs a valid store path and a published memfind.exe");
            return 2;
        }

        var command =
            FormattableString.Invariant(
                $"memfind.exe context-hook --store \"{Path.Combine(store, ".")}\" --model {spec.Key} --threads {Embedder.QueryThreads} -k {k} --budget-ms {budgetMs} --recency-boost {recency.Boost:R} --recency-half-life {recency.HalfLifeDays:R} --fts-weight {RankFusion.LexicalWeight:R}"
            )
            + (gpu ? " --gpu" : "")
            + (lexical ? " --fts" : "");
        var pipe = @"\\.\pipe\" + PipeName(store, spec, gpu);
        using var data = new MemoryStream();
        using (var writer = new BinaryWriter(data, Encoding.Unicode, true))
        {
            writer.Write("MFH1"u8);
            writer.Write(budgetMs);
            WriteOptions(writer, k, ContextHook.Candidates, lexical, recency);
            // A custom fusion weight needs the CLI's local fallback (see Answer).
            writer.Write(RankFusion.LexicalWeight != RankFusion.DefaultLexicalWeight);
            writer.Write(Encoding.Unicode.GetBytes($"{pipe}\0{command}\0"));
        }

        if (data.Length > 65536 || command.Length >= 32767)
        {
            Console.Error.WriteLine("hook configuration too long");
            return 2;
        }

        var path = Path.Combine(AppContext.BaseDirectory, "memfind-hook.bin");
        var temp = path + "." + Guid.NewGuid().ToString("N");
        try
        {
            File.WriteAllBytes(temp, data.ToArray());
            File.Move(temp, path, true);
        }
        finally
        {
            File.Delete(temp);
        }

        Console.WriteLine(path);
        return 0;
    }

    /// <summary>Try a running host, or wait for a started host until the hook's deadline.</summary>
    internal static float[]? Served(string store, ModelSpec spec, string query, bool gpu, long? deadline = null)
    {
        try
        {
            var name = PipeName(store, spec, gpu);
            var text = StrictUtf8.GetBytes(query);
            using var pipe = new NamedPipeClientStream(".", name, PipeDirection.InOut, PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
            try
            {
                pipe.Connect(deadline is { } end ? RemainingMs(end) : ConnectMs);
            }
            catch (TimeoutException) when (deadline is null)
            {
                StartHost(store, spec, gpu);
                return null;
            }

            var message = new byte[4 + text.Length];
            BinaryPrimitives.WriteInt32LittleEndian(message, text.Length);
            text.CopyTo(message, 4);
            using var reply = new CancellationTokenSource(deadline is { } expiry ? RemainingMs(expiry) : ReplyMs);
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
    ///     The host's hook output for <paramref name="request" />, computed against its own connections, or null when no
    ///     host answered in time or it declined; a missing host is started for the next prompt.
    /// </summary>
    internal static byte[]? Context(ModelSpec spec, bool gpu, ContextRequest request, long deadline)
    {
        try
        {
            using var payload = new MemoryStream();
            using (var writer = new BinaryWriter(payload, StrictUtf8, true))
            {
                writer.Write(ContextKind);
                writer.Write(0);
                writer.Write(request.Input);
                WriteOptions(writer, request.K, request.Candidates, request.Lexical, request.Recency);
                writer.Write(RemainingMs(deadline));
            }

            var message = payload.ToArray();
            BinaryPrimitives.WriteInt32LittleEndian(message.AsSpan(4), message.Length - 8);
            using var pipe = new NamedPipeClientStream(".", PipeName(request.Store, spec, gpu), PipeDirection.InOut, PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
            try
            {
                pipe.Connect(ConnectMs);
            }
            catch (TimeoutException)
            {
                StartHost(request.Store, spec, gpu);
                return null;
            }

            using var reply = new CancellationTokenSource(ReplyMs);
            pipe.WriteAsync(message, reply.Token).AsTask().GetAwaiter().GetResult();
            var length = new byte[4];
            pipe.ReadExactlyAsync(length, reply.Token).AsTask().GetAwaiter().GetResult();
            var size = BinaryPrimitives.ReadInt32LittleEndian(length);
            if (size < 0)
            {
                return null;
            }

            var output = new byte[size];
            pipe.ReadExactlyAsync(output, reply.Token).AsTask().GetAwaiter().GetResult();
            return output;
        }
        catch (Exception)
        {
            return null;
        }
    }

    /// <summary>Answers a <see cref="Context" /> request with the hook's stdout, or null to make the hook compute it.</summary>
    private static byte[]? Answer(string store, byte[] request, ModelSpec spec, IQueryEmbedder embedder)
    {
        using var reader = new BinaryReader(new MemoryStream(request), StrictUtf8);
        var input = reader.ReadString();
        var k = reader.ReadInt32();
        var candidates = reader.ReadInt32();
        var lexical = reader.ReadBoolean();
        var weight = reader.ReadSingle();
        var recency = new RecencyOptions { Boost = reader.ReadDouble(), HalfLifeDays = reader.ReadDouble() };
        // The fusion weight is process-wide, so a hook with another --fts-weight computes its own context.
        if (reader.ReadInt32() <= 0 || weight != RankFusion.LexicalWeight)
        {
            return null;
        }

        for (var attempt = 0; ; attempt++)
        {
            try
            {
                var output = ContextHook.Output(input, store, [spec], recency, k, candidates, lexical, (query, _) =>
                {
                    // EmbedQuery caches its last query and vector on the instance.
                    lock (embedder)
                    {
                        Embedder.QueryVectors[spec] = embedder.EmbedQuery(query);
                    }

                    return true;
                });
                if (output.Length > 0 || attempt > 0 || Unchanged(store))
                {
                    return output;
                }
            }
            catch (SqliteException) when (attempt == 0) { }
            finally
            {
                Embedder.QueryVectors.Remove(spec);
            }

            // An index run migrated or rebuilt the store under the pooled readers.
            SearchDatabase.ClearPool(store);
        }
    }

    private static bool Unchanged(string store)
    {
        if (!SearchDatabase.Exists(store))
        {
            return true;
        }

        using var db = SearchDatabase.Open(store, false);
        return SearchDatabase.Ready(db);
    }

    private static int RemainingMs(long deadline)
    {
        return (int)Math.Clamp(deadline - Environment.TickCount64, 0, int.MaxValue);
    }

    private static string EntryPath(string processPath)
    {
        return Path.GetFileNameWithoutExtension(processPath).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            ? Path.GetFullPath(Environment.GetCommandLineArgs()[0])
            : processPath;
    }

    private static void StartHost(string store, ModelSpec spec, bool gpu)
    {
        var spawn = Stopwatch.StartNew();
        List<string> args = ["serve", "--store", store, "--model", spec.Key, "--threads", Embedder.QueryThreads.ToString()];
        if (gpu)
        {
            args.Add("--gpu");
        }

        if (Detach(args))
        {
            Started[spec] = $"started({spawn.ElapsedMilliseconds}ms)";
        }
    }

    /// <summary>Starts this executable with <paramref name="args" />, holding none of the caller's standard streams.</summary>
    internal static bool Detach(IEnumerable<string> args)
    {
        var executable = Environment.ProcessPath!;
        var entry = EntryPath(executable);
        var windows = OperatingSystem.IsWindows();
        var start = new ProcessStartInfo(executable)
        {
            WorkingDirectory = Path.GetDirectoryName(entry),
            // Direct creation on Windows can inherit the caller's pipes even with redirection.
            UseShellExecute = windows,
            WindowStyle = ProcessWindowStyle.Hidden,
            RedirectStandardInput = !windows,
            RedirectStandardOutput = !windows,
            RedirectStandardError = !windows,
        };
        if (entry != executable)
        {
            start.ArgumentList.Add(entry);
        }

        foreach (var arg in args)
        {
            start.ArgumentList.Add(arg);
        }

        using var process = Process.Start(start);
        return process is not null;
    }

    /// <summary>
    ///     Holds one model's query session (gemma unless --model names another; requests CUDA with --gpu) and answers
    ///     <see cref="Served" /> and <see cref="Context" /> until idle for <paramref name="idleMinutes" />.
    /// </summary>
    internal static int Serve(string store, int idleMinutes, ModelSpec spec, bool gpu)
    {
        var name = PipeName(store, spec, gpu);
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

        var embedder = LoadQueryEmbedder(spec, gpu);
        ChatPrefixMatrix.Resident = true;
        var last = Environment.TickCount64;
        void Touch() => Interlocked.Exchange(ref last, Environment.TickCount64);
        SearchPipe.Start(name, store, spec, gpu, embedder, Touch);
        for (var i = 0; i < PipeInstances; i++)
        {
            new Thread(() =>
            {
                var length = new byte[4];
                while (true)
                {
                    try
                    {
                        using var pipe = new NamedPipeServerStream(name, PipeDirection.InOut, PipeInstances, PipeTransmissionMode.Byte, PipeOptions.CurrentUserOnly);
                        pipe.WaitForConnection();
                        pipe.ReadExactly(length);
                        var size = BinaryPrimitives.ReadInt32LittleEndian(length);
                        if (size == ContextKind)
                        {
                            pipe.ReadExactly(length);
                            var bytes = BinaryPrimitives.ReadInt32LittleEndian(length);
                            if (bytes is <= 0 or > 16 * 1024 * 1024)
                            {
                                continue;
                            }

                            var request = new byte[bytes];
                            pipe.ReadExactly(request);
                            byte[]? output;
                            try
                            {
                                output = Answer(store, request, spec, embedder);
                            }
                            catch (Exception)
                            {
                                output = null;
                            }

                            var message = new byte[4 + (output?.Length ?? 0)];
                            BinaryPrimitives.WriteInt32LittleEndian(message, output?.Length ?? -1);
                            output?.CopyTo(message, 4);
                            pipe.Write(message);
                            Touch();
                            continue;
                        }

                        if (size is <= 0 or > 16 * 1024)
                        {
                            continue;
                        }

                        var text = new byte[size];
                        pipe.ReadExactly(text);
                        float[] vector;
                        // EmbedQuery caches its last query and vector on the instance.
                        lock (embedder)
                        {
                            vector = embedder.EmbedQuery(Encoding.UTF8.GetString(text));
                        }

                        pipe.Write(MemoryMarshal.AsBytes(vector.AsSpan()));
                        Touch();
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

    /// <summary>
    ///     The GemmaCpu engine for EmbeddingGemma on a CPU host that has AVX2 and FMA, else ONNX Runtime.
    ///     MEMFIND_QUERY_ENGINE=ort keeps ONNX Runtime.
    /// </summary>
    private static IQueryEmbedder LoadQueryEmbedder(ModelSpec spec, bool gpu)
    {
        if (!gpu && GemmaCpuEngine.IsSupported && spec == ModelSpec.Gemma && Environment.GetEnvironmentVariable("MEMFIND_QUERY_ENGINE") != "ort")
        {
            try
            {
                return GemmaCpuQueryEmbedder.Open(spec, Embedder.QueryThreads);
            }
            catch (Exception e)
            {
                Console.Error.WriteLine($"WARNING: the gemma-cpu query engine did not load ({e.GetType().Name}: {e.Message}). Using ONNX Runtime.");
            }
        }

        // A resident CPU host amortizes weight folding over its queries; the in-process hook path does not fold.
        return Embedder.Load(spec, gpu, true, foldQueryWeights: !gpu);
    }
}
