using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using MemFind.Search;

namespace MemFind.PromptHook;

internal static class QueryHost
{
    private const int PipeInstances = 4;

    private const int ConnectMs = 100;

    private const int ReplyMs = 1000;

    // Strict: a lone surrogate must not reach the host as U+FFFD and embed a different text.
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);
    private static readonly Dictionary<ModelSpec, string> Started = [];

    internal static string? StartStatus(ModelSpec spec)
    {
        return Started.GetValueOrDefault(spec);
    }

    // Hosts are scoped to the app build, model files, ONNX Runtime, thread count and device.
    private static string PipeName(ModelSpec spec, bool gpu)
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
                .Append(EntryPath(Environment.ProcessPath!))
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

    /// <summary>Try a running host, or wait for a started host until the hook's deadline.</summary>
    internal static float[]? Served(ModelSpec spec, string query, bool gpu, long? deadline = null)
    {
        try
        {
            var name = PipeName(spec, gpu);
            var text = StrictUtf8.GetBytes(query);
            using var pipe = new NamedPipeClientStream(
                ".",
                name,
                PipeDirection.InOut,
                PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous
            );
            try
            {
                pipe.Connect(deadline is { } end ? RemainingMs(end) : ConnectMs);
            }
            catch (TimeoutException) when (deadline is null)
            {
                StartHost(spec, gpu);
                return null;
            }

            var message = new byte[4 + text.Length];
            BinaryPrimitives.WriteInt32LittleEndian(message, text.Length);
            text.CopyTo(message, 4);
            using var reply = new CancellationTokenSource(
                deadline is { } expiry ? RemainingMs(expiry) : ReplyMs
            );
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

    private static void StartHost(ModelSpec spec, bool gpu)
    {
        var spawn = Stopwatch.StartNew();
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

        start.ArgumentList.Add("serve");
        start.ArgumentList.Add("--model");
        start.ArgumentList.Add(spec.Key);
        start.ArgumentList.Add("--threads");
        start.ArgumentList.Add(Embedder.QueryThreads.ToString(CultureInfo.InvariantCulture));
        if (gpu)
        {
            start.ArgumentList.Add("--gpu");
        }

        using var process = Process.Start(start);
        if (process is not null)
        {
            Started[spec] = string.Create(
                CultureInfo.InvariantCulture,
                $"started({spawn.ElapsedMilliseconds}ms)"
            );
        }
    }

    /// <summary>
    ///     Holds one model's query session (gemma unless --model names another; requests CUDA with --gpu) and answers
    ///     <see cref="Served" /> until idle for <paramref name="idleMinutes" />.
    /// </summary>
    internal static int Serve(int idleMinutes, ModelSpec spec, bool gpu)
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
}
