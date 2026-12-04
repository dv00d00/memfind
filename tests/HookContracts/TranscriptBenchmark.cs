using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using MemFind.Chats;

namespace HookContracts;

internal static class TranscriptBenchmark
{
    // A UTF-8 manifest lists one transcript path per line. Never print transcript content.
    public static void Run(string manifest)
    {
        var files = File.ReadAllLines(manifest).Select(Path.GetFullPath).ToArray();
        if (files.Length == 0)
        {
            throw new ArgumentException("The corpus is empty.", nameof(manifest));
        }

        // Warm the runtime and filesystem and fingerprint every emitted field outside the timed pass.
        using var sha = SHA256.Create();
        using var hashStream = new CryptoStream(Stream.Null, sha, CryptoStreamMode.Write);
        using var writer = new BinaryWriter(hashStream, Encoding.UTF8, leaveOpen: true);
        foreach (var path in files)
        {
            var parsed = Read(path);
            writer.Write(path);
            writer.Write(parsed.Consumed);
            writer.Write(parsed.Lines);
            writer.Write(parsed.Items.Count);
            foreach (var item in parsed.Items)
            {
                writer.Write(item.File);
                writer.Write(item.Source);
                writer.Write(item.Line);
                writer.Write(item.Chunk);
                writer.Write(item.Characters);
                writer.Write(item.Session);
                writer.Write(item.Cwd);
                writer.Write(item.Role);
                writer.Write(item.Ts);
                writer.Write(item.Uuid);
                writer.Write(item.Preview);
                writer.Write(item.Text);
            }
        }
        writer.Flush();
        hashStream.FlushFinalBlock();

        long bytes = 0;
        long lines = 0;
        long items = 0;
        var allocatedBefore = GC.GetTotalAllocatedBytes(true);
        var start = Stopwatch.GetTimestamp();
        foreach (var path in files)
        {
            var parsed = Read(path);
            bytes += parsed.Consumed;
            lines += parsed.Lines;
            items += parsed.Items.Count;
        }
        var elapsed = Stopwatch.GetElapsedTime(start);
        var allocated = GC.GetTotalAllocatedBytes(true) - allocatedBefore;
        Console.WriteLine($"files={files.Length} bytes={bytes} lines={lines} items={items} ms={elapsed.TotalMilliseconds:F1} allocated={allocated}");
        Console.WriteLine($"sha256={Convert.ToHexString(sha.Hash!)}");
    }

    private static ParseResult Read(string path) =>
        TranscriptIndexing.ParseFile(path, path, 0, 0, embedder: null, includeAgents: true);
}