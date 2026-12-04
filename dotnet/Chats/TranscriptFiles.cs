using ZstdSharp;

namespace MemFind.Chats;

internal static class TranscriptFiles
{
    public static List<string> Discover(string root, bool includeAgents)
    {
        var files = new List<string>();
        if (Directory.Exists(root))
        {
            Walk(root, includeAgents, files);
        }

        files.Sort(StringComparer.OrdinalIgnoreCase);
        return files;
    }

    private static void Walk(string dir, bool includeAgents, List<string> files)
    {
        foreach (var file in Directory.EnumerateFiles(dir))
        {
            if (
                file.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase)
                || IsCompressed(file)
            )
            {
                files.Add(file);
            }
        }

        foreach (var sub in new DirectoryInfo(dir).EnumerateDirectories())
        {
            var name = sub.Name;
            if (name.StartsWith('_') || name.StartsWith('.'))
            {
                continue;
            }

            if (!includeAgents && name.Equals("subagents", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            // Multiple project junctions can point to the same memory store.
            if (sub.Attributes.HasFlag(FileAttributes.ReparsePoint))
            {
                continue;
            }

            Walk(sub.FullName, includeAgents, files);
        }
    }

    public static bool IsCompressed(string path)
    {
        return path.EndsWith(".jsonl.zst", StringComparison.OrdinalIgnoreCase);
    }

    public static Stream Open(string path)
    {
        var stream = new FileStream(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.ReadWrite,
            1 << 20,
            FileOptions.SequentialScan | FileOptions.Asynchronous
        );
        if (!IsCompressed(path))
        {
            return stream;
        }

        try
        {
            return new DecompressionStream(stream, leaveOpen: false);
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }
}
