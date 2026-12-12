using System.Text.RegularExpressions;

namespace MemFind;

internal sealed record MemoryDoc(
    string File,
    string Theme,
    string Title,
    string Description,
    string Hook,
    string Type,
    int Line = 0,
    DateTimeOffset? Timestamp = null
)
{
    public string Text
    {
        get
        {
            var parts = new List<string>(3);
            if (!string.IsNullOrWhiteSpace(Title))
                parts.Add(Title.Trim());
            if (!string.IsNullOrWhiteSpace(Description))
                parts.Add(Description.Trim());
            if (!string.IsNullOrWhiteSpace(Hook))
                parts.Add(Hook.Trim());
            return string.Join(". ", parts);
        }
    }
}

internal static class Store
{
    public static string DefaultRoot => Paths.Store;

    public static List<MemoryDoc> Parse(string root, TranscriptSources sources)
    {
        var placement = BuildPlacement(root);
        var docs = new List<MemoryDoc>();

        foreach (
            var path in Directory
                .GetFiles(root, "*.md", SearchOption.TopDirectoryOnly)
                .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
        )
        {
            var fileName = Path.GetFileName(path);
            if (string.Equals(fileName, "MEMORY.md", StringComparison.OrdinalIgnoreCase))
                continue;

            var (name, description, type) = ReadFrontMatter(path);
            var title = name;
            var theme = "(orphan)";
            var hook = "";

            if (placement.TryGetValue(fileName, out var p))
            {
                theme = p.Theme;
                if (!string.IsNullOrWhiteSpace(p.Title))
                    title = p.Title;
                hook = p.Hook;
            }

            if (string.IsNullOrWhiteSpace(title))
                title = Path.GetFileNameWithoutExtension(fileName);

            docs.Add(new MemoryDoc(fileName, theme, title, description, hook, type,
                Timestamp: File.GetLastWriteTimeUtc(path)));
        }

        if (sources.HasFlag(TranscriptSources.Codex))
            docs.AddRange(ParseCodex(Paths.CodexMemories));
        return docs;
    }

    private static IEnumerable<MemoryDoc> ParseCodex(string root)
    {
        if (!Directory.Exists(root))
        {
            yield break;
        }
        var files = new List<string>();
        foreach (var name in new[] { "MEMORY.md", "memory_summary.md" })
        {
            var path = Path.Combine(root, name);
            if (File.Exists(path))
            {
                files.Add(path);
            }
        }
        foreach (var directory in new[] { "rollout_summaries", Path.Combine("extensions", "ad_hoc", "notes") })
        {
            var path = Path.Combine(root, directory);
            if (Directory.Exists(path))
            {
                files.AddRange(Directory.GetFiles(path, "*.md", SearchOption.AllDirectories));
            }
        }
        foreach (var file in files.Distinct(Paths.Comparer).OrderBy(p => p, Paths.Comparer))
        {
            var timestamp = new DateTimeOffset(File.GetLastWriteTimeUtc(file));
            var lines = File.ReadAllLines(file);
            var full = Path.GetFullPath(file);
            var title = Path.GetFileNameWithoutExtension(file);
            for (var start = 0; start < lines.Length;)
            {
                if (string.IsNullOrWhiteSpace(lines[start]))
                {
                    start++;
                    continue;
                }
                if (lines[start].StartsWith('#'))
                {
                    title = lines[start].TrimStart('#', ' ');
                }
                var end = start + 1;
                var length = lines[start].Length;
                while (end < lines.Length && length + lines[end].Length < 1200 && !lines[end].StartsWith('#'))
                {
                    length += lines[end].Length + 1;
                    end++;
                }
                var text = string.Join('\n', lines, start, end - start).Trim();
                // A long single line can still exceed the model window.
                var offset = 0;
                foreach (var chunk in Chats.Chunk(text, 1))
                {
                    var position = text.IndexOf(chunk, offset, StringComparison.Ordinal);
                    var line = start + 1 + text.AsSpan(0, position).Count('\n');
                    yield return new MemoryDoc(full, "codex", title, chunk, "", "codex", line, timestamp);
                    offset = position + chunk.Length;
                }
                start = end;
            }
        }
    }

    private sealed record Placement(string Theme, string Title, string Hook);

    private static Dictionary<string, Placement> BuildPlacement(string root)
    {
        var map = new Dictionary<string, Placement>(StringComparer.OrdinalIgnoreCase);

        var indexDir = Path.Combine(root, "index");
        if (Directory.Exists(indexDir))
        {
            foreach (
                var indexFile in Directory.GetFiles(indexDir, "*.md", SearchOption.TopDirectoryOnly)
            )
            {
                var theme = Path.GetFileNameWithoutExtension(indexFile);
                Scan(indexFile, theme, "../", map);
            }
        }

        var memoryIndex = Path.Combine(root, "MEMORY.md");
        if (File.Exists(memoryIndex))
            Scan(memoryIndex, "MEMORY", "", map);

        return map;
    }

    private static readonly Regex LinkRe = new(
        @"\[([^\]]*)\]\((?<prefix>\.\./)?(?<file>[A-Za-z0-9_.\-]+\.md)\)",
        RegexOptions.Compiled
    );

    private static void Scan(
        string indexPath,
        string theme,
        string expectedPrefix,
        Dictionary<string, Placement> map
    )
    {
        foreach (var line in File.ReadLines(indexPath))
        {
            foreach (Match m in LinkRe.Matches(line))
            {
                var prefix = m.Groups["prefix"].Success ? "../" : "";
                if (prefix != expectedPrefix)
                    continue;

                var file = m.Groups["file"].Value;
                if (map.ContainsKey(file))
                    continue;

                var title = m.Groups[1].Value.Trim();
                var hook = line.AsSpan(m.Index + m.Length).Trim();
                if (hook.Length > 0 && hook[0] is '\u2014' or '\u2013' or '-')
                    hook = hook[1..].TrimStart();

                map[file] = new Placement(theme, title, hook.ToString());
            }
        }
    }

    private static readonly Regex TypeRe = new(@"^\s+type:\s*(?<v>.+?)\s*$", RegexOptions.Compiled);

    private static (string Name, string Description, string Type) ReadFrontMatter(string path)
    {
        var name = "";
        var description = "";
        var type = "";

        using var reader = File.OpenText(path);
        if (reader.ReadLine()?.Trim() != "---")
            return (name, description, type);

        while (reader.ReadLine() is { } line)
        {
            if (line.Trim() == "---")
                break;

            if (line.StartsWith("name:", StringComparison.Ordinal))
            {
                name = Unquote(line["name:".Length..]);
            }
            else if (line.StartsWith("description:", StringComparison.Ordinal))
            {
                description = Unquote(line["description:".Length..]);
            }
            else
            {
                var m = TypeRe.Match(line);
                if (m.Success && type.Length == 0)
                    type = Unquote(m.Groups["v"].Value);
            }
        }

        return (name, description, type);
    }

    private static string Unquote(string s)
    {
        s = s.Trim();
        if (s.Length >= 2 && s[0] == '"' && s[^1] == '"')
            s = s[1..^1];
        return s.Trim();
    }
}
