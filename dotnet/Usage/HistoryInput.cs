using System.Globalization;
using System.Text.RegularExpressions;
using MemFind.Chats;
using ZstdSharp;

namespace MemFind.Usage;

internal sealed partial class HistoryInput(
    string store,
    Action<string, string?, string, DateTimeOffset, string, List<SearchHit>> emit
)
{
    private const string ChatHeader =
        "memfind: memories and past chats matching this prompt - Read the relevant ones before searching the filesystem; chat hits are speculative (`memfind show <path:line> -c 3` for context):";

    private const string MemoryHeader = "memfind: memories matching this prompt (";
    private const string FileArgument = """(?:'([^']+)'|"([^"]+)"|([^\s'"]+))""";
    private readonly Dictionary<string, string?> codexSources = new(Paths.Comparer);
    private readonly Dictionary<string, string?> links = new(Paths.Comparer);
    private readonly string memory = Path.TrimEndingDirectorySeparator(Paths.Expand(store));

    public void Emit(
        string session,
        string? turn,
        string key,
        DateTimeOffset at,
        string action,
        List<SearchHit> hits
    )
    {
        emit(session, turn, key, at, action, hits);
    }

    public List<SearchHit> Displayed(string block)
    {
        List<SearchHit> hits = [];
        using var reader = new StringReader(block);
        var header = reader.ReadLine();
        if (header == "<system-reminder>")
        {
            header = reader.ReadLine();
        }

        const string wrapper = "UserPromptSubmit hook additional context: ";
        if (header?.StartsWith(wrapper, StringComparison.Ordinal) == true)
        {
            header = header[wrapper.Length..];
        }

        var tagged = header == PromptHook.ContextHook.Header;
        const string suffix = ") - Read the relevant ones before searching the filesystem:";
        var root = memory;
        if (!tagged && header != ChatHeader)
        {
            if (
                header?.StartsWith(MemoryHeader, StringComparison.Ordinal) != true
                || !header.EndsWith(suffix, StringComparison.Ordinal)
            )
            {
                return hits;
            }

            root = header[MemoryHeader.Length..^suffix.Length];
        }

        while (reader.ReadLine() is { } row)
        {
            var match = DisplayRow().Match(row);
            if (!match.Success)
            {
                break;
            }

            var source = match.Groups["source"].Value;
            if (tagged ? source == "" : source != "" && !(header == ChatHeader && source == "chat"))
            {
                break;
            }

            if (source == "")
            {
                source = "memory";
            }

            var path = match.Groups["file"].Value;
            var number = match.Groups["line"];
            long line = 0;
            if (
                source == "memory" != path.EndsWith(".md", StringComparison.OrdinalIgnoreCase)
                || (!number.Success && source != "memory")
                || (number.Success && (!long.TryParse(number.Value, out line) || line <= 0))
            )
            {
                break;
            }

            var hit = Resolve(path, line, source == "memory" ? root : null, source);
            if (hit != null)
            {
                hits.Add(
                    hit with
                    {
                        Score = double.Parse(
                            match.Groups["score"].Value,
                            CultureInfo.InvariantCulture
                        ),
                    }
                );
            }
        }

        return hits;
    }

    [GeneratedRegex(
        @"^  (?<score>[01]\.\d{2})  (?:(?<source>memory|chat|agent|codex-agent|codex) +)?(?<file>.+?\.(?i:md|jsonl(?:\.zst)?))(?::(?<line>[0-9]+))?  "
    )]
    private static partial Regex DisplayRow();

    public SearchHit? Opened(string file, long line = 0, string? cwd = null)
    {
        return Resolve(file, line, cwd, null);
    }

    private SearchHit? Resolve(string file, long line, string? cwd, string? displayed)
    {
        var markdown = file.EndsWith(".md", StringComparison.OrdinalIgnoreCase);
        if (
            line < 0
            || (
                !markdown
                && !file.EndsWith(".jsonl", StringComparison.OrdinalIgnoreCase)
                && !TranscriptFiles.IsCompressed(file)
            )
        )
        {
            return null;
        }

        try
        {
            string path;
            if (
                file.StartsWith("~/", StringComparison.Ordinal)
                || file.StartsWith("~\\", StringComparison.Ordinal)
            )
            {
                path = Paths.Expand(file);
            }
            else if (Path.IsPathFullyQualified(file))
            {
                path = Path.GetFullPath(file);
            }
            else if (cwd != null && Path.IsPathFullyQualified(cwd) && !Path.IsPathRooted(file))
            {
                path = Path.GetFullPath(file, cwd);
            }
            else
            {
                return null;
            }

            if (markdown)
            {
                var fileKey = Relative(memory, path);
                if (
                    fileKey == null
                    && (
                        Relative(Paths.CodexMemories, path) != null
                        || Relative(Path.Combine(Paths.CodexHome, "memories_v2"), path) != null
                    )
                )
                {
                    fileKey = path;
                }

                if (fileKey == null && Relative(Paths.ClaudeProjects, path) is { } project)
                {
                    var parts = project.Split(Path.DirectorySeparatorChar, 3);
                    if (parts.Length == 3 && Paths.Comparer.Equals(parts[1], "memory"))
                    {
                        var alias = Path.Combine(Paths.ClaudeProjects, parts[0], parts[1]);
                        if (!links.TryGetValue(alias, out var target))
                        {
                            links[alias] = target = Directory
                                .ResolveLinkTarget(alias, true)
                                ?.FullName;
                        }

                        if (
                            target != null
                            && Paths.Comparer.Equals(
                                Path.TrimEndingDirectorySeparator(target),
                                memory
                            )
                        )
                        {
                            fileKey = parts[2];
                        }
                    }
                }

                return fileKey == null
                    ? null
                    : new SearchHit("memory", fileKey, line, null, null, null);
            }

            if (Relative(Paths.ClaudeProjects, path) is { } relative)
            {
                var parts = relative.Split(Path.DirectorySeparatorChar);
                var source =
                    parts.Length == 2 ? "chat"
                    : parts.Contains("subagents", Paths.Comparer) ? "agent"
                    : null;
                if (source == null || (displayed != null && source != displayed))
                {
                    return null;
                }

                return new SearchHit(source, path, line, null, null, null);
            }

            if (
                Relative(Paths.CodexSessions, path) == null
                && Relative(Path.Combine(Paths.CodexSessions, "..", "archived_sessions"), path)
                    == null
            )
            {
                return null;
            }

            var codex = displayed;
            if (codex == null && !codexSources.TryGetValue(path, out codex))
            {
                var archived = Path.Combine(
                    Paths.CodexSessions,
                    "..",
                    "archived_sessions",
                    Path.GetFileName(path)
                );
                var readable = new[]
                {
                    path,
                    path + ".zst",
                    archived,
                    archived + ".zst",
                }.FirstOrDefault(File.Exists);
                if (readable == null)
                {
                    return null;
                }

                var metadata = Transcript.Inspect(readable);
                codexSources[path] = codex = metadata.Codex ? metadata.Source : null;
            }

            return codex is "codex" or "codex-agent"
                ? new SearchHit(codex, path, line, null, null, null)
                : null;
        }
        catch (Exception e)
            when (e
                    is IOException
                        or UnauthorizedAccessException
                        or ArgumentException
                        or NotSupportedException
                        or ZstdException
            )
        {
            return null;
        }
    }

    private static string? Relative(string root, string path)
    {
        var relative = Path.GetRelativePath(root, path);
        return
            relative == "."
            || relative == ".."
            || relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal)
            || Path.IsPathRooted(relative)
            ? null
            : relative;
    }

    public SearchHit? CommandRead(string command, string? cwd = null)
    {
        if (
            command.Length > 4096
            || command.IndexOfAny([
                '\r',
                '\n',
                ';',
                '&',
                '|',
                '>',
                '<',
                '`',
                '$',
                '*',
                '?',
                '[',
                ']',
            ]) >= 0
        )
        {
            return null;
        }

        command = command.Trim();
        var match = ReadCommand().Match(command);
        if (match.Success)
        {
            return Opened(Argument(match), cwd: cwd);
        }

        match = ShowCommand().Match(command);
        if (!match.Success)
        {
            return null;
        }

        var anchor = Argument(match);
        var colon = anchor.LastIndexOf(':');
        return
            colon > 0
            && long.TryParse(
                anchor.AsSpan(colon + 1),
                NumberStyles.None,
                CultureInfo.InvariantCulture,
                out var line
            )
            && line > 0
            ? Opened(anchor[..colon], line, cwd)
            : null;
    }

    private static string Argument(Match match)
    {
        return match.Groups[1].Success ? match.Groups[1].Value
            : match.Groups[2].Success ? match.Groups[2].Value
            : match.Groups[3].Value;
    }

    [GeneratedRegex(
        """^(?:cat\s+|(?:Get-Content|gc)\s+(?:(?:-LiteralPath|-Path|-Raw|-TotalCount\s+[1-9][0-9]*)\s+)*)"""
            + FileArgument
            + """(?:\s+(?:-Raw|-TotalCount\s+[1-9][0-9]*))*$""",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant
    )]
    private static partial Regex ReadCommand();

    [GeneratedRegex(
        """^memfind(?:\.exe)?\s+show\s+"""
            + FileArgument
            + """(?:\s+(?:-c\s+[0-9]+|--json|--include-agents))*$""",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant
    )]
    private static partial Regex ShowCommand();
}
