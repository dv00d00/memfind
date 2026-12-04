using System.Net;
using System.Text;
using System.Text.RegularExpressions;

namespace MemFind.Documents;

/// <summary>
///     Splits Markdown by heading, then packs blocks (paragraphs, lists, code, tables) into passages of at most
///     <see cref="MaxChars" /> cleaned characters. A table longer than that is cut between rows and every piece
///     repeats the header row(s), so a piece of a field table still says what its columns are. A section shorter
///     than <see cref="MinChars" /> runs on into the next one instead of becoming a passage of its own.
/// </summary>
internal static partial class Docs
{
    public const int MaxChars = 1600;
    public const int MinChars = 300;

    public static DocParse Parse(string text)
    {
        var lines = text.Replace("\r\n", "\n").Replace('\r', '\n').Split('\n');
        var meta = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var start = 0;
        if (lines.Length > 0 && lines[0].Trim() == "---")
        {
            for (var i = 1; i < lines.Length; i++)
            {
                if (lines[i].Trim() is "---" or "...")
                {
                    start = i + 1;
                    break;
                }

                var m = FrontMatterRe().Match(lines[i]);
                if (m.Success)
                {
                    meta[m.Groups[1].Value] = Unquote(m.Groups[2].Value.Trim());
                }
            }
        }

        return new DocParse(meta, Split(lines, start));
    }

    private static List<DocPassage> Split(string[] lines, int start)
    {
        var passages = new List<DocPassage>();
        var stack = new string[7];
        var heading = "";
        var units = new List<Unit>();
        var length = 0;

        void Flush()
        {
            if (units.Count == 0)
            {
                return;
            }

            var body = string.Join('\n', units.Select(u => u.Text)).Trim();
            if (body.Any(char.IsLetterOrDigit))
            {
                passages.Add(
                    new DocPassage(
                        units.Min(u => u.From) + 1,
                        units.Max(u => u.To) + 1,
                        heading,
                        body
                    )
                );
            }

            units.Clear();
            length = 0;
        }

        void Add(Unit unit)
        {
            if (unit.Text.Length == 0)
            {
                return;
            }

            if (units.Count > 0 && length + unit.Text.Length + 1 > MaxChars)
            {
                Flush();
            }

            if (units.Count == 0)
            {
                heading = string.Join(" > ", stack.Where(s => !string.IsNullOrEmpty(s)));
            }

            units.Add(unit);
            length += unit.Text.Length + 1;
        }

        foreach (var block in Blocks(lines, start))
        {
            if (block.Kind == Kind.Heading)
            {
                if (length >= MinChars)
                {
                    Flush();
                }

                stack[block.Level] = block.Title;
                for (var level = block.Level + 1; level < stack.Length; level++)
                {
                    stack[level] = "";
                }

                Add(new Unit(block.From, block.To, block.Title));
                continue;
            }

            foreach (var unit in Units(lines, block))
            {
                Add(unit);
            }
        }

        Flush();
        return passages;
    }

    private static IEnumerable<Block> Blocks(string[] lines, int start)
    {
        var i = start;
        while (i < lines.Length)
        {
            var line = lines[i];
            var trimmed = line.TrimStart();
            if (trimmed.Length == 0)
            {
                i++;
                continue;
            }

            if (
                trimmed.StartsWith("```", StringComparison.Ordinal)
                || trimmed.StartsWith("~~~", StringComparison.Ordinal)
            )
            {
                var fence = trimmed[..3];
                var end = i + 1;
                while (
                    end < lines.Length
                    && !lines[end].TrimStart().StartsWith(fence, StringComparison.Ordinal)
                )
                {
                    end++;
                }

                end = Math.Min(end, lines.Length - 1);
                yield return new Block(Kind.Code, i, end);
                i = end + 1;
                continue;
            }

            var h = HeadingRe().Match(line);
            if (h.Success)
            {
                yield return new Block(
                    Kind.Heading,
                    i,
                    i,
                    h.Groups[1].Length,
                    CleanHeading(h.Groups[2].Value)
                );
                i++;
                continue;
            }

            if (trimmed.StartsWith('|'))
            {
                var end = i;
                while (end + 1 < lines.Length && lines[end + 1].TrimStart().StartsWith('|'))
                {
                    end++;
                }

                yield return new Block(Kind.PipeTable, i, end);
                i = end + 1;
                continue;
            }

            if (line.Contains("<table", StringComparison.OrdinalIgnoreCase))
            {
                var depth = 0;
                var end = i;
                for (; end < lines.Length; end++)
                {
                    depth += Count(lines[end], "<table") - Count(lines[end], "</table>");
                    if (depth <= 0)
                    {
                        break;
                    }
                }

                end = Math.Min(end, lines.Length - 1);
                yield return new Block(Kind.HtmlTable, i, end);
                i = end + 1;
                continue;
            }

            var stop = i;
            while (stop + 1 < lines.Length)
            {
                var next = lines[stop + 1];
                var t = next.TrimStart();
                if (
                    t.Length == 0
                    || t.StartsWith('|')
                    || t.StartsWith("```", StringComparison.Ordinal)
                    || t.StartsWith("~~~", StringComparison.Ordinal)
                    || HeadingRe().IsMatch(next)
                    || next.Contains("<table", StringComparison.OrdinalIgnoreCase)
                )
                {
                    break;
                }

                stop++;
            }

            yield return new Block(Kind.Text, i, stop);
            i = stop + 1;
        }
    }

    /// <summary>A block as units of at most MaxChars; tables are cut between rows and repeat their header.</summary>
    private static IEnumerable<Unit> Units(string[] lines, Block block)
    {
        var whole = Clean(Join(lines, block.From, block.To));
        if (whole.Length <= MaxChars)
        {
            yield return new Unit(block.From, block.To, whole);
            yield break;
        }

        // Header rows and body rows, each a line range.
        var header = (block.From, To: block.From - 1);
        var rows = new List<(int From, int To)>();
        switch (block.Kind)
        {
            case Kind.PipeTable:
                header = (block.From, block.From);
                if (block.From + 1 <= block.To && SeparatorRe().IsMatch(lines[block.From + 1]))
                {
                    header = (block.From, block.From + 1);
                }

                for (var i = header.To + 1; i <= block.To; i++)
                {
                    rows.Add((i, i));
                }

                break;
            case Kind.HtmlTable:
                var head = -1;
                for (var i = block.From; i <= block.To; i++)
                {
                    if (lines[i].Contains("<tbody", StringComparison.OrdinalIgnoreCase))
                    {
                        break;
                    }

                    if (lines[i].Contains("</thead>", StringComparison.OrdinalIgnoreCase))
                    {
                        head = i;
                        break;
                    }
                }

                if (head < 0)
                {
                    // No header: the opening tags up to the first row are dropped from every piece.
                    head = block.From;
                    while (
                        head < block.To
                        && !lines[head].Contains("<tr", StringComparison.OrdinalIgnoreCase)
                    )
                    {
                        head++;
                    }

                    header = (block.From, head - 1);
                    head--;
                }
                else
                {
                    header = (block.From, head);
                }

                var from = head + 1;
                for (var i = from; i <= block.To; i++)
                {
                    if (
                        lines[i].Contains("</tr>", StringComparison.OrdinalIgnoreCase)
                        || i == block.To
                    )
                    {
                        rows.Add((from, i));
                        from = i + 1;
                    }
                }

                break;
            default:
                for (var i = block.From; i <= block.To; i++)
                {
                    rows.Add((i, i));
                }

                break;
        }

        var headerText = header.To >= header.From ? Clean(Join(lines, header.From, header.To)) : "";
        var budget = Math.Max(MaxChars / 2, MaxChars - headerText.Length - 1);
        var group = new List<(int From, int To, string Text)>();
        var size = 0;
        var first = true;

        IEnumerable<Unit> Emit()
        {
            if (group.Count == 0)
            {
                yield break;
            }

            var body = string.Join('\n', group.Select(g => g.Text));
            var text = headerText.Length > 0 ? headerText + "\n" + body : body;
            var unitFrom = first && header.To >= header.From ? header.From : group[0].From;
            yield return new Unit(unitFrom, group[^1].To, text);
            first = false;
            group.Clear();
            size = 0;
        }

        foreach (var (from, to) in rows)
        {
            var text = Clean(Join(lines, from, to));
            if (text.Length == 0)
            {
                continue;
            }

            if (text.Length > budget)
            {
                foreach (var unit in Emit())
                {
                    yield return unit;
                }

                // One row or line longer than a passage: cut it by characters, each piece under the header.
                for (var at = 0; at < text.Length; at += budget)
                {
                    group.Add((from, to, text.Substring(at, Math.Min(budget, text.Length - at))));
                    foreach (var unit in Emit())
                    {
                        yield return unit;
                    }
                }

                continue;
            }

            if (size + text.Length + 1 > budget)
            {
                foreach (var unit in Emit())
                {
                    yield return unit;
                }
            }

            group.Add((from, to, text));
            size += text.Length + 1;
        }

        foreach (var unit in Emit())
        {
            yield return unit;
        }
    }

    private static string Join(string[] lines, int from, int to)
    {
        return string.Join('\n', lines, from, to - from + 1);
    }

    private static int Count(string line, string tag)
    {
        var n = 0;
        for (
            var at = line.IndexOf(tag, StringComparison.OrdinalIgnoreCase);
            at >= 0;
            at = line.IndexOf(tag, at + tag.Length, StringComparison.OrdinalIgnoreCase)
        )
        {
            n++;
        }

        return n;
    }

    /// <summary>The text that is embedded, indexed and returned: tags, entities, escapes and emphasis removed.</summary>
    public static string Clean(string raw)
    {
        var s = BreakRe().Replace(raw, "\n");
        s = CellRe().Replace(s, " | ");
        s = TagRe().Replace(s, "");
        s = WebUtility.HtmlDecode(s);
        s = EscapeRe().Replace(s, "$1");
        // pymupdf writes "set to**Y**(authorised)": the bold marks go, the word boundary they carried stays.
        s = s.Replace("**", " ", StringComparison.Ordinal).Replace(' ', ' ');

        var output = new StringBuilder(s.Length);
        var blank = 0;
        foreach (var rawLine in s.Split('\n'))
        {
            var line = SpaceRe().Replace(rawLine, " ").Trim();
            line = HeadingMarkRe().Replace(line, "");
            if (
                SeparatorRe().IsMatch(line)
                || (line.Trim('|', ' ').Length == 0 && line.Contains('|'))
            )
            {
                continue;
            }

            if (line.Length == 0)
            {
                if (++blank > 1 || output.Length == 0)
                {
                    continue;
                }
            }
            else
            {
                blank = 0;
            }

            output.Append(line).Append('\n');
        }

        return output.ToString().Trim();
    }

    private static string CleanHeading(string raw)
    {
        var s = Clean(raw).Replace('\n', ' ');
        s = AnchorRe().Replace(s, "");
        return s.Trim().Trim('_', '*', '#', ' ').Trim();
    }

    private static string Unquote(string s)
    {
        if (s.Length >= 2 && s[0] == '"' && s[^1] == '"')
        {
            return s[1..^1].Replace("\\\\", "\\").Replace("\\\"", "\"");
        }

        if (s.Length >= 2 && s[0] == '\'' && s[^1] == '\'')
        {
            return s[1..^1].Replace("''", "'");
        }

        return s;
    }

    [GeneratedRegex(@"^([A-Za-z_][\w-]*):\s*(.*)$")]
    private static partial Regex FrontMatterRe();

    [GeneratedRegex(@"^(#{1,6})\s+(.*?)\s*#*\s*$")]
    private static partial Regex HeadingRe();

    [GeneratedRegex(@"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")]
    private static partial Regex SeparatorRe();

    [GeneratedRegex(
        @"<br\s*/?>|</p>|</tr>|</li>|</h[1-6]>|</blockquote>|</div>",
        RegexOptions.IgnoreCase
    )]
    private static partial Regex BreakRe();

    [GeneratedRegex(@"</t[dh]>", RegexOptions.IgnoreCase)]
    private static partial Regex CellRe();

    [GeneratedRegex(@"<!--.*?-->|<[A-Za-z/!][^>]*>", RegexOptions.Singleline)]
    private static partial Regex TagRe();

    [GeneratedRegex(@"\\([\\`*_{}\[\]()#+\-.!|<>~""'$])")]
    private static partial Regex EscapeRe();

    [GeneratedRegex(@"[ \t]+")]
    private static partial Regex SpaceRe();

    [GeneratedRegex(@"^#{1,6}\s+")]
    private static partial Regex HeadingMarkRe();

    [GeneratedRegex(@"\{#[^}]*\}|\[\d+\]\(#[^)]*\)")]
    private static partial Regex AnchorRe();

    private enum Kind
    {
        Text,
        Code,
        PipeTable,
        HtmlTable,
        Heading,
    }

    private readonly record struct Block(
        Kind Kind,
        int From,
        int To,
        int Level = 0,
        string Title = ""
    );

    private readonly record struct Unit(int From, int To, string Text);
}
