namespace MemFind.Search;

internal static class TextChunks
{
    private const int TargetChars = 1200;
    private const int MaxChars = 1600;

    public static List<string> Split(string text, int minChars)
    {
        var chunks = new List<string>();
        var pos = 0;

        while (pos < text.Length)
        {
            if (text.Length - pos <= MaxChars)
            {
                var tail = text[pos..].Trim();
                if (tail.Length >= minChars)
                {
                    chunks.Add(tail);
                }

                break;
            }

            var end = FindBreak(text, pos);
            var chunk = text[pos..end].Trim();
            if (chunk.Length >= minChars)
            {
                chunks.Add(chunk);
            }

            pos = end;
        }

        return chunks;
    }

    private static int FindBreak(string text, int pos)
    {
        var low = pos + TargetChars / 2;
        var high = Math.Min(text.Length, pos + MaxChars - 200);

        var paragraph = text.LastIndexOf("\n\n", high - 1, high - low, StringComparison.Ordinal);
        if (paragraph >= low)
        {
            return paragraph + 2;
        }

        for (var i = high - 1; i > low; i--)
        {
            var c = text[i];
            if (c is not ('.' or '!' or '?' or ';' or '\n'))
            {
                continue;
            }

            if (i + 1 < text.Length && !char.IsWhiteSpace(text[i + 1]))
            {
                continue;
            }

            return i + 1;
        }

        return pos + TargetChars;
    }
}
