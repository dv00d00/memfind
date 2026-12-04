namespace MemFind.Documents;

/// <summary>A Markdown document split for retrieval: YAML front matter plus passages.</summary>
internal sealed record DocParse(Dictionary<string, string> Meta, List<DocPassage> Passages)
{
    public string Get(string key)
    {
        return Meta.TryGetValue(key, out var value) ? value : "";
    }
}

/// <summary>One retrievable piece of a Markdown document: a 1-based inclusive line range and its heading path.</summary>
internal sealed record DocPassage(int LineFrom, int LineTo, string Heading, string Text);
