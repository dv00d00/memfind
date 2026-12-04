namespace MemFind.Documents;

/// <summary>A Markdown document split for retrieval: YAML front matter plus passages.</summary>
internal sealed record DocParse(Dictionary<string, string> Meta, List<DocPassage> Passages)
{
    public string Get(string key)
    {
        return Meta.TryGetValue(key, out var value) ? value : "";
    }
}
