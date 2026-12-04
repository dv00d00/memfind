namespace MemFind.Memories;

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
