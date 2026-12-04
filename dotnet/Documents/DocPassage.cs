namespace MemFind.Documents;

/// <summary>One retrievable piece of a Markdown document: a 1-based inclusive line range and its heading path.</summary>
internal sealed record DocPassage(int LineFrom, int LineTo, string Heading, string Text);
