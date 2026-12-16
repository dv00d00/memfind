namespace MemFind.Search;

/// <summary>What the serve host needs from a query embedder: one normalised vector per query.</summary>
internal interface IQueryEmbedder : IDisposable
{
    float[] EmbedQuery(string query);
}
