namespace MemFind.Chats;

internal sealed class ChatItem
{
    public int Characters;
    public int Chunk;
    public string Cwd = "";
    public string File = "";
    public long Line;
    public string Preview = "";
    public string Role = "";
    public string Session = "";
    public string Source = "";

    /// <summary>The whole chunk; kept only by a parse without an embedder (the full-text index).</summary>
    public string Text = "";

    public int[] Tokens = [];
    public string Ts = "";
    public string Uuid = "";
}
