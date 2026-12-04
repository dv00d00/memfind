namespace MemFind.Chats;

internal sealed class ParseResult
{
    public long Consumed;
    public List<ChatItem> Items = [];
    public long Lines;
}
