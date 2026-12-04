namespace MemFind.Chats;

internal sealed class ChatState
{
    public string Model { get; init; } = "";
    public int Dim { get; init; }
    public bool IncludeAgents { get; init; }
    public TranscriptSources Sources { get; init; } = TranscriptSources.All;
    public List<ChatFileState> Files { get; } = [];
}

internal sealed record ChatFileState(
    long Id,
    string Path,
    long FileSize,
    long Length,
    long Lines,
    string LastWriteUtc,
    byte[] PrefixHash,
    int ItemsCount
);
