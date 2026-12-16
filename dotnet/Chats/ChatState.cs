namespace MemFind.Chats;

internal sealed record ChatFileState(long Id, string Path, long FileSize, long Length, long Lines, string LastWriteUtc, byte[] PrefixHash, int ItemsCount);
