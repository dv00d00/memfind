using System.Buffers;
using System.Security.Cryptography;
using System.Text;

namespace MemFind;

internal static class ContentHash
{
    public static string Sha256(ReadOnlySpan<byte> bytes)
    {
        Span<byte> hash = stackalloc byte[SHA256.HashSizeInBytes];
        SHA256.HashData(bytes, hash);
        return Convert.ToHexStringLower(hash);
    }

    // A passage always includes a newline, even when its heading is empty. Memories have no prefix.
    public static string Utf8(string text, string? heading = null)
    {
        var chars = checked(text.Length + (heading is null ? 0 : heading.Length + 1));
        var buffer = ArrayPool<byte>.Shared.Rent(Encoding.UTF8.GetMaxByteCount(chars));
        try
        {
            var written = 0;
            if (heading is not null)
            {
                written = Encoding.UTF8.GetBytes(heading, buffer);
                buffer[written++] = (byte)'\n';
            }
            written += Encoding.UTF8.GetBytes(text, buffer.AsSpan(written));
            return Sha256(buffer.AsSpan(0, written));
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }
}
