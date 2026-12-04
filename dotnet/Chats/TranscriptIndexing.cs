using System.Buffers;
using MemFind.Search;

namespace MemFind.Chats;

internal static class TranscriptIndexing
{
    private const int PreviewChars = 300;

    public static ParseResult ParseFile(
        string path,
        string relative,
        long from,
        long fromLine,
        Embedder? embedder,
        bool includeAgents,
        long to = long.MaxValue
    )
    {
        var result = new ParseResult { Consumed = from };
        var transcript = Transcript.Inspect(path);

        using var stream = TranscriptFiles.Open(path);
        var length = stream.CanSeek ? Math.Min(stream.Length, to) : long.MaxValue;
        if (from >= length)
        {
            result.Consumed = length;
            return result;
        }

        if (stream.CanSeek)
        {
            stream.Position = from;
        }

        var (bytes, lines) = Jsonl.Read(
            stream,
            (line, number) =>
            {
                if (!line.IsEmpty)
                {
                    ReadLine(line, relative, fromLine + number, includeAgents, embedder, result, transcript);
                }

                return true;
            },
            maxBytes: to == long.MaxValue ? long.MaxValue : length - from
        );
        result.Consumed = from + bytes;
        result.Lines = lines;
        return result;
    }

    private static void ReadLine(
        ReadOnlySequence<byte> line,
        string relative,
        long number,
        bool includeAgents,
        Embedder? embedder,
        ParseResult result,
        Transcript transcript
    )
    {
        if (!transcript.TryRead(line, number, includeAgents, out var message))
        {
            return;
        }

        var chunks = TextChunks.Split(message.Text, transcript.Codex ? 1 : ClaudeMessages.MinChars);
        for (var i = 0; i < chunks.Count; i++)
        {
            var chunk = chunks[i];
            result.Items.Add(
                new ChatItem
                {
                    File = relative,
                    Source = transcript.Source,
                    Characters = chunk.Length,
                    Session = message.Session,
                    Cwd = message.Cwd,
                    Role = message.Role,
                    Ts = message.Ts,
                    Uuid = message.Uuid,
                    Line = number,
                    Chunk = i,
                    Preview = chunk.Length <= PreviewChars ? chunk : chunk[..PreviewChars],
                    Tokens = embedder is null
                        ? []
                        : embedder.Encode(
                            embedder.Spec.DocPrefix + chunk,
                            embedder.Spec.ChatMaxTokens
                        ),
                    Text = embedder is null ? chunk : "",
                }
            );
        }
    }
}
