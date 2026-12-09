using System.Buffers;
using System.IO.Pipelines;

namespace MemFind;

internal static class Jsonl
{
    private const int MaxLineBytes = 1 << 26;
    internal static readonly StreamPipeReaderOptions Options = new(bufferSize: 1 << 16, leaveOpen: true);

    public static (long Bytes, long Lines) Read(
        Stream stream,
        Func<ReadOnlySequence<byte>, long, bool> readLine,
        long maxBytes = long.MaxValue
    )
    {
        return ReadStream(stream, readLine, MaxLineBytes, includeFinalLine: false, acceptCr: false, stopOnOversized: false, maxBytes);
    }

    public static void ReadHeader(Stream stream, int maxLineBytes, Action<ReadOnlySequence<byte>> readHeader)
    {
        ReadStream(
            stream,
            (line, _) =>
            {
                if (!line.IsEmpty)
                {
                    readHeader(line);
                }

                return false;
            },
            maxLineBytes,
            includeFinalLine: true,
            acceptCr: false,
            stopOnOversized: true
        );
    }

    public static void ReadTextLines(Stream stream, Func<ReadOnlySequence<byte>, long, bool> readLine)
    {
        ReadStream(stream, readLine, long.MaxValue, includeFinalLine: true, acceptCr: true, stopOnOversized: false);
    }

    // The third argument is the byte offset where the line starts in the pipe.
    public static void ReadTextLines(PipeReader pipe, Func<ReadOnlySequence<byte>, long, long, bool> readLine)
    {
        ReadPipe(pipe, readLine, long.MaxValue, includeFinalLine: true, acceptCr: true, stopOnOversized: false);
    }

    private static (long Bytes, long Lines) ReadStream(
        Stream stream,
        Func<ReadOnlySequence<byte>, long, bool> readLine,
        long maxLineBytes,
        bool includeFinalLine,
        bool acceptCr,
        bool stopOnOversized,
        long maxBytes = long.MaxValue
    )
    {
        var pipe = PipeReader.Create(stream, Options);
        try
        {
            return ReadPipe(pipe, (line, number, _) => readLine(line, number), maxLineBytes, includeFinalLine, acceptCr, stopOnOversized, maxBytes);
        }
        finally
        {
            pipe.Complete();
        }
    }

    // Each callback borrows the line until it returns. Empty sequences also represent oversized lines.
    private static (long Bytes, long Lines) ReadPipe(
        PipeReader pipe,
        Func<ReadOnlySequence<byte>, long, long, bool> readLine,
        long maxLineBytes,
        bool includeFinalLine,
        bool acceptCr,
        bool stopOnOversized,
        long maxBytes = long.MaxValue
    )
    {
        if (maxBytes <= 0)
        {
            return default;
        }

        var delimiters = acceptCr ? "\r\n"u8 : "\n"u8;
        long bytes = 0;
        long lines = 0;
        long lineBytes = 0;
        var skipLf = false;
        SequencePosition scanned = default;

        while (true)
        {
            var pending = pipe.ReadAsync();
            var read = pending.IsCompletedSuccessfully ? pending.Result : pending.AsTask().GetAwaiter().GetResult();
            var buffer = read.Buffer;
            var discarded = lineBytes >= maxLineBytes ? lineBytes : 0;
            var remaining = maxBytes - bytes - discarded;
            var atLimit = buffer.Length >= remaining;
            if (atLimit)
            {
                buffer = buffer.Slice(0, remaining);
            }

            var consumed = buffer.Start;
            try
            {
                // The previous scan position belongs to the retained segments of the incomplete line.
                var reader = new SequenceReader<byte>(lineBytes > 0 && lineBytes < maxLineBytes ? buffer.Slice(scanned) : buffer);
                if (skipLf && reader.TryPeek(out var first))
                {
                    skipLf = false;
                    if (first == (byte)'\n')
                    {
                        reader.Advance(1);
                        consumed = reader.Position;
                        bytes++;
                    }
                }

                while (reader.TryReadToAny(out ReadOnlySequence<byte> suffix, delimiters, advancePastDelimiter: false))
                {
                    var length = lineBytes + suffix.Length;
                    var line = length < maxLineBytes ? buffer.Slice(consumed, reader.Position) : default;
                    reader.TryRead(out var delimiter);
                    var start = bytes;
                    bytes += length + 1;
                    if (delimiter == (byte)'\r')
                    {
                        skipLf = reader.End;
                        if (reader.IsNext((byte)'\n', advancePast: true))
                        {
                            bytes++;
                        }
                    }

                    consumed = reader.Position;
                    lineBytes = 0;
                    if (!readLine(line, ++lines, start))
                    {
                        return (bytes, lines);
                    }
                }

                lineBytes += reader.Remaining;
                if (lineBytes >= maxLineBytes)
                {
                    if (stopOnOversized)
                    {
                        return (bytes, lines);
                    }

                    consumed = buffer.End;
                }

                if (read.IsCompleted || atLimit)
                {
                    if (includeFinalLine && lineBytes > 0)
                    {
                        readLine(buffer.Slice(consumed), ++lines, bytes);
                        bytes += lineBytes;
                        consumed = buffer.End;
                    }

                    return (bytes, lines);
                }

                scanned = buffer.End;
            }
            finally
            {
                pipe.AdvanceTo(consumed, buffer.End);
            }
        }
    }
}
