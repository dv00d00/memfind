using System.Buffers;
using System.IO.Pipelines;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Unicode;
using MemFind.Chats;
using Microsoft.Data.Sqlite;

namespace MemFind.Usage;

internal static class HistoryBackfill
{
    private static readonly byte[] EmptyHash = SHA256.HashData(ReadOnlySpan<byte>.Empty);

    public static int Run(string store, string database, TranscriptSources providers, bool includeAgents, bool full = false, TextWriter? report = null)
    {
        using var log = new HitLog(database);
        var failures = 0;
        if (providers.HasFlag(TranscriptSources.Claude))
        {
            Scan("claude", TranscriptFiles.Discover(Paths.ClaudeProjects, includeAgents));
        }

        if (providers.HasFlag(TranscriptSources.Codex))
        {
            var paths = TranscriptFiles.Discover(Paths.CodexSessions, includeAgents);
            var archived = Path.Combine(Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Paths.CodexSessions))!, "archived_sessions");
            paths.AddRange(TranscriptFiles.Discover(archived, includeAgents));
            Scan("codex", paths.Distinct(Paths.Comparer));
        }

        return failures == 0 ? 0 : 1;

        void Scan(string provider, IEnumerable<string> paths)
        {
            long files = 0,
                malformed = 0,
                inserted = 0,
                rows = 0,
                duplicates = 0;
            foreach (var path in paths)
            {
                try
                {
                    if (!includeAgents && provider == "codex" && Transcript.Inspect(path).Agent)
                    {
                        continue;
                    }

                    using var transaction = log.BeginBatch();
                    var (added, hits, repeated) = Resume(log, transaction, store, provider, path, full, () => malformed++);

                    transaction.Commit();
                    files++;
                    inserted += added;
                    rows += hits;
                    duplicates += repeated;
                }
                catch (Exception e) when (e is IOException or UnauthorizedAccessException or InvalidDataException)
                {
                    failures++;
                    Console.Error.WriteLine($"Unable to read {path}: {e.Message}");
                }
            }

            (report ?? Console.Out).WriteLine(
                $"{provider}: {files} transcripts, {inserted} new events, {rows} new hits, " + $"{duplicates} already seen, {malformed} malformed JSON lines"
            );
        }
    }

    /// <summary>
    ///     Records one transcript's hits from the turn where the previous read stopped, and stops reading once
    ///     <see cref="Environment.TickCount64" /> reaches <paramref name="until" />. Paths outside the Claude and Codex
    ///     transcript roots are ignored.
    /// </summary>
    public static void Resume(string store, string database, string path, long until)
    {
        var archived = Path.Combine(Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Paths.CodexSessions))!, "archived_sessions");
        var provider =
            HistoryInput.Relative(Paths.ClaudeProjects, path) != null ? "claude"
            : HistoryInput.Relative(Paths.CodexSessions, path) != null || HistoryInput.Relative(archived, path) != null ? "codex"
            : null;
        if (provider == null)
        {
            return;
        }

        using var log = new HitLog(database);
        using var transaction = log.BeginBatch();
        Resume(log, transaction, store, provider, path, false, () => { }, () => Environment.TickCount64 < until);
        transaction.Commit();
    }

    /// <summary>
    ///     Records one transcript's hits from the turn where the previous read stopped, unless <paramref name="full" />.
    ///     The caller's transaction commits the rows and the new position together. Reading stops early when
    ///     <paramref name="more" /> returns false.
    /// </summary>
    private static (long Added, long Hits, long Repeated) Resume(
        HitLog log,
        SqliteTransaction transaction,
        string store,
        string provider,
        string path,
        bool full,
        Action malformed,
        Func<bool>? more = null
    )
    {
        var size = new FileInfo(path).Length;
        var compressed = TranscriptFiles.IsCompressed(path);
        long from = 0,
            lines = 0;
        if (!full && log.Transcript(path, transaction) is { } saved && TailHash(path, saved.Length) is { } hash && hash.AsSpan().SequenceEqual(saved.TailHash))
        {
            if (saved.FileSize == size)
            {
                return default;
            }

            // A compressed transcript has no byte offsets to resume from; its saved position is always 0.
            (from, lines) = (saved.Length, saved.Lines);
        }

        var next = (Length: from, Lines: lines);
        var stopped = false;
        var counts = ReadFile(
            log,
            store,
            provider,
            path,
            malformed,
            from,
            lines,
            compressed ? null : (offset, line) => next = (offset, line),
            more == null ? null : () => more() || !(stopped = true)
        );
        if (TailHash(path, next.Length) is { } tail)
        {
            // A stopped read saves size -1, which no file matches, so the next read resumes instead of skipping.
            log.SaveTranscript(path, next.Length, next.Lines, stopped ? -1 : size, tail);
        }

        return counts;
    }

    // Resuming reads from the start of a turn, so the turn's records rebuild the parser state they need.
    private static (long Added, long Hits, long Repeated) ReadFile(
        HitLog log,
        string store,
        string provider,
        string path,
        Action malformed,
        long from,
        long fromLine,
        Action<long, long>? turnStarted,
        Func<bool>? more = null
    )
    {
        long added = 0,
            hits = 0,
            repeated = 0;
        var input = new HistoryInput(store, (session, turn, key, at, action, results) =>
        {
            if (results.Count == 0)
            {
                return;
            }

            // Inherited family copies retain globally unique tool IDs. Ordinals are local to a session.
            var scope = key.StartsWith("global:", StringComparison.Ordinal) ? "" : session;
            var bytes = SHA256.HashData(Encoding.UTF8.GetBytes($"{provider}\0{scope}\0{action}\0{key}"));
            if (log.Insert(new Guid(bytes.AsSpan(0, 16), true), at, action, provider, session, turn, results))
            {
                added++;
                hits += results.Count;
            }
            else
            {
                repeated++;
            }
        });
        Action<JsonElement, long> read;
        Func<bool> started;
        if (provider == "claude")
        {
            var history = new ClaudeUsageHistory(path, input);
            (read, started) = (history.Read, () => history.TurnStarted);
        }
        else
        {
            var history = new CodexUsageHistory(path, input);
            (read, started) = (history.Read, () => history.TurnStarted);
        }

        using var stream = TranscriptFiles.Open(path);
        if (from > 0)
        {
            // Codex keeps the session from the first record for the whole file.
            ReadRecords(stream, read, () => { }, 0, (_, line) => line == 1);
            stream.Position = from;
        }

        long start = -1;
        ReadRecords(
            stream,
            (record, line) =>
            {
                read(record, line);
                if (start >= 0 && started())
                {
                    turnStarted?.Invoke(from + start, line - 1);
                }
            },
            malformed,
            fromLine,
            (offset, _) =>
            {
                start = offset;
                return more?.Invoke() ?? true;
            }
        );
        return (added, hits, repeated);
    }

    private static byte[]? TailHash(string path, long length)
    {
        if (length == 0)
        {
            return EmptyHash;
        }

        using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        if (file.Length < length)
        {
            return null;
        }

        var tail = new byte[Math.Min(length, 4096)];
        file.Position = length - tail.Length;
        file.ReadExactly(tail);
        return SHA256.HashData(tail);
    }

    // next receives each line's byte offset in the stream (-1 when unknown) and number, and stops reading on false.
    private static void ReadRecords(Stream stream, Action<JsonElement, long> read, Action malformed, long fromLine = 0, Func<long, long, bool>? next = null)
    {
        var reader = PipeReader.Create(stream, Jsonl.Options);
        try
        {
            var prefix = reader.ReadAtLeastAsync(4).AsTask().GetAwaiter().GetResult().Buffer;
            Span<byte> bom = stackalloc byte[(int)Math.Min(prefix.Length, 4)];
            prefix.Slice(0, bom.Length).CopyTo(bom);
            var utf8Bom = bom.StartsWith(Encoding.UTF8.Preamble);
            reader.AdvanceTo(prefix.GetPosition(utf8Bom ? 3 : 0));

            if (bom.StartsWith(Encoding.Unicode.Preamble) || bom.StartsWith(Encoding.BigEndianUnicode.Preamble) || bom.StartsWith<byte>([0x00, 0x00, 0xfe, 0xff]))
            {
                using var text = new StreamReader(reader.AsStream(leaveOpen: true));
                long number = fromLine;
                while (text.ReadLine() is { } line && (next?.Invoke(-1, number + 1) ?? true))
                {
                    ReadRecord(default, line, ++number);
                }
            }
            else
            {
                var skipped = utf8Bom ? 3 : 0;
                Jsonl.ReadTextLines(reader, (line, number, offset) =>
                {
                    if (next?.Invoke(skipped + offset, fromLine + number) == false)
                    {
                        return false;
                    }

                    ReadRecord(line, null, fromLine + number);
                    return true;
                });
            }
        }
        finally
        {
            reader.Complete();
        }

        void ReadRecord(ReadOnlySequence<byte> bytes, string? text, long number)
        {
            JsonDocument record;
            try
            {
                if (text == null && !ValidUtf8(bytes))
                {
                    text = Encoding.UTF8.GetString(bytes);
                }

                record = text == null ? JsonDocument.Parse(bytes) : JsonDocument.Parse(text);
            }
            catch (JsonException)
            {
                malformed();
                return;
            }

            using (record)
            {
                if (record.RootElement.ValueKind == JsonValueKind.Object)
                {
                    read(record.RootElement, number);
                }
            }
        }
    }

    private static bool ValidUtf8(ReadOnlySequence<byte> bytes)
    {
        if (bytes.IsSingleSegment)
        {
            return Utf8.IsValid(bytes.FirstSpan);
        }

        // The decoder keeps partial characters between segments and preserves the old reader's replacement fallback.
        var decoder = new UTF8Encoding(false, true).GetDecoder();
        Span<char> chars = stackalloc char[512];
        try
        {
            foreach (var segment in bytes)
            {
                var data = segment.Span;
                while (!data.IsEmpty)
                {
                    decoder.Convert(data, chars, false, out var used, out _, out _);
                    data = data[used..];
                }
            }

            decoder.Convert([], chars, true, out _, out _, out _);
            return true;
        }
        catch (DecoderFallbackException)
        {
            return false;
        }
    }
}
