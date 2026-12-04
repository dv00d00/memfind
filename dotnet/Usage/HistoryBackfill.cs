using System.Buffers;
using System.IO.Pipelines;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Unicode;
using MemFind.Chats;

namespace MemFind.Usage;

internal static class HistoryBackfill
{
    public static int Run(
        string store,
        string database,
        TranscriptSources providers,
        bool includeAgents
    )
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
            var archived = Path.Combine(
                Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Paths.CodexSessions))!,
                "archived_sessions"
            );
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

                    using var stream = TranscriptFiles.Open(path);
                    using var transaction = log.BeginBatch();
                    long added = 0,
                        hits = 0,
                        repeated = 0;
                    var input = new HistoryInput(
                        store,
                        (session, turn, key, at, action, results) =>
                        {
                            if (results.Count == 0)
                            {
                                return;
                            }

                            // Inherited family copies retain globally unique tool IDs. Ordinals are local to a session.
                            var scope = key.StartsWith("global:", StringComparison.Ordinal)
                                ? ""
                                : session;
                            var bytes = SHA256.HashData(
                                Encoding.UTF8.GetBytes($"{provider}\0{scope}\0{action}\0{key}")
                            );
                            if (
                                log.Insert(
                                    new Guid(bytes.AsSpan(0, 16), true),
                                    at,
                                    action,
                                    provider,
                                    session,
                                    turn,
                                    results
                                )
                            )
                            {
                                added++;
                                hits += results.Count;
                            }
                            else
                            {
                                repeated++;
                            }
                        }
                    );
                    Action<JsonElement, long> read =
                        provider == "claude"
                            ? new ClaudeUsageHistory(path, input).Read
                            : new CodexUsageHistory(path, input).Read;
                    ReadRecords(stream, read, () => malformed++);

                    transaction.Commit();
                    files++;
                    inserted += added;
                    rows += hits;
                    duplicates += repeated;
                }
                catch (Exception e)
                    when (e is IOException or UnauthorizedAccessException or InvalidDataException)
                {
                    failures++;
                    Console.Error.WriteLine($"Unable to read {path}: {e.Message}");
                }
            }

            Console.WriteLine(
                $"{provider}: {files} transcripts, {inserted} new events, {rows} new hits, "
                    + $"{duplicates} already seen, {malformed} malformed JSON lines"
            );
        }
    }

    private static void ReadRecords(Stream stream, Action<JsonElement, long> read, Action malformed)
    {
        var reader = PipeReader.Create(stream, Jsonl.Options);
        try
        {
            var prefix = reader.ReadAtLeastAsync(4).AsTask().GetAwaiter().GetResult().Buffer;
            Span<byte> bom = stackalloc byte[(int)Math.Min(prefix.Length, 4)];
            prefix.Slice(0, bom.Length).CopyTo(bom);
            var utf8Bom = bom.StartsWith(Encoding.UTF8.Preamble);
            reader.AdvanceTo(prefix.GetPosition(utf8Bom ? 3 : 0));

            if (bom.StartsWith(Encoding.Unicode.Preamble)
                || bom.StartsWith(Encoding.BigEndianUnicode.Preamble)
                || bom.StartsWith<byte>([0x00, 0x00, 0xfe, 0xff]))
            {
                using var text = new StreamReader(reader.AsStream(leaveOpen: true));
                long number = 0;
                while (text.ReadLine() is { } line)
                {
                    ReadRecord(default, line, ++number);
                }
            }
            else
            {
                Jsonl.ReadTextLines(
                    reader,
                    (line, number) =>
                    {
                        ReadRecord(line, null, number);
                        return true;
                    }
                );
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
