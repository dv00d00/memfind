using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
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
            Scan("claude", Chats.Chats.Discover(Paths.ClaudeProjects, includeAgents));
        }

        if (providers.HasFlag(TranscriptSources.Codex))
        {
            var paths = Chats.Chats.Discover(Paths.CodexSessions, includeAgents);
            var archived = Path.Combine(
                Path.GetDirectoryName(Path.TrimEndingDirectorySeparator(Paths.CodexSessions))!,
                "archived_sessions"
            );
            paths.AddRange(Chats.Chats.Discover(archived, includeAgents));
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

                    using var reader = new StreamReader(Transcript.Open(path));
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
                    long line = 0;
                    while (reader.ReadLine() is { } text)
                    {
                        line++;
                        JsonDocument record;
                        try
                        {
                            record = JsonDocument.Parse(text);
                        }
                        catch (JsonException)
                        {
                            malformed++;
                            continue;
                        }

                        using (record)
                        {
                            if (record.RootElement.ValueKind == JsonValueKind.Object)
                            {
                                read(record.RootElement, line);
                            }
                        }
                    }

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
}
