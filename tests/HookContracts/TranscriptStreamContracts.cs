using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using MemFind;
using MemFind.Chats;
using MemFind.Usage;
using Microsoft.Data.Sqlite;
using ZstdSharp;

namespace HookContracts;

internal static class TranscriptStreamContracts
{
    private const string Header = """{"type":"session_meta","payload":{"id":"session","cwd":"/project"}}""";
    private const string Relative = "rollouts/session.jsonl";

    public static void Run(string root)
    {
        var directory = Path.Combine(root, "transcript-stream");
        Directory.CreateDirectory(directory);
        Append(Path.Combine(directory, "append.jsonl"));
        ShowContext(Path.Combine(directory, "context.jsonl"));
        Backfill(Path.Combine(directory, "backfill"));
    }

    private static void Append(string path)
    {
        var complete = Encoding.UTF8.GetBytes(Header + "\r\n" + Message("résumé") + "\r\n");
        var tail = Encoding.UTF8.GetBytes(Message("café") + "\r\n");
        var split = Array.IndexOf(tail, (byte)0xc3) + 1;
        using (var stream = File.Create(path))
        {
            stream.Write(complete);
            stream.Write(tail.AsSpan(0, split));
        }

        var first = TranscriptIndexing.ParseFile(path, Relative, 0, 0, null, true);
        Check(first.Consumed == complete.Length && first.Lines == 2, "checkpoint before partial UTF-8 line");
        Check(first.Items.Single().Text == "résumé", "CRLF preserves UTF-8 text");

        using (var stream = File.Open(path, FileMode.Append))
        {
            stream.Write(tail.AsSpan(split));
        }

        var resumed = TranscriptIndexing.ParseFile(path, Relative, first.Consumed, first.Lines, null, true);
        Check(resumed.Consumed == complete.Length + tail.Length && resumed.Lines == 1, "checkpoint after append");
        var item = resumed.Items.Single();
        Check(item.Text == "café" && item.File == Relative && item.Line == 3 && item.Uuid == "session:3", "appended message retains file, line and fallback UUID");
    }

    private static void ShowContext(string path)
    {
        const int boundary = 1 << 22;
        const int maxLineBytes = 1 << 26;
        const string textStart = """
            ","type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"
            """;
        var padding = new byte[1 << 16];
        Array.Fill(padding, (byte)' ');
        var repeated = new string('a', 1200);
        var firstChunk = "é \"quoted\" \\ path\n" + repeated;
        var secondChunk = new string('b', 700);
        long length;
        using (var stream = File.Create(path))
        {
            Write(stream, Header + "\r\n");
            Write(stream, "{\"ignored\":\"");
            Pad(stream, padding, boundary - 1 - (int)stream.Position - textStart.Length);
            Write(stream, textStart);
            Write(stream, """é \"quoted\" \\ path\n""" + repeated);
            Write(
                stream,
                """
                "},{"type":"input_image","text":"image"},{"type":"input_text","text":"
                """
            );
            Write(stream, secondChunk + "\"}]}}\r\n");
            Write(stream, Message("malformed")[..^1] + "\r\n");
            Write(stream, Message("oversized"));
            Pad(stream, padding, maxLineBytes);
            Write(stream, "\r\n" + Message("anchor") + "\r\n" + Message("after") + "\r\n");
            length = stream.Position;
        }

        var parsed = TranscriptIndexing.ParseFile(path, Relative, 0, 0, null, true);
        Check(parsed.Consumed == length && parsed.Lines == 6, "complete lines counted through oversized record");
        Check(
            parsed.Items.Select(item => (item.Line, item.Chunk, item.Text)).SequenceEqual([(2L, 0, firstChunk), (2L, 1, secondChunk), (5L, 0, "anchor"), (6L, 0, "after")]),
            "segmented text joins in order and malformed, oversized and image content are skipped"
        );
        Check(parsed.Items.All(item => item is { File: Relative, Source: "codex", Session: "session", Cwd: "/project" }), "parsed chunks retain transcript metadata");

        using var output = new MemoryStream();
        Check(Show.Run(path, 5, 1, true, true, output) == 0, "show finds anchor after skipped records");
        var shown = Encoding
            .UTF8.GetString(output.ToArray())
            .Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Select(line => JsonSerializer.Deserialize(line, Ctx.Default.Shown)!)
            .ToArray();
        Check(
            shown
                .Select(item => (item.Line, item.Anchor, item.Text))
                .SequenceEqual([(2L, false, firstChunk + "\n\n" + secondChunk), (5L, true, "anchor"), (6L, false, "after")])
                && shown[1].Uuid == parsed.Items[2].Uuid,
            "show retains transcript lines, joined text, anchor UUID and kept neighbours"
        );
    }

    private static void Backfill(string store)
    {
        var sessions = Path.Combine(store, "sessions");
        Directory.CreateDirectory(sessions);
        var first = Header + "\r\n{bad\r" + Opened("first.md");
        var contents = first.PadRight((1 << 16) - 1) + "\r\n\n" + Opened("replacement.md").Replace("replacement.md", "�.md", StringComparison.Ordinal);
        Encoding[] encodings = [new UTF8Encoding(false), new UTF8Encoding(true), Encoding.Unicode, Encoding.BigEndianUnicode, Encoding.UTF32, new UTF32Encoding(true, true)];
        for (var i = 0; i < encodings.Length; i++)
        {
            var encoding = encodings[i];
            File.WriteAllText(Path.Combine(sessions, $"history-{i}.jsonl"), contents, encoding);
        }

        var utf8 = Encoding.UTF8.GetBytes(contents);
        var invalid = Array.IndexOf(utf8, (byte)0xef);
        using (var stream = File.Create(Path.Combine(sessions, "history-invalid.jsonl")))
        {
            stream.Write(utf8.AsSpan(0, invalid));
            stream.WriteByte(0xff);
            stream.Write(utf8.AsSpan(invalid + 3));
        }

        using var compressor = new Compressor();
        File.WriteAllBytes(Path.Combine(sessions, "history.jsonl.zst"), compressor.Wrap(utf8));
        var dbPath = Path.Combine(store, "hits.db");
        var oldSessions = Paths.CodexSessions;
        var oldOutput = Console.Out;
        using var output = new StringWriter();
        try
        {
            Paths.CodexSessions = sessions;
            Console.SetOut(output);
            Check(HistoryBackfill.Run(store, dbPath, TranscriptSources.Codex, true) == 0, "backfill completes");
            Check(HistoryBackfill.Run(store, dbPath, TranscriptSources.Codex, true) == 0, "backfill is repeatable");
        }
        finally
        {
            Console.SetOut(oldOutput);
            Paths.CodexSessions = oldSessions;
        }

        Check(output.ToString().Contains("16 malformed JSON lines", StringComparison.Ordinal), "backfill reports malformed rows");
        using var db = new SqliteConnection($"Data Source={dbPath};Pooling=False");
        db.Open();
        Check((long)Db.Scalar(db, "SELECT count(*) FROM events")! == 2, "backfill deduplicates across encodings and replay");
        foreach (var (line, file) in new[] { (3, "first.md"), (5, "�.md") })
        {
            var key = SHA256.HashData(Encoding.UTF8.GetBytes($"codex\0session\0opened\0line/{line}"));
            Check(
                (long)
                    Db.Scalar(
                        db,
                        """
                        SELECT count(*) FROM events e JOIN hits h ON h.event_id = e.id
                        JOIN sources s ON s.id = h.source_id
                        WHERE e.event_key = $key AND e.provider = 'codex' AND e.session = 'session'
                              AND e.turn = 'turn' AND e.action = 'opened' AND s.file = $file
                        """,
                        ("$key", key[..16]),
                        ("$file", file)
                    )! == 1,
                "backfill preserves receipt line identity and content"
            );
        }

        string Opened(string file) =>
            JsonSerializer.Serialize(
                new
                {
                    type = "event_msg",
                    timestamp = "2026-10-22T12:00:00Z",
                    payload = new
                    {
                        type = "item_completed",
                        turn_id = "turn",
                        item = new
                        {
                            type = "CommandExecution",
                            status = "completed",
                            command = new[] { "sh", "-c", $"cat '{file}'" },
                            cwd = store,
                            exit_code = 0,
                            aggregated_output = "recorded output",
                        },
                    },
                }
            );
    }

    private static string Message(string text)
    {
        return $$$"""{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"{{{text}}}"}]}}""";
    }

    private static void Pad(Stream stream, byte[] buffer, int count)
    {
        while (count > 0)
        {
            var take = Math.Min(count, buffer.Length);
            stream.Write(buffer.AsSpan(0, take));
            count -= take;
        }
    }

    private static void Write(Stream stream, string text)
    {
        stream.Write(Encoding.UTF8.GetBytes(text));
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new Exception(message);
        }
    }
}
