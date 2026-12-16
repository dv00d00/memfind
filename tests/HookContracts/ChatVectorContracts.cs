using System.Text;
using MemFind;
using MemFind.Chats;
using MemFind.Search;
using Microsoft.Data.Sqlite;

namespace HookContracts;

internal static class ChatVectorContracts
{
    public static void Run(string root)
    {
        var store = Path.Combine(root, "chat-vectors");
        var first = ModelSpec.Gemma;
        using var db = SearchDatabase.Open(store, true);
        var transcript = Path.Combine(store, "rollout.jsonl");
        var legacy = Path.Combine(store, ".memfind", $"chats{first.Suffix}.vec");
        File.WriteAllText(legacy, "broken old vector file");
        Check(!ChatIndex.Ready(db, first), "legacy chats are not searchable");

        const string header = """{"type":"session_meta","payload":{"id":"s","cwd":"/project"}}""";
        var complete = header + "\r\n" + Message("résumé") + "\r\n";
        File.WriteAllText(transcript, complete + Message("unfinished"));
        var initial = Prepare(null);
        Check(initial.Lines == 2 && initial.Length == Encoding.UTF8.GetByteCount(complete), "initial boundary");
        Publish(first, initial);
        Check(
            ChatIndex.IncludesAgents(store, first) && !ChatIndex.IncludesAgents(store, first with { Dim = first.Dim + 1 }),
            "show reads agent settings only for the active model"
        );
        var before = State();
        Check(before.FileSize > before.Length && before.ItemsCount == 1, "incomplete tail stays uncommitted");
        Check(ChatIndex.PlanFile(transcript, before) is null, "unchanged incomplete file is skipped");
        Check(ChatIndex.Stats(store, first) == (1L, first.Dim, 1L, first.Name, true), "ready model reports the transcript and vector bytes");
        Check(ChatIndex.Stats(store, first with { Dim = first.Dim + 1 }) == (0L, 0L, 0L, "", false), "model mismatch reports no chats");

        File.AppendAllText(transcript, "\n");
        var appended = Prepare(before);
        Check(appended.Work.From == before.Length && appended.Items.Single().Line == 3, "append resumes at the last complete UTF-8 boundary");
        var stamp = SearchDatabase.ChatStamp(db);
        Publish(first, appended);
        Check(stamp is not null && SearchDatabase.ChatStamp(db) == stamp + 1, "a chat write moves the stamp");
        var after = State();
        Check(after.Id == before.Id && after.Length == after.FileSize && after.ItemsCount == 2 && Paired(db), "append updates one checkpoint");
        Check(ChatIndex.Stats(store, first) == (2L, 2L * first.Dim, 1L, first.Name, true), "item and transcript counts differ after append");
        Check(
            Stored(db, first, 2) == "résumé" && Stored(db, first, 3) == "unfinished" && Text("résumé") == 1 && Text("unfinished") == 1,
            "append preserves both anchors and their full text"
        );

        File.WriteAllText(transcript, header + "\n" + Message(new string('r', 200)) + "\n");
        var rewritten = Prepare(after);
        Check(rewritten.Work.From == 0 && rewritten.Items.Single().Line == 2, "longer replacement is read whole");
        var duplicate = rewritten.Items.ToList();
        duplicate.Add(duplicate[0]);
        try
        {
            Publish(first, rewritten with { Items = duplicate });
            throw new InvalidOperationException("duplicate chat anchors were accepted");
        }
        catch (SqliteException exception) when (exception.SqliteErrorCode == 19)
        {
            Check(State().Length == after.Length && Stored(db, first, 3) == "unfinished" && Paired(db), "failed publication rolls back");
        }

        Publish(first, rewritten);
        Check(State().ItemsCount == 1 && Stored(db, first, 3) == null && Paired(db), "replacement drops old anchors");
        Check(Text(new string('r', 200)) == 1 && Text("résumé") == 0 && Text("unfinished") == 0, "replacement rewrites the full text");

        var rebuilt = Prepare(null);
        ChatIndex.Publish(db, first, false, TranscriptSources.Codex, true, [], [rebuilt], Vectors(first, 1));
        Check(
            SearchDatabase.ChatSettings(db) == (false, TranscriptSources.Codex) && !ChatIndex.IncludesAgents(store, first) && Paired(db),
            "rebuild commits config with replacement"
        );
        File.Delete(transcript);
        ChatIndex.Publish(db, first, false, TranscriptSources.Codex, false, [State().Id], [], []);
        Check(!ChatIndex.Ready(db, first) && Text(new string('r', 200)) == 0 && Paired(db), "deletion drops vectors and full text");
        Check(ChatIndex.Stats(store, first) == (0L, 0L, 0L, first.Name, false), "empty chat index reports its settings");
        Check(File.ReadAllText(legacy) == "broken old vector file", "legacy sidecar was ignored");

        File.WriteAllText(transcript, complete + Message("next active turn"));
        var scheduled = ChatIndex.PlanFile(transcript, null)!;
        File.AppendAllText(transcript, "\r\n" + Message("following active turn") + "\r\n");
        var bounded = ChatIndex.PrepareFile(scheduled, null, true);
        Check(
            bounded != null && bounded.Length == Encoding.UTF8.GetByteCount(complete) && bounded.Work.Size == scheduled.Size && bounded.Items.Single().Text == "résumé",
            "active growth does not extend or invalidate the scheduled snapshot"
        );
        Publish(first, bounded!);
        var following = Prepare(State());
        Check(following.Items.Select(item => item.Line).SequenceEqual([3L, 4L]), "next run resumes below active snapshot and includes both newly complete lines");

        Check(SearchDatabase.ChatSettings(db) == (true, TranscriptSources.Codex), "saved chat settings identify the sources");
        Db.Exec(db, "UPDATE settings SET value = 'yes' WHERE key = 'include_agents'");
        Check(SearchDatabase.ChatSettings(db) is null, "an invalid agent flag cannot stand for false");
        SearchDatabase.SetChatSettings(db, false, TranscriptSources.All);
        Check(SearchDatabase.ChatSettings(db) == (false, TranscriptSources.All), "all selected sources round trip");
        foreach (var invalid in new[] { "0", "5", "codex", "-1", "9999999999999" })
        {
            Db.Exec(db, "UPDATE settings SET value = $value WHERE key = 'sources'", ("$value", invalid));
            Check(SearchDatabase.ChatSettings(db) is null, $"invalid source mask {invalid} cannot be reused");
        }

        Db.Exec(db, "UPDATE settings SET value = 'broken' WHERE key = 'chat_vec_version'");
        Check(SearchDatabase.ChatStamp(db) is null, "an invalid stamp disables the resident matrix");
        SearchDatabase.BumpChatStamp(db);
        Check(SearchDatabase.ChatStamp(db) is not null, "the next chat write restores the stamp");

        Db.Exec(db, "DELETE FROM settings WHERE key = 'sources'");
        Check(ChatIndex.Stats(store, first) == (1L, first.Dim, 0L, "", false), "missing chat settings retain item and vector counts");

        ChatIndex.PreparedChatFile Prepare(ChatFileState? previous) => ChatIndex.PrepareFile(ChatIndex.PlanFile(transcript, previous)!, null, true)!;

        ChatFileState State() => ChatIndex.LoadFiles(db).Values.Single();

        int Text(string word) => ChatTextIndex.Search(store, word, 10).Count;

        void Publish(ModelSpec spec, ChatIndex.PreparedChatFile file) =>
            ChatIndex.Publish(db, spec, true, TranscriptSources.Codex, false, [], [file], Vectors(spec, file.Items.Count));
    }

    private static float[] Vectors(ModelSpec spec, int count)
    {
        var vectors = new float[count * spec.Dim];
        for (var i = 0; i < count; i++)
        {
            vectors[i * spec.Dim] = 1;
        }

        return vectors;
    }

    private static string? Stored(SqliteConnection db, ModelSpec spec, long line) =>
        Db.Scalar(
            db,
            """
            SELECT r.preview FROM chats r
            JOIN chat_files f ON f.id = r.file_id
            WHERE r.line = $line
            """,
            ("$line", line)
        ) as string;

    /// <summary>Whether chat_prefix holds the leading bytes of every chats vector and nothing else.</summary>
    private static bool Paired(SqliteConnection db) =>
        Db.Scalar(
            db,
            """
            SELECT (SELECT count(*) FROM chats) = (SELECT count(*) FROM chat_prefix)
               AND NOT EXISTS (SELECT 1 FROM chats r LEFT JOIN chat_prefix p ON p.id = r.id
                               WHERE p.vec IS NOT substr(r.vec, 1, $bytes))
            """,
            ("$bytes", SearchDatabase.ChatPrefix)
        )
            is 1L;

    private static string Message(string text) =>
        $$$"""{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"{{{text}}}"}]}}""";

    private static void Check(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
