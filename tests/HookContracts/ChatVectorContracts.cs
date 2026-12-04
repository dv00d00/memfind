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
        var second = ModelSpec.Gemma2;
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
        Publish(second, initial);
        var before = State(first);
        Check(before.FileSize > before.Length && before.ItemsCount == 1, "incomplete tail stays uncommitted");
        Check(ChatIndex.PlanFile(transcript, before) is null, "unchanged incomplete file is skipped");
        Check(ChatIndex.Stats(store, first) == (1L, first.Dim * sizeof(float)), "ready model reports vector bytes");

        File.AppendAllText(transcript, "\n");
        var appended = Prepare(before);
        Check(
            appended.Work.From == before.Length && appended.Items.Single().Line == 3,
            "append resumes at the last complete UTF-8 boundary"
        );
        Publish(first, appended);
        var after = State(first);
        Check(after.Id == before.Id && after.Length == after.FileSize && after.ItemsCount == 2, "append updates one checkpoint");
        Check(Stored(db, first, 2) == "résumé" && Stored(db, first, 3) == "unfinished", "append preserves both anchors");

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
            Check(State(first).Length == after.Length && Stored(db, first, 3) == "unfinished", "failed publication rolls back");
        }

        Publish(first, rewritten);
        Check(State(first).ItemsCount == 1 && Stored(db, first, 3) == null, "replacement drops old anchors");
        Check(Stored(db, second, 2) == "résumé", "replacement is model-scoped");

        var rebuilt = Prepare(null);
        ChatIndex.Publish(db, first, false, TranscriptSources.Codex, true, [], [rebuilt], Vectors(first, 1));
        Check(!ChatIndex.LoadState(store, first).IncludeAgents, "rebuild commits config with replacement");
        Check(ChatIndex.LoadState(store, second).IncludeAgents, "rebuild leaves the other model config intact");
        File.Delete(transcript);
        ChatIndex.Publish(db, first, false, TranscriptSources.Codex, false, [State(first).Id], [], []);
        Check(!ChatIndex.Ready(db, first) && ChatIndex.Ready(db, second), "deletion is model-scoped");
        Check(File.ReadAllText(legacy) == "broken old vector file", "legacy sidecar was ignored");

        File.WriteAllText(transcript, complete + Message("next active turn"));
        var scheduled = ChatIndex.PlanFile(transcript, null)!;
        File.AppendAllText(transcript, "\r\n" + Message("following active turn") + "\r\n");
        var bounded = ChatIndex.PrepareFile(scheduled, null, true);
        Check(
            bounded != null && bounded.Length == Encoding.UTF8.GetByteCount(complete)
                            && bounded.Work.Size == scheduled.Size && bounded.Items.Single().Text == "résumé",
            "active growth does not extend or invalidate the scheduled snapshot"
        );
        Publish(first, bounded!);
        var following = Prepare(State(first));
        Check(
            following.Items.Select(item => item.Line).SequenceEqual([3L, 4L]),
            "next run resumes below active snapshot and includes both newly complete lines"
        );

        ChatIndex.PreparedChatFile Prepare(ChatFileState? previous)
            => ChatIndex.PrepareFile(ChatIndex.PlanFile(transcript, previous)!, null, true)!;

        ChatFileState State(ModelSpec spec) => ChatIndex.LoadState(store, spec).Files.Single();

        void Publish(ModelSpec spec, ChatIndex.PreparedChatFile file)
            => ChatIndex.Publish(db, spec, true, TranscriptSources.Codex, false, [], [file], Vectors(spec, file.Items.Count));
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

    private static string? Stored(SqliteConnection db, ModelSpec spec, long line)
        => Db.Scalar(db, """
                         SELECT r.preview FROM chat_vectors r
                         JOIN chat_vector_files f ON f.id = r.file_id
                         WHERE f.model = $model AND r.line = $line
                         """, ("$model", spec.Name), ("$line", line)) as string;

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