using System.Buffers;
using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HookContracts;
using MemFind;
using MemFind.Chats;
using MemFind.Documents;
using MemFind.Memories;
using MemFind.PromptHook;
using MemFind.Search;
using MemFind.Usage;
using Microsoft.Data.Sqlite;
using CodexUsageHistory = MemFind.Usage.CodexUsageHistory;
using ContextHook = MemFind.PromptHook.ContextHook;
using Docs = MemFind.Documents.Docs;
using HistoryInput = MemFind.Usage.HistoryInput;
using Index = MemFind.Memories.Index;

if (args is ["--cli", var executable])
{
    CliContracts.Run(executable);
    return;
}

if (args is ["--bench-transcripts", var corpus])
{
    TranscriptBenchmark.Run(corpus);
    return;
}

if (args.Length == 2 && args[0] == "--input")
{
    using var stdout = Console.OpenStandardOutput();
    Environment.ExitCode = ContextHook.Run(Path.GetTempPath(), [ModelSpec.Gemma], new RecencyOptions(), 3, int.Parse(args[1]), stdout);
    return;
}

if (args.Length == 2 && args[0] == "--lock")
{
    try
    {
        using var held = IndexLock.TryAcquire(args[1]);
        Console.WriteLine(held is null ? "busy" : "acquired");
    }
    catch (IOException e)
    {
        Console.Error.WriteLine($"Lock I/O error: 0x{e.HResult:X}");
        throw;
    }

    return;
}

var root = Path.Combine(Path.GetTempPath(), "memfind-hook-contracts-" + Guid.NewGuid());
Directory.CreateDirectory(root);
try
{
    ModelSpec[] gemma = [ModelSpec.Gemma];
    // ContextHook gates each leg by its own model's floor; a second spec with gemma2's floor exercises that.
    ModelSpec[] both = [ModelSpec.Gemma, ModelSpec.Gemma with { Key = "gemma2", Floor = .74 }];
    var off = new RecencyOptions { Boost = 0 };
    var decay = new RecencyOptions();
    var current = Path.Combine(root, "current.jsonl");
    var evt = Element(new { session_id = "current", transcript_path = current });
    var rows = new[]
    {
        Chat("a", "below", .379f),
        Chat("b", "boundary", .381f),
        Chat("c", "highest", .9f),
        Chat("d", "current session", .99f, "current"),
        Chat(current, "current transcript", .99f),
        Chat("e", " HIGHEST  ", .8f),
    };
    var context = Build(chats: rows)!;
    var lines = context.Split('\n');
    Check(lines[0] == ContextHook.Header && ContextHook.Header.StartsWith("memfind: memories, past chats"), "header line");
    Check(lines.Skip(1).All(line => line.StartsWith("  ")), "one hit per indented line");
    Check(!context.Contains("below") && context.Contains("boundary"), "Gemma score floor");
    Check(context.IndexOf("highest", StringComparison.Ordinal) < context.IndexOf("boundary", StringComparison.Ordinal), "score order");
    Check(!context.Contains("current session") && !context.Contains("current transcript"), "exclude current source");
    Check(!context.Contains("HIGHEST"), "deduplication");
    Check(lines[1] == "  0.90  codex   c:17  2026-10-22 user [/project] - highest", "chat line format");
    Check(Build(chats: [Chat("a", "low", .1f)]) is null, "no irrelevant context");
    var spaced = Build(chats: [Chat("a", "line one\n\n  line\ttwo " + new string('x', 300), .9f)])!.Split('\n')[1];
    Check(spaced.EndsWith(" - line one line two " + new string('x', 160 - 18) + "..."), "chat text collapsed and cut at 160");
    var emoji = Build(chats: [Chat("a", new string('a', 159) + "\U0001F600 tail", .9f)])!.Split('\n')[1];
    Check(emoji.EndsWith(" - " + new string('a', 159) + "..."), "cut never splits a surrogate pair");

    context = Build(memories: [Memory("fact.md", "A fact — from the store.", .9f), Memory("fact2.md", "", .8f)])!;
    lines = context.Split('\n');
    Check(lines[1] == "  0.90  memory  fact.md  Title fact.md - A fact — from the store.", "memory line format");
    Check(lines[2] == "  0.80  memory  fact2.md  Title fact2.md - ", "memory without description is kept");
    var passage = Path.Combine(root, "codex", "MEMORY.md");
    context = Build(memories: [Memory(passage, "# Heading\n" + new string('y', 400), .9f, 12)])!;
    Check(context.Split('\n')[1] == $"  0.90  memory  {passage}:12  Title {passage} - # Heading {new string('y', 150)}...", "Codex memory passage line");

    var many = Enumerable.Range(0, 6).Select(i => Memory($"m{i}.md", "memory " + i, .9f - i / 100f)).ToArray();
    var chatsMany = Enumerable.Range(0, 6).Select(i => Chat($"c{i}", "chat " + i, .9f - i / 100f)).ToArray();
    lines = Build(memories: many, chats: chatsMany)!.Split('\n');
    Check(
        lines.Length == 7 && lines.Skip(1).Take(3).All(line => line.Contains("  memory  ")) && lines.Skip(4).All(line => line.Contains("  codex   ")),
        "k hits per source, memories first"
    );
    Check(lines[1].Contains("m0.md") && lines[3].Contains("m2.md") && lines[4].Contains("c0:"), "per-source rank order");
    Check(Build(memories: many, k: 1)!.Split('\n').Length == 2, "k is a parameter");
    Check(Build(memories: [Memory("a.md", "same body", .9f)], chats: [Chat("a", "Same  body", .9f)])!.Split('\n').Length == 2, "dedup spans sources");

    var now = DateTimeOffset.Parse("2026-10-22T12:00:00Z");
    var fresh = now.ToString("O");
    var old = now.AddDays(-365).ToString("O");
    context = Build(
        chats:
        [
            Chat("old", "older near match", .0300f, ts: old, legs: Legs(("gemma", .65f, 2))),
            Chat("fresh", "fresh near match", .0296f, ts: fresh, legs: Legs(("gemma", .63f, 3))),
            Chat("strong", "strong older match", .0320f, ts: old, legs: Legs(("gemma", .8f, 1))),
            Chat("irrelevant", "fresh irrelevant", .05f, ts: fresh, legs: Legs(("gemma", .379f, 1))),
        ],
        recency: decay,
        now: now
    )!;
    Check(
        context.IndexOf("strong older match", StringComparison.Ordinal) < context.IndexOf("fresh near match", StringComparison.Ordinal)
            && context.IndexOf("fresh near match", StringComparison.Ordinal) < context.IndexOf("older near match", StringComparison.Ordinal),
        "bounded freshness reranking"
    );
    Check(!context.Contains("fresh irrelevant"), "freshness never bypasses similarity floor");
    Check(Build(chats: [Chat("a", "raw", .6f, ts: fresh)], recency: decay, now: now)!.Contains("  0.60  "), "printed similarity is the raw cosine");
    Check(decay.Boost == .001 && decay.HalfLifeDays == 21, "default chat decay settings");
    Check(Close(ContextHook.Rank(.03, now, decay, now), .031), "fresh additive RRF bonus");
    Check(ContextHook.Rank(.03, null, decay, now) == .03, "missing date has no bonus");
    Check(Close(ContextHook.Rank(.03, now.AddDays(3), decay, now), .031), "future date bonus is clamped");
    Check(Close(ContextHook.Rank(.03, now.AddDays(-7), decay, now), .03 + .001 / Math.Sqrt(2)), "seven day power law");
    Check(Close(ContextHook.Rank(.03, now.AddDays(-21), decay, now), .0305), "twenty-one day half bonus");
    foreach (var age in new[] { 90, 365 })
    {
        Check(Close(ContextHook.Rank(.03, now.AddDays(-age), decay, now), .03 + .001 / Math.Sqrt(1 + age / 7d)), "power-law tail at " + age);
    }

    Check(ContextHook.Rank(.03, now, off, now) == .03, "zero boost disables recency");
    Check(Close(ContextHook.Rank(.03, now, new RecencyOptions { Boost = .002 }, now), .032), "boost is a parameter");
    Check(Close(ContextHook.Rank(.03, now.AddDays(-1), new RecencyOptions { Boost = .002, HalfLifeDays = 1 }, now), .031), "half life is a parameter");
    foreach (var date in new[] { "invalid", "" })
    {
        context = Build(
            chats:
            [
                Chat("bad", "undated lower match", .0300f, ts: date, legs: Legs(("gemma", .6f, 2))),
                Chat("valid", "dated higher match", .0301f, ts: old, legs: Legs(("gemma", .65f, 1))),
            ],
            recency: decay,
            now: now
        )!;
        Check(
            context.IndexOf("dated higher match", StringComparison.Ordinal) < context.IndexOf("undated lower match", StringComparison.Ordinal),
            "invalid or empty date cannot add a bonus"
        );
    }

    Check(Build(chats: [Chat("a", "bad date", .6f, ts: "invalid")], recency: decay, now: now)!.Contains(" invalid user "), "invalid date prints raw");

    foreach (var source in new[] { "chat", "agent", "codex", "codex-agent" })
    {
        var older = Chat("old", "older chat", .65f, ts: old, source: source);
        var newer = Chat("fresh", "newer chat", .63f, ts: fresh, source: source);
        context = Build(chats: [newer, older], recency: decay, now: now)!;
        Check(context.IndexOf("newer chat", StringComparison.Ordinal) < context.IndexOf("older chat", StringComparison.Ordinal), source + " uses one-leg RRF units");
        context = Build(chats: [newer, older], recency: off, now: now)!;
        Check(
            context.IndexOf("older chat", StringComparison.Ordinal) < context.IndexOf("newer chat", StringComparison.Ordinal),
            source + " with boost zero preserves cosine order"
        );
    }

    var aging = Chat("aging", "aging chat", .03f, ts: old, legs: Legs(("gemma", .6f, 2)));
    aging.Row = aging.Row with { Time = fresh };
    var competitor = Chat("competitor", "stronger chat", .0305f, ts: old, legs: Legs(("gemma", .65f, 1)));
    context = Build(chats: [aging, competitor], recency: decay, now: now)!;
    Check(
        context.IndexOf("stronger chat", StringComparison.Ordinal) < context.IndexOf("aging chat", StringComparison.Ordinal),
        "original message age overrides other row dates"
    );
    aging.Row = aging.Row with { Ts = fresh };
    context = Build(chats: [aging, competitor], recency: decay, now: now)!;
    Check(
        context.IndexOf("aging chat", StringComparison.Ordinal) < context.IndexOf("stronger chat", StringComparison.Ordinal),
        "same text with a recent message date earns freshness"
    );
    context = Build(chats: [aging, competitor], recency: decay, now: now.AddDays(365))!;
    Check(
        context.IndexOf("stronger chat", StringComparison.Ordinal) < context.IndexOf("aging chat", StringComparison.Ordinal),
        "same message loses its near-tie advantage as the clock advances"
    );

    // Excluded sources retain their retrieval ranks; a gate must not compress evidence.
    var excluded = Enumerable.Range(0, 30).Select(i => Chat("skip" + i, "skip " + i, .9f - i / 100f, "current")).ToList();
    excluded.Add(Chat("old", "old ranked match", .55f, ts: old));
    excluded.Add(Chat("fresh", "fresh ranked match", .53f, ts: fresh));
    context = Build(chats: excluded.ToArray(), recency: decay with { Boost = .0002 }, now: now)!;
    Check(
        context.IndexOf("fresh ranked match", StringComparison.Ordinal) < context.IndexOf("old ranked match", StringComparison.Ordinal),
        "single-model ranks precede exclusions"
    );

    var memoryOld = Memory("old.md", "older memory", .65f, timestamp: now.AddYears(-20));
    var memoryFresh = Memory(passage, "fresh memory passage", .63f, 12, now.AddDays(1));
    foreach (var settings in new[] { decay, decay with { Boost = 10 }, off })
    {
        context = Build(memories: [memoryFresh, memoryOld], recency: settings, now: now)!;
        Check(
            context.IndexOf("older memory", StringComparison.Ordinal) < context.IndexOf("fresh memory passage", StringComparison.Ordinal),
            "memory order ignores all modification dates and recency settings"
        );
    }

    context = Build(memories: [memoryFresh, memoryOld], recency: decay, now: now)!;
    memoryOld.Item.Timestamp = now.AddDays(5);
    memoryFresh.Item.Timestamp = now.AddYears(-30);
    Check(Build(memories: [memoryFresh, memoryOld], recency: decay, now: now) == context, "memory modification times cannot alter context");

    var fusedOldMemory = Memory("fused-old.md", "older fused memory", .032f, timestamp: now.AddYears(-20));
    var fusedFreshMemory = Memory("fused-fresh.md", "fresh fused memory", .0318f, timestamp: now);
    fusedOldMemory.Legs = Legs(("gemma", .65f, 1), ("gemma2", .76f, 1));
    fusedFreshMemory.Legs = Legs(("gemma", .63f, 2), ("gemma2", .75f, 2));
    context = Build(both, [fusedFreshMemory, fusedOldMemory], recency: decay, now: now)!;
    Check(
        context.IndexOf("older fused memory", StringComparison.Ordinal) < context.IndexOf("fresh fused memory", StringComparison.Ordinal),
        "fused memories never get freshness"
    );

    // Fused hits: score is RRF, each leg carries its own model's cosine.
    context = Build(
        both,
        chats: [Chat("g", "gemma leg only", .0164f, legs: Legs(("gemma", .40f, 1))), Chat("b", "gemma2 leg only", .0164f, legs: Legs(("gemma2", .65f, 1)))]
    )!;
    Check(context.Contains("gemma leg only") && !context.Contains("gemma2 leg only"), "each leg is gated by its own floor");
    Check(ContextHook.Similarity(.0325f, Legs(("gemma2", .76f, 1), ("gemma", .30f, 2)), both) == .76f, "similarity is the best passing cosine");
    Check(ContextHook.Similarity(.0325f, Legs(("gemma2", .65f, 1), ("gemma", .40f, 2)), both) == .40f, "a leg under its own floor never supplies the similarity");
    context = Build(
        both,
        chats:
        [
            Chat("low", "lower rrf higher cosine", .0164f, legs: Legs(("gemma2", .95f, 1))),
            Chat("high", "higher rrf", .0325f, legs: Legs(("gemma2", .75f, 1), ("gemma", .39f, 1))),
        ]
    )!;
    Check(context.IndexOf("higher rrf", StringComparison.Ordinal) < context.IndexOf("lower rrf higher cosine", StringComparison.Ordinal), "fused order follows RRF score");
    Check(context.Contains("  0.75  codex   high:17"), "fused line prints the gate cosine, not RRF");
    Check(Build(both, chats: [Chat("a", "unfused", .9f)]) is null, "fused selection needs legs");

    string? Build(
        ModelSpec[]? specs = null,
        (IndexItem Item, float Score, List<RankFusion.Leg>? Legs)[]? memories = null,
        (ChatIndex.Row Row, float Score, List<RankFusion.Leg>? Legs)[]? chats = null,
        RecencyOptions? recency = null,
        int k = 3,
        DateTimeOffset? now = null
    )
    {
        return ContextHook.BuildContext(evt, (memories ?? []).ToList(), (chats ?? []).ToList(), specs ?? gemma, recency ?? off, k, now);
    }

    static bool Close(double a, double b)
    {
        return Math.Abs(a - b) < 1e-9;
    }

    using (var held = IndexLock.TryAcquire(root))
    {
        Check(held is not null, "initial store lock");
        Check(LockProbe(Path.Combine(root, ".") + Path.DirectorySeparatorChar) == "busy", "aliases cannot bypass writer lock");
        Check(LockProbe(Path.Combine(root, "other")) == "acquired", "independent stores can index concurrently");
        var alias = root + "-alias";
        if (!OperatingSystem.IsWindows())
        {
            Directory.CreateSymbolicLink(alias, root);
            try
            {
                Check(LockProbe(alias) == "busy", "symlink cannot bypass writer lock");
            }
            finally
            {
                Directory.Delete(alias);
            }
        }

        if (Directory.Exists(root.ToUpperInvariant()))
        {
            Check(LockProbe(root.ToUpperInvariant()) == "busy", "case aliases cannot bypass writer lock");
        }
    }

    Check(LockProbe(root) == "acquired", "disposing releases writer lock");
    MetadataContracts(root);
    TranscriptContracts();
    TranscriptStreamContracts.Run(root);
    ChatVectorContracts.Run(root);
    SearchPipeContracts(root).GetAwaiter().GetResult();
    HitStorageContracts(root);
    SchemaContracts.Run(root);
    HistoryContracts(root);
    HistoryResumeContracts(root);

    // Store descriptions print whole, so long ones are what the character budget has to drop.
    var wide = Enumerable.Range(0, 3).Select(i => Memory($"w{i}.md", i + new string('x', 1400), .9f)).ToArray();
    context = Build(memories: wide, chats: [Chat("short", "short chat", .9f)])!;
    Check(context.Length <= ContextHook.MaxContext, "total context budget");
    lines = context.Split('\n');
    Check(lines.Length == 3 && lines[1].Contains("w0.md") && lines[2].Contains("short chat"), "lines over budget are dropped whole");

    var cache = Path.Combine(root, "cache");
    var gemmaCache = Path.Combine(cache, ModelSpec.Gemma.Name);
    Directory.CreateDirectory(gemmaCache);
    foreach (var file in ModelSpec.Gemma.Files)
    {
        File.WriteAllText(Path.Combine(gemmaCache, file.File), "fixture");
    }

    Check(!ContextHook.Prepared(cache, root, gemma), "missing indexes skip search");
    using (var db = SearchDatabase.Open(root, true))
    {
        SearchDatabase.UseModel(db, ModelSpec.Gemma);
        Db.Exec(
            db,
            """
            INSERT INTO memories(file,line,theme,title,description,text_hash,vec)
            VALUES('fixture',1,'','','','',zeroblob($bytes))
            """,
            ("$bytes", ModelSpec.Gemma.Dim)
        );
        Check(ContextHook.Prepared(cache, root, gemma), "prepared memory index");
        Db.Exec(db, "DELETE FROM memories; DELETE FROM settings;");
    }
    AddChatFixture(ModelSpec.Gemma);
    Check(ContextHook.Prepared(cache, root, gemma), "prepared chat index alone");

    void AddChatFixture(ModelSpec spec)
    {
        using var db = SearchDatabase.Open(root, true);
        SearchDatabase.UseModel(db, spec);
        Db.Exec(
            db,
            """
            INSERT INTO chat_files(path,file_size,length,lines,last_write,prefix_hash,items_count)
            VALUES('fixture.jsonl',0,0,0,'',X'',1);
            INSERT INTO chats(file_id,line,chunk,source,session,cwd,role,ts,uuid,preview,vec)
            VALUES(last_insert_rowid(),1,0,'','','','','','','',zeroblob($bytes));
            """,
            ("$bytes", spec.Dim)
        );
    }

    foreach (var file in ModelSpec.Gemma.Files)
    {
        var path = Path.Combine(gemmaCache, file.File);
        File.WriteAllText(path, "");
        Check(!ContextHook.Prepared(cache, root, gemma), "empty model file cannot download");
        File.Delete(path);
        Check(!ContextHook.Prepared(cache, root, gemma), "missing model file cannot download");
        File.WriteAllText(path, "fixture");
    }

    // Deadline: stdin held open blocks the work, so only the budget can end the process.
    var inputStart = Worker("--input", "1500");
    inputStart.RedirectStandardInput = true;
    using (var inputWorker = Process.Start(inputStart)!)
    {
        var inputElapsed = Stopwatch.StartNew();
        using var hostDeadline = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        try
        {
            await inputWorker.WaitForExitAsync(hostDeadline.Token);
        }
        finally
        {
            if (!inputWorker.HasExited)
            {
                inputWorker.Kill(true);
            }
        }

        Check(inputWorker.ExitCode == 0 && inputElapsed.Elapsed < TimeSpan.FromSeconds(6), "open stdin obeys hook budget");
        Check(inputElapsed.Elapsed > TimeSpan.FromSeconds(.5), "budget is waited out, not skipped");
        Check(await inputWorker.StandardOutput.ReadToEndAsync() == "", "deadline emits no context");
    }

    using (var skipWorker = Process.Start(inputStart)!)
    {
        await skipWorker.StandardInput.WriteAsync("""{"hook_event_name":"UserPromptSubmit","prompt":"too short"}""");
        skipWorker.StandardInput.Close();
        using var hostDeadline = new CancellationTokenSource(TimeSpan.FromSeconds(10));
        try
        {
            await skipWorker.WaitForExitAsync(hostDeadline.Token);
        }
        finally
        {
            if (!skipWorker.HasExited)
            {
                skipWorker.Kill(true);
            }
        }

        Check(skipWorker.ExitCode == 0 && await skipWorker.StandardOutput.ReadToEndAsync() == "", "short prompt is skipped");
    }

    Check(ContextHook.HarnessMade("<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>"), "task notification is not a prompt");
    Check(ContextHook.HarnessMade("[SYSTEM NOTIFICATION - NOT USER INPUT]\nThis is an automated background-task event"), "system notification is not a prompt");
    Check(ContextHook.HarnessMade("Another Claude session sent a message:\n<agent-message from=\"a1\">\nreport"), "subagent report is not a prompt");
    Check(!ContextHook.HarnessMade("why did the task notification hook fire on every background build"), "a typed prompt about notifications is a prompt");
    Check(!ContextHook.HarnessMade("<pasted_content id=\"1\">\nthe index is rebuilt\n</pasted_content>"), "pasted text is a prompt");
    // Documents: splitting, front matter, FTS query building, and an incremental full-text round trip.
    {
        var rowsText = string.Join("\n", Enumerable.Range(1, 60).Select(i => $"|field{i}|{new string('x', 40)} value {i}|"));
        var doc = Docs.Parse(
            "---\ntitle: \"Spec \\\\ one\"\nsource_url: \"https://example.invalid/spec\"\ncaptured: 2026-10-01\n---\n"
                + "# Spec\n\nIntro paragraph long enough to stand alone. "
                + new string('i', 320)
                + "\n\n## 4.8 Rules\n\n"
                + "|Data Path|Description|\n|---|---|\n"
                + rowsText
                + "\n\n## Tiny\n\nshort\n\n## Next\n\nAfter the tiny one.\n"
        );
        Check(
            doc.Get("title") == "Spec \\ one" && doc.Get("source_url") == "https://example.invalid/spec" && doc.Get("captured") == "2026-10-01",
            "front matter is read and unquoted"
        );
        var pieces = doc.Passages.Where(p => p.Heading == "Spec > 4.8 Rules").ToList();
        Check(
            pieces.Count >= 2 && pieces.All(p => p.Text.Contains("Data Path") && p.Text.Length <= Docs.MaxChars + 200),
            "a long table is cut between rows and every piece repeats the header"
        );
        Check(
            pieces.Any(p => p.Text.Contains("|field60|")) && pieces.Zip(pieces.Skip(1)).All(x => x.First.LineTo < x.Second.LineFrom + 2),
            "table pieces keep their own line ranges"
        );
        Check(doc.Passages.Any(p => p.Text.Contains("short") && p.Text.Contains("After the tiny one.")), "a section under MinChars runs on into the next");
        Check(Docs.Clean("<td>75870</td><td><p>a &amp; b<br />c</p></td>") == "75870 | a & b\nc", "tags and entities are removed");

        Check(Docs.Clean("Must be set to**Y**(authorised); exceed**14**Services") == "Must be set to Y (authorised); exceed 14 Services", "bold marks leave a word boundary");
        Check(SearchDatabase.Match("submissionAuthorityInd") == "\"submissionauthorityind\"", "identifier is one quoted term");
        Check(
            SearchDatabase.Match("see MN.1.1 and \"x\" OR NEAR(") == "\"see\" OR \"mn 1 1\" OR \"x\" OR \"near\"",
            "inner punctuation makes a phrase, stopwords drop, FTS syntax is inert"
        );
        Check(SearchDatabase.Match("  foo.bar\u2003Foo.Bar\tABC   DEF", 2) == "\"foo bar\" OR \"abc\"", "Unicode whitespace, deduplication and term limit");
        Check(SearchDatabase.Match("the of and") is null, "only stopwords gives no full-text leg");

        var docsRoot = Path.Combine(root, "docs-store");
        var folder = Path.Combine(root, "docs-src");
        Directory.CreateDirectory(Path.Combine(folder, "sub"));
        Directory.CreateDirectory(Path.Combine(folder, ".hidden"));
        File.WriteAllText(
            Path.Combine(folder, "sub", "a.md"),
            "---\ntitle: A\nsource_url: https://example.invalid/a\ncaptured: 2026-11-01\n---\n# A\n\nThe field submissionAuthorityInd must be Y.\n"
        );
        File.WriteAllText(Path.Combine(folder, ".hidden", "skip.md"), "# Hidden\n\nsubmissionAuthorityInd hidden\n");
        Check(DocIndex.Add(docsRoot, "spec", folder) == 0 && DocIndex.Add(docsRoot, "bad name", folder) == 2, "collection names");
        Check(DocIndex.Build(docsRoot, null, ModelSpec.Gemma, false, false, false) == 0, "documents index without a model");
        var none = new Dictionary<ModelSpec, Task<Embedder>>();
        var hit = DocIndex.Hits(docsRoot, ModelSpec.Gemma, "submissionAuthorityInd", 5, "spec", true, none)!;
        var shown = DocIndex.Rows(docsRoot, hit);
        Check(
            shown.Count == 1
                && shown[0].Path == "sub/a.md"
                && shown[0].LineFrom == 6
                && shown[0].LineTo == 8
                && shown[0].SourceUrl == "https://example.invalid/a"
                && shown[0].Captured == "2026-11-01"
                && shown[0].Collection == "spec",
            "exact identifier hit with path, lines, source_url, captured; dot folders skipped"
        );
        File.WriteAllText(Path.Combine(folder, "sub", "a.md"), "---\ntitle: A\n---\n# A\n\nNow it says claimDate.\n");
        DocIndex.Build(docsRoot, "spec", ModelSpec.Gemma, false, false, false);
        Check(
            DocIndex.Hits(docsRoot, ModelSpec.Gemma, "submissionAuthorityInd", 5, null, true, none)!.Count == 0
                && DocIndex.Hits(docsRoot, ModelSpec.Gemma, "claimDate", 5, null, true, none)!.Count == 1,
            "a changed file replaces its passages and full text"
        );
        var file = Path.Combine(folder, "sub", "a.md");
        var spec = ModelSpec.Gemma;
        var vector = new float[spec.Dim];
        vector[0] = 1;
        var packed = SqliteVectors.Quantize(vector);
        using (var db = SearchDatabase.Open(docsRoot, true))
        {
            SearchDatabase.UseModel(db, spec);
            Db.Exec(db, "INSERT INTO doc_vec(passage_id, v) SELECT id, $v FROM doc_passages", ("$v", packed));
        }

        File.WriteAllText(file, "---\ntitle: A\npublisher: New\n---\n# A\n\nNow it says claimDate.\n");
        DocIndex.Build(docsRoot, "spec", spec, false, false, false);
        using (var db = SearchDatabase.Open(docsRoot, false))
        {
            Check(Db.Scalar(db, "SELECT v FROM doc_vec") is byte[] kept && kept.SequenceEqual(packed), "publisher-only edit keeps the vector");
        }

        File.WriteAllText(file, "---\ntitle: Revised\npublisher: New\n---\n# A\n\nNow it says claimDate.\n");
        DocIndex.Build(docsRoot, "spec", spec, false, false, false);
        using (var db = SearchDatabase.Open(docsRoot, false))
        {
            Check(Db.Scalar(db, "SELECT count(*) FROM doc_vec") is 0L, "title-only edit invalidates the vector");
        }
        Check(DocIndex.Hits(docsRoot, spec, "Revised", 5, "spec", true, none)!.Count == 1, "new title reaches full text");

        using (var db = SearchDatabase.Open(docsRoot, true))
        {
            Db.Exec(db, "INSERT INTO doc_vec(passage_id, v) SELECT id, $v FROM doc_passages", ("$v", packed));
        }
        DocIndex.Build(docsRoot, "spec", spec, false, true, false);
        using (var db = SearchDatabase.Open(docsRoot, false))
        {
            Check(Db.Scalar(db, "SELECT count(*) FROM doc_vec") is 1L, "a full-text-only rebuild preserves unchanged vectors");
        }

        File.Delete(file);
        DocIndex.Build(docsRoot, "spec", ModelSpec.Gemma, false, false, false);
        Check(DocIndex.Collections(docsRoot, "spec").Single().Passages == 0, "a deleted file leaves the index");
        Check(DocIndex.Remove(docsRoot, "spec") == 0 && DocIndex.Collections(docsRoot, null).Count == 0, "collection remove");
    }
    RetrievalContracts.Run(root);
    Console.WriteLine(
        "PASS: hook format, gates, recency, metadata-only migration, transcript filtering and streaming, store locks, context budgets, offline preflight and deadline exit, documents, full text and retrieval ranking"
    );
}
finally
{
    DeleteStore(root);
}

static JsonElement Element(object value)
{
    return JsonSerializer.SerializeToElement(value);
}

static (IndexItem Item, float Score, List<RankFusion.Leg>? Legs) Memory(string file, string description, float score, int line = 0, DateTimeOffset? timestamp = null)
{
    return (
        new IndexItem
        {
            File = file,
            Line = line,
            Title = "Title " + file,
            Description = description,
            Timestamp = timestamp,
        },
        score,
        null
    );
}

static (ChatIndex.Row Row, float Score, List<RankFusion.Leg>? Legs) Chat(
    string file,
    string text,
    float score,
    string session = "old",
    string ts = "2026-10-22T12:00:00Z",
    List<RankFusion.Leg>? legs = null,
    string source = "codex"
)
{
    return (new ChatIndex.Row(source, score, file, 17, "uuid", 0, session, "/project", "user", ts, "project", session, ts, text), score, legs);
}

static List<RankFusion.Leg> Legs(params (string Model, float Score, int Rank)[] legs)
{
    return legs.Select(leg => new RankFusion.Leg(leg.Model, leg.Score, leg.Rank)).ToList();
}

static void Check(bool condition, string reason)
{
    if (!condition)
    {
        throw new Exception(reason);
    }
}

static void DeleteStore(string path)
{
    // Pooled connections keep memfind.db open after Dispose.
    SqliteConnection.ClearAllPools();
    Directory.Delete(path, true);
}

static ProcessStartInfo Worker(params string[] args)
{
    var start = new ProcessStartInfo(Environment.ProcessPath!)
    {
        UseShellExecute = false,
        RedirectStandardOutput = true,
        RedirectStandardError = true,
    };
    if (Path.GetFileNameWithoutExtension(start.FileName) == "dotnet")
    {
        start.ArgumentList.Add(Assembly.GetExecutingAssembly().Location);
    }

    foreach (var arg in args)
    {
        start.ArgumentList.Add(arg);
    }

    return start;
}

static string LockProbe(string path)
{
    using var process = Process.Start(Worker("--lock", path))!;
    var output = process.StandardOutput.ReadToEnd();
    var error = process.StandardError.ReadToEnd();
    process.WaitForExit();
    Check(process.ExitCode == 0, "lock probe failed: " + error);
    return output.Trim();
}

static async Task SearchPipeContracts(string root)
{
    Check(
        SearchPipe.StoreKey(root) == SearchPipe.StoreKey(Path.Combine(root, ".")) && SearchPipe.StoreKey(root) != SearchPipe.StoreKey(Path.Combine(root, "other")),
        "search pipe per store"
    );
    static async Task<ChatRequest> Parse(string line)
    {
        using var input = new MemoryStream(Encoding.UTF8.GetBytes(line));
        return await SearchPipe.ReadRequest(input, new byte[128], CancellationToken.None);
    }
    var request = await Parse("{\"query\":\"поиск\\n🔍\"}\r\n");
    Check(request.Query == "поиск\n🔍" && request.K == 5, "UTF-8 JSONL query and default limit");
    foreach (
        var invalid in new[]
        {
            "{}\n",
            "not JSON\n",
            "{\"query\":\"x\"}",
            "{\"query\":\" \"}\n",
            "{\"query\":\"x\",\"k\":0}\n",
            "{\"query\":\"x\",\"k\":101}\n",
            new string(' ', 128) + "{\"query\":\"x\"}\n",
        }
    )
    {
        try
        {
            await Parse(invalid);
            Check(false, "invalid search request accepted");
        }
        catch (JsonException) { }
    }
}

static void MetadataContracts(string root)
{
    var store = Path.Combine(root, "metadata-store");
    var codex = Path.Combine(root, "metadata-codex");
    Directory.CreateDirectory(store);
    Directory.CreateDirectory(codex);
    var plain = Path.Combine(store, "fact.md");
    var chunked = Path.Combine(codex, "MEMORY.md");
    File.WriteAllText(plain, "---\nname: Example\ndescription: A fact from curated memory.\n---\n");
    File.WriteAllText(chunked, "# First\nA first fact.\n# Second\nA second fact.\n");
    var original = Paths.CodexMemories;
    var downloads = Embedder.AllowDownloads;
    try
    {
        Paths.CodexMemories = codex;
        Embedder.AllowDownloads = false;
        var docs = Store.Parse(store, TranscriptSources.All);
        Check(docs.Count == 3 && docs.All(doc => doc.Timestamp is not null), "all memory passages have source dates");
        Check(Store.Parse(store, TranscriptSources.Claude).Count == 1, "claude-only drops Codex memories");
        var date = new DateTimeOffset(File.GetLastWriteTimeUtc(chunked));
        Check(docs.Where(doc => doc.File == chunked).All(doc => doc.Timestamp == date), "all chunks share the file mtime");
        // A legacy index with valid vectors but no ts must migrate without loading a model.
        var spec = ModelSpec.Gemma;
        var legacyVector = Enumerable.Repeat(.125f, spec.Dim).ToArray();
        legacyVector[1] = -.25f;
        var legacy = new
        {
            model = spec.Name,
            dim = spec.Dim,
            items = docs.Select(doc => new
            {
                file = doc.File,
                line = doc.Line,
                theme = doc.Theme,
                title = doc.Title,
                description = doc.Description,
                textHash = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(doc.Text))),
                vec = legacyVector,
            }),
        };
        var path = Index.PathFor(store, spec);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, JsonSerializer.Serialize(legacy));
        Check(Index.Build(store, spec, false, TranscriptSources.All) == 0, "legacy metadata migration");
        using var db = SearchDatabase.Open(store, false);
        var vector = SqliteVectors.Quantize(legacyVector);
        Check(Db.Scalar(db, "SELECT count(*) FROM memories WHERE ts IS NOT NULL AND vec=$vec", ("$vec", vector)) is 3L, "migration updates dates and reuses vectors");
        var changed = date.AddDays(-14);
        File.SetLastWriteTimeUtc(chunked, changed.UtcDateTime);
        Check(Index.Build(store, spec, false, TranscriptSources.All) == 0, "mtime-only reindex");
        var updated = (string)Db.Scalar(db, "SELECT ts FROM memories WHERE file=$f", ("$f", chunked))!;
        Check(DateTimeOffset.Parse(updated) == changed, "mtime-only edit persisted");
        Check(Db.Scalar(db, "SELECT count(*) FROM memories WHERE vec=$vec", ("$vec", vector)) is 3L, "mtime never changes embeddings");
        var version = Db.Scalar(db, "PRAGMA data_version");
        var before = Db.Scalar(db, "SELECT value FROM settings WHERE key = 'built_at'");
        Check(
            Index.Build(store, spec, false, TranscriptSources.All) == 0 && Equals(before, Db.Scalar(db, "SELECT value FROM settings WHERE key = 'built_at'")),
            "unchanged index retains its build date"
        );
        Check(Equals(version, Db.Scalar(db, "PRAGMA data_version")), "unchanged memory index commits no writes");
        Db.Exec(db, "DELETE FROM settings WHERE key = 'memory_fts_hash'");
        Check(Index.Build(store, spec, false, TranscriptSources.All) == 0 && SearchDatabase.MemoryFtsHash(db) is not null, "existing indexes acquire an FTS hash");
        var written = File.GetLastWriteTimeUtc(plain);
        File.AppendAllText(plain, "Zebrafinch body text.\n");
        File.SetLastWriteTimeUtc(plain, written);
        Check(
            Index.Build(store, spec, false, TranscriptSources.All) == 0
                && Equals(before, Db.Scalar(db, "SELECT value FROM settings WHERE key = 'built_at'"))
                && MemoryTextIndex.Search(store, "zebrafinch", 5).Single().Item.File == "fact.md",
            "a body-only edit reaches the full text of an unchanged index"
        );
        Check(Index.Build(store, spec, false, TranscriptSources.Claude) == 0 && Db.Scalar(db, "SELECT count(*) FROM memories") is 1L, "claude-only removes Codex items");
        Check(Db.Scalar(db, "SELECT count(*) FROM memory_fts") is 1L, "removed memories leave the full-text index");
        Db.Exec(db, "INSERT INTO memory_fts(memory_fts) VALUES ('delete-all')");
        Check(
            Index.Build(store, spec, false, TranscriptSources.Claude) == 0 && MemoryTextIndex.Search(store, "zebrafinch", 5).Count == 1,
            "missing FTS rows are restored even with a matching hash"
        );
        SearchDatabase.UseModel(db, spec with { Name = "changed" });
        Check(SearchDatabase.MemoryFtsHash(db) is null, "changing the model discards the memory FTS hash");
    }
    finally
    {
        Paths.CodexMemories = original;
        Embedder.AllowDownloads = downloads;
    }
}

static void HitStorageContracts(string root)
{
    var store = Path.Combine(root, "hit-storage");
    var key = Guid.NewGuid();
    var at = DateTimeOffset.Parse("2026-12-04T11:43:21.1234567+01:00");
    var hits = new List<SearchHit> { new("memory", "note.md", 0, null, "project", 0.5123456789), new("codex", "turns.jsonl", 42, 3, null, 0.6) };
    using (var log = new HitLog(Path.Combine(store, ".memfind", "hits.db")))
    using (var transaction = log.BeginBatch())
    {
        log.Insert(key, at, "shown", "codex", "session", "turn", hits);
        log.Insert(key, at, "shown", "codex", "session", "turn", hits);
        log.Insert(Guid.NewGuid(), at, "shown", "codex", "session", "another turn", hits);
        transaction.Commit();
    }

    using var db = new SqliteConnection(
        new SqliteConnectionStringBuilder
        {
            DataSource = Path.Combine(store, ".memfind", "hits.db"),
            Mode = SqliteOpenMode.ReadOnly,
            Pooling = false,
        }.ToString()
    );
    db.Open();
    Check((long)Db.Scalar(db, "SELECT count(*) FROM events")! == 2, "replaying an event is idempotent");
    Check((long)Db.Scalar(db, "SELECT count(*) FROM sources")! == 2, "events share source paths");
    Check((long)Db.Scalar(db, "SELECT count(*) FROM hits")! == 4, "separate searches retain every hit");
    Check(
        (long)
            Db.Scalar(
                db,
                """
                SELECT count(*) FROM hits h JOIN events e ON e.id = h.event_id JOIN sources s ON s.id = h.source_id
                WHERE e.event_key = $key AND e.at_utc_ticks = $at AND e.session = 'session' AND e.action = 'shown' AND e.provider = 'codex' AND e.turn = 'turn'
                  AND ((h.position = 1 AND s.source = 'memory' AND s.file = 'note.md' AND h.line = 0
                        AND h.chunk IS NULL AND h.note_type = 'project' AND h.display_score = 0.5123456789)
                    OR (h.position = 2 AND s.source = 'codex' AND s.file = 'turns.jsonl' AND h.line = 42
                        AND h.chunk = 3 AND h.note_type IS NULL AND h.display_score = 0.6))
                """,
                ("$key", key.ToByteArray(true)),
                ("$at", at.UtcTicks)
            )! == 2,
        "both observations round-trip with original order, time, score and nullable fields"
    );
}

static void HistoryResumeContracts(string root)
{
    var store = Directory.CreateDirectory(Path.Combine(root, "resume-store")).FullName;
    var sessions = Directory.CreateDirectory(Path.Combine(root, "resume-sessions")).FullName;
    File.WriteAllText(Path.Combine(store, "note.md"), "fixture");
    var rollout = Path.Combine(sessions, "rollout.jsonl");
    var database = Path.Combine(store, "hits.db");
    var block = ContextHook.Header + "\n  0.62  memory  note.md  Note - A fixture";
    var at = "2026-12-01T00:00:00Z";
    var oldSessions = Paths.CodexSessions;
    try
    {
        Paths.CodexSessions = sessions;
        File.WriteAllText(rollout, Meta("codex-r1") + Turn("t1"));
        Check(Backfill().Contains("1 new events, 1 new hits, 0 already seen"), "first read records the turn");
        Check(Backfill().Contains("0 new events, 0 new hits, 0 already seen"), "an unchanged transcript is skipped");
        File.AppendAllText(rollout, Turn("t2"));
        Check(Backfill().Contains("1 new events, 1 new hits, 1 already seen"), "an append resumes at the last turn");
        Check(Turns() == "t1,t2", "resumed reads keep Codex line keys and record each turn once");
        Check(Backfill(true).Contains("0 new events, 0 new hits, 2 already seen"), "a full read finds resumed events");
        File.WriteAllText(rollout, Meta("codex-r2") + Turn("t3") + Turn("t4"));
        Check(Backfill().Contains("2 new events, 2 new hits, 0 already seen"), "a rewritten transcript is read from the start");
        Check(Turns() == "t1,t2,t3,t4", "rewritten transcript events");

        // backfill-hits --transcript: one transcript, capped by a clock.
        File.AppendAllText(rollout, Turn("t5"));
        HistoryBackfill.Resume(store, database, rollout, 0);
        Check(Turns() == "t1,t2,t3,t4", "an expired clock reads nothing");
        HistoryBackfill.Resume(store, database, rollout, long.MaxValue);
        Check(Turns() == "t1,t2,t3,t4,t5", "a stopped read resumes");
        Check(Backfill().Contains("0 new events, 0 new hits, 0 already seen"), "backfill skips what a single-transcript read recorded");
        HistoryBackfill.Resume(store, database, Path.Combine(root, "elsewhere", "rollout.jsonl"), long.MaxValue);
        Check(Turns() == "t1,t2,t3,t4,t5", "a path outside the transcript roots is ignored");
    }
    finally
    {
        Paths.CodexSessions = oldSessions;
    }

    string Backfill(bool full = false)
    {
        using var output = new StringWriter();
        Check(HistoryBackfill.Run(store, database, TranscriptSources.Codex, true, full, output) == 0, "resumed backfill completes");
        return output.ToString();
    }

    string Meta(string id) =>
        JsonSerializer.Serialize(
            new
            {
                type = "session_meta",
                timestamp = at,
                payload = new { id, cwd = store },
            }
        ) + "\n";

    string Turn(string id) =>
        JsonSerializer.Serialize(
            new
            {
                type = "event_msg",
                timestamp = at,
                payload = new { type = "task_started", turn_id = id },
            }
        )
        + "\n"
        + JsonSerializer.Serialize(
            new
            {
                type = "response_item",
                timestamp = at,
                payload = new
                {
                    type = "message",
                    role = "developer",
                    internal_chat_message_metadata_passthrough = new { content_item_kinds = new[] { "hooks.additional_context" }, turn_id = id },
                    content = new[] { new { type = "input_text", text = block } },
                },
            }
        )
        + "\n";

    string Turns()
    {
        using var db = new SqliteConnection($"Data Source={database};Pooling=False");
        db.Open();
        return (string?)Db.Scalar(db, "SELECT group_concat(turn, ',') FROM (SELECT turn FROM events ORDER BY turn)") ?? "";
    }
}

static void HistoryContracts(string root)
{
    string store = Path.Combine(root, "synthetic-notes"),
        file = Path.Combine(store, "test note.md");
    var seen = new List<(string Session, string? Turn, string Action, SearchHit Hit)>();
    var input = new HistoryInput(store, (s, t, _, _, action, hits) => seen.AddRange(hits.Select(h => (s, t, action, h))));
    var block = ContextHook.Header + "\n  0.62  memory  test note.md  Test - A fixture";
    var at = "2026-12-01T00:00:00Z";
    var c = new ClaudeUsageHistory("session.jsonl", input);
    c.Read(
        Element(
            new
            {
                type = "user",
                sessionId = "claude-s",
                uuid = "user",
                promptId = "turn-c",
                timestamp = at,
                message = new { content = "find a note" },
            }
        ),
        1
    );
    c.Read(
        Element(
            new
            {
                type = "attachment",
                sessionId = "claude-s",
                uuid = "hook",
                parentUuid = "user",
                timestamp = at,
                attachment = new
                {
                    type = "hook_additional_context",
                    hookEvent = "UserPromptSubmit",
                    content = new[] { block },
                },
            }
        ),
        2
    );
    foreach (var error in new[] { true, false })
    {
        var id = "tool-" + error;
        c.Read(
            Element(
                new
                {
                    type = "assistant",
                    sessionId = "claude-s",
                    uuid = "call-" + id,
                    parentUuid = "hook",
                    timestamp = at,
                    message = new
                    {
                        content = new[]
                        {
                            new
                            {
                                type = "tool_use",
                                id,
                                name = "Read",
                                input = new { file_path = file },
                            },
                        },
                    },
                }
            ),
            3
        );
        c.Read(
            Element(
                new
                {
                    type = "user",
                    sessionId = "claude-s",
                    parentUuid = "call-" + id,
                    timestamp = at,
                    message = new
                    {
                        content = new[]
                        {
                            new
                            {
                                type = "tool_result",
                                tool_use_id = id,
                                is_error = error,
                                content = "fixture",
                            },
                        },
                    },
                }
            ),
            4
        );
    }

    var x = new CodexUsageHistory("rollout.jsonl", input);
    x.Read(
        Element(
            new
            {
                type = "session_meta",
                timestamp = at,
                payload = new { id = "codex-s", cwd = store },
            }
        ),
        1
    );
    x.Read(
        Element(
            new
            {
                type = "turn_context",
                timestamp = at,
                payload = new { turn_id = "turn-x", cwd = store },
            }
        ),
        2
    );
    x.Read(
        Element(
            new
            {
                type = "response_item",
                timestamp = at,
                payload = new
                {
                    type = "message",
                    role = "developer",
                    internal_chat_message_metadata_passthrough = new { content_item_kinds = new[] { "hooks.additional_context" }, turn_id = "turn-x" },
                    content = new[] { new { type = "input_text", text = block } },
                },
            }
        ),
        3
    );
    foreach (var exit in new[] { 0, 1 })
    {
        x.Read(
            Element(
                new
                {
                    type = "event_msg",
                    timestamp = at,
                    payload = new
                    {
                        type = "item_completed",
                        thread_id = "codex-s",
                        turn_id = "turn-x",
                        item = new
                        {
                            type = "CommandExecution",
                            id = "read-" + exit,
                            status = "completed",
                            command = new[] { "pwsh", "-Command", $"Get-Content -LiteralPath '{file}'" },
                            cwd = store,
                            exit_code = exit,
                            aggregated_output = "fixture",
                        },
                    },
                }
            ),
            4 + exit
        );
    }

    Check(seen.Count == 4 && seen.All(e => e.Hit.File == "test note.md"), "both providers reconstruct the same memory identity");
    foreach (var (session, turn) in new[] { ("claude-s", "turn-c"), ("codex-s", "turn-x") })
    {
        Check(
            seen.Where(e => e.Session == session && e.Turn == turn).Select(e => e.Action).SequenceEqual(["shown", "opened"]),
            "exposure and successful read share one turn; failures are excluded"
        );
    }

    foreach (var interrupted in new[] { true, false })
    {
        var id = "ps-" + interrupted;
        c.Read(
            Element(
                new
                {
                    type = "assistant",
                    sessionId = "claude-s",
                    parentUuid = "user",
                    timestamp = at,
                    message = new
                    {
                        content = new[]
                        {
                            new
                            {
                                type = "tool_use",
                                id,
                                name = "PowerShell",
                                input = new { command = $"Get-Content -LiteralPath '{file}'" },
                            },
                        },
                    },
                }
            ),
            7
        );
        c.Read(
            Element(
                new
                {
                    type = "user",
                    sessionId = "claude-s",
                    timestamp = at,
                    toolUseResult = new
                    {
                        stdout = "fixture",
                        stderr = "",
                        interrupted,
                    },
                    message = new
                    {
                        content = new[]
                        {
                            new
                            {
                                type = "tool_result",
                                tool_use_id = id,
                                content = "fixture",
                            },
                        },
                    },
                }
            ),
            8
        );
    }

    Check(seen.Count == 5 && seen[^1].Action == "opened", "Claude PowerShell counts only completed reads");
}

static void TranscriptContracts()
{
    var transcript = new Transcript(true, false, "session", "/project");
    const string timestamp = "2026-10-22T12:00:00Z";
    var message = JsonSerializer.SerializeToUtf8Bytes(
        new
        {
            type = "response_item",
            timestamp,
            payload = new
            {
                type = "message",
                role = "user",
                content = new[] { new { type = "input_text", text = "A real user message" } },
            },
        }
    );
    Check(transcript.TryRead(new ReadOnlySequence<byte>(message), 2, true, out var parsed) && parsed.Ts == timestamp, "chat uses original message timestamp");
    foreach (var type in new[] { "function_call", "function_call_output", "reasoning" })
    {
        var tool = JsonSerializer.SerializeToUtf8Bytes(
            new
            {
                type = "response_item",
                timestamp,
                payload = new { type, text = "Never index tool records" },
            }
        );
        Check(!transcript.TryRead(new ReadOnlySequence<byte>(tool), 3, true, out _), "Codex tool/reasoning records excluded");
    }

    foreach (
        var record in new[]
        {
            "[external_agent_tool_call: Read]\nfile: C:\\notes.md\n[/external_agent_tool_call]",
            "[external_agent_tool_result]\n1\t# Notes\n[/external_agent_tool_result]",
        }
    )
    {
        var imported = JsonSerializer.SerializeToUtf8Bytes(
            new
            {
                type = "response_item",
                timestamp,
                payload = new
                {
                    type = "message",
                    role = "assistant",
                    content = new[] { new { type = "output_text", text = record } },
                },
            }
        );
        Check(!transcript.TryRead(new ReadOnlySequence<byte>(imported), 4, true, out _), "tool records of an imported Claude session excluded");
    }

    var report = JsonSerializer.SerializeToUtf8Bytes(
        new
        {
            type = "response_item",
            timestamp,
            payload = new
            {
                type = "message",
                role = "user",
                content = new[] { new { type = "input_text", text = "<task-notification>\n<result>The subagent's report</result>\n</task-notification>" } },
            },
        }
    );
    Check(transcript.TryRead(new ReadOnlySequence<byte>(report), 5, true, out _), "subagent report of an imported Claude session kept");
    var claude = JsonSerializer.SerializeToUtf8Bytes(
        new
        {
            type = "user",
            timestamp,
            message = new { role = "user", content = new[] { new { type = "tool_result", text = "Never index a tool result" } } },
        }
    );
    Check(!ClaudeMessages.TryReadKept(claude, true, out _), "Claude tool result excluded");

    var findings = new string('f', ClaudeMessages.AssistantMinChars);

    byte[] ToolUse(string name, object input)
    {
        return JsonSerializer.SerializeToUtf8Bytes(
            new
            {
                type = "assistant",
                timestamp,
                message = new
                {
                    role = "assistant",
                    content = new object[]
                    {
                        new
                        {
                            type = "tool_use",
                            id = "toolu_1",
                            name,
                            input,
                        },
                    },
                },
            }
        );
    }

    Check(
        ClaudeMessages.TryReadKept(ToolUse("SubagentHandback", new { message = "VERDICT: no guard blocks the date change. " + findings }), true, out var handback)
            && handback.Role == "assistant"
            && handback.Text.StartsWith("VERDICT: no guard", StringComparison.Ordinal),
        "subagent handback report indexed"
    );
    Check(
        ClaudeMessages.TryReadKept(
            ToolUse("StructuredOutput", new { verdict = "refuted", findings = new[] { new { reason = findings, line = 12 } } }),
            true,
            out var structured
        )
            && structured.Text == "refuted\n\n" + findings,
        "structured report indexed as its string values"
    );
    Check(
        !ClaudeMessages.TryReadKept(ToolUse("Write", new { file_path = "C:\\notes.md", content = "Never index a tool call. " + findings }), true, out _),
        "other Claude tool calls excluded"
    );
}
