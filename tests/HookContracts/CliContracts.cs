using System.Diagnostics;
using System.IO.Pipes;
using System.Text;
using System.Text.Json;
using MemFind;
using MemFind.PromptHook;
using Microsoft.Data.Sqlite;

namespace HookContracts;

internal static class CliContracts
{
    public static void Run(string exe)
    {
        exe = Path.GetFullPath(exe);
        if (!File.Exists(exe))
        {
            throw new FileNotFoundException("Expected a memfind executable or DLL.", exe);
        }

        var root = Directory.CreateTempSubdirectory("memfind-cli-");
        try
        {
            Verify(exe, root.FullName);
        }
        finally
        {
            root.Delete(true);
        }
    }

    private static void Verify(string exe, string root)
    {
        string? stdin = null;
        var store = Folder("store with spaces");
        var claude = Folder("claude");
        var codexHome = Folder("codex-home");
        var codex = Folder("codex-home/sessions");
        var memory = Folder("codex-home/memories");
        var envStore = Path.Combine(root, "env store");
        var file = Path.Combine(codex, "rollout-a.jsonl");
        var archive = Path.Combine(codex, "rollout-agent.jsonl.zst");
        var fixtureDir = Path.Combine(AppContext.BaseDirectory, "fixtures");
        File.Copy(Path.Combine(fixtureDir, "rollout-agent.jsonl.zst"), archive);
        File.WriteAllLines(
            file,
            [
                """{"type":"session_meta","payload":{"id":"fixture","cwd":"/kitchen","source":"cli"}}""",
                Message("user", "How do I bake sourdough bread?"),
                """{"type":"event_msg","payload":{"type":"user_message","message":"DO_NOT_INDEX"}}""",
                Message("assistant", "Ferment a sourdough starter overnight before baking the bread."),
                Message("developer", "SYSTEM_DO_NOT_INDEX"),
                """{"type":"response_item","payload":{"type":"function_call_output","output":"TOOL_DO_NOT_INDEX"}}""",
                """{"type":"response_item","payload":{"type":"reasoning","summary":"REASONING_DO_NOT_INDEX"}}""",
            ]
        );
        File.WriteAllText(Path.Combine(claude, "main.jsonl"), Claude("Explain how to deploy a Docker container onto Kubernetes safely."));
        var agentDir = Folder("claude/subagents");
        File.WriteAllText(Path.Combine(agentDir, "worker.jsonl"), Claude("Check the Kubernetes deployment health and container readiness probes."));
        File.WriteAllText(Path.Combine(store, "MEMORY.md"), "- [Kubernetes](kubernetes.md)\n");
        File.WriteAllText(Path.Combine(store, "kubernetes.md"), "---\nname: Kubernetes\ndescription: Deploy containers with readiness probes.\n---\n");
        var memoryFile = Path.Combine(memory, "MEMORY.md");
        File.WriteAllText(memoryFile, "# Baking\nFerment the sourdough bread starter overnight.\n\n# Gardening\nTomatoes need sunshine.\n");
        File.WriteAllText(Path.Combine(memory, "memory_summary.md"), "# Preferences\nUse readiness probes for Docker deployments.\n");
        File.WriteAllText(Path.Combine(Folder("codex-home/memories/rollout_summaries"), "baking.md"), "# Baking session\nBake sourdough slowly.\n");
        File.WriteAllText(Path.Combine(memory, "raw_memories.md"), "RAW_DUPLICATE_DO_NOT_INDEX");
        Call(0, "--help");
        Call(2, "bread", "--chats", "--memories");
        Call(0, "index");
        CheckCount("chatItems", 5);
        CheckCount("transcripts", 4);
        CheckCount("memories", 5);
        var hits = Rows("sourdough bread", "-k", "30");
        Check(Sources(hits).SetEquals(["memory", "codex", "codex-agent", "chat", "agent"]), "mixed sources and agents");
        Check(hits.All(hit => !hit.ToString().Contains("DO_NOT_INDEX")), "tool and system records excluded");
        Check(
            hits.Any(hit => hit.GetProperty("source").GetString() == "memory" && hit.GetProperty("theme").GetString() == "codex" && hit.GetProperty("line").GetInt64() > 0),
            "Codex memory anchor"
        );
        foreach (var literal in new[] { "index", "backfill-hits", "stats", "--help" })
        {
            var rows = ReadRows(Invoke(0, true, "--chats", "--json", "-k", "1", "--", literal).Output);
            Check(rows.Length == 1 && rows[0].TryGetProperty("session", out _), $"literal chat query: {literal}");
        }
        var recency = Rows("sourdough bread", "-k", "30", "--recency-boost", "10", "--recency-half-life", "1");
        Check(hits.Select(hit => hit.GetRawText()).SequenceEqual(recency.Select(hit => hit.GetRawText())), "prompt recency settings do not affect ordinary CLI search");
        foreach (var source in new[] { "codex", "codex-agent" })
        {
            var hit = hits.First(h => h.GetProperty("source").GetString() == source);
            var shown = Rows("show", $"{hit.GetProperty("file").GetString()}:{hit.GetProperty("line").GetInt64()}", "-c", "0").Single();
            Check(shown.GetProperty("anchor").GetBoolean() && shown.GetProperty("uuid").GetString() == hit.GetProperty("uuid").GetString(), "stored source anchor resolves");
            Check(shown.GetProperty("text").GetString() == hit.GetProperty("text").GetString(), "whole fixture message round-trips");
        }

        var context = Rows("show", $"{file}:2", "-c", "1");
        Check(context.Length == 2 && context[0].GetProperty("anchor").GetBoolean() && context[1].GetProperty("line").GetInt64() == 4, "show context skips event rows");
        Call(1, "show", $"{file}:3");
        Check(Invoke(0, true, "index").Error.Contains("read 0 file(s)"), "unchanged transcript index skips every file");
        File.AppendAllText(file, Message("user", "What oven temperature should I use?"));
        Call(0, "index");
        CheckCount("chatItems", 5);
        File.AppendAllText(file, "\n");
        Call(0, "index");
        CheckCount("chatItems", 6);
        Call(0, "index", "--no-agents");
        CheckCount("chatItems", 4);
        Check(Sources(Rows("bread", "--chats", "-k", "30")).SetEquals(["chat", "codex"]), "agent query excludes agent hits");
        Call(0, "index");
        File.Copy(Path.Combine(fixtureDir, "rollout-agent-updated.jsonl.zst"), archive, true);
        Call(0, "index");
        CheckCount("chatItems", 7);
        File.Delete(archive);
        Call(0, "index");
        CheckCount("chatItems", 5);
        File.WriteAllText(memoryFile, "# Baking\nSourdough now ferments for forty eight hours.\n");
        Call(0, "index", "--memory-only");
        CheckCount("memories", 4);
        var afterEdit = Rows("forty eight hours", "--memories", "-k", "30");
        Check(
            afterEdit.Any(hit => hit.GetProperty("description").GetString()!.Contains("forty eight hours"))
                && afterEdit.All(hit => !hit.GetProperty("description").GetString()!.Contains("Tomatoes")),
            "memory edit replaces old passages"
        );

        Call(0, "index", "--sources", "claude");
        CheckCount("chatItems", 2);
        CheckCount("transcripts", 2);
        CheckCount("memories", 1);
        Check(Sources(Rows("bread", "--chats", "-k", "30")).SetEquals(["chat", "agent"]), "Claude-only chat index");
        Check(Rows("bread", "--memories", "-k", "30").All(hit => hit.GetProperty("theme").GetString() != "codex"), "Claude-only index omits Codex memory");
        var unchanged = Invoke(0, true, "index", "--sources", "claude").Error;
        Check(unchanged.Contains("read 0 file(s)") && !unchanged.Contains("rebuilding"), "unchanged source filter preserves state");
        using (var db = new SqliteConnection($"Data Source={Path.Combine(store, ".memfind", "memfind.db")};Pooling=False"))
        {
            db.Open();
            Db.Exec(db, "DELETE FROM settings WHERE key = 'sources'");
        }

        Call(0, "index", "--chats-only", "--sources", "claude");
        CheckCount("transcripts", 2);
        CheckCount("chatItems", 2);
        Call(0, "index", "--sources", "claude,codex");
        CheckCount("chatItems", 5);
        CheckCount("memories", 4);
        Call(0, "index", "--sources", "codex");
        CheckCount("chatItems", 3);
        CheckCount("memories", 4);
        Check(Sources(Rows("bread", "--chats", "-k", "30")).SetEquals(["codex"]), "Codex-only chat index");
        foreach (var invalid in new[] { "claude,", "", "foo", "claude,foo" })
        {
            Call(2, "index", "--sources", invalid);
        }

        Call(2, "index", "--sources");
        Call(1, "index", "--sources", "claude", "--claude-projects", Path.Combine(root, "absent"), "--store", Path.Combine(root, "missing-sources-store"));

        Invoke(0, false, "index", "--memory-only", "--sources", "codex");
        var defaults = EnvRows("stats").Single();
        Check(defaults.GetProperty("store").GetString() == envStore && defaults.GetProperty("memories").GetInt32() == 3, "MEMFIND_STORE and CODEX_HOME memory defaults");
        Check(Sources(EnvRows("bread", "-k", "30")).SetEquals(["memory"]), "combined query falls back to memories");
        Invoke(1, false, "bread", "--chats");

        var chatsStore = Path.Combine(root, "chats-only-store");
        Invoke(0, false, "--store", chatsStore, "index", "--chats-only", "--sources", "codex");
        Check(Sources(EnvRows("--store", chatsStore, "bread", "-k", "30")).SetEquals(["codex"]), "combined query falls back to chats through CODEX_HOME sessions");
        Invoke(1, false, "--store", chatsStore, "bread", "--memories");
        var homeChild = Path.GetFileName(root) + "-unused";
        var expanded = EnvRows("stats", "--store", $"~/{homeChild}").Single().GetProperty("store").GetString();
        Check(
            Paths.Comparer.Equals(expanded, Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), homeChild)),
            "store flag expands tilde and takes precedence over MEMFIND_STORE"
        );

        Call(2, "bread", "--model", "gemma,gemma2");
        Call(2, "index", "--memory-only", "--model", "gemma,gemma");
        Call(0, "index", "--memory-only", "--sources", "claude");
        var solo = Rows("Kubernetes readiness probes", "--memories", "--no-fts", "-k", "1").Single();
        Check(solo.GetProperty("file").GetString() == "kubernetes.md" && !solo.TryGetProperty("models", out _), "single-model cosine hit");
        var hybrid = Rows("Kubernetes readiness probes", "--memories", "-k", "1").Single();
        Check(
            Legs(hybrid).Select(leg => leg.GetProperty("model").GetString()).ToHashSet().SetEquals(["gemma", "fts"])
                && Legs(hybrid).All(leg => leg.GetProperty("rank").GetInt32() == 1)
                && hybrid.GetProperty("score").GetDouble() == Math.Round(1.25d / 61d, 4),
            "BM25 fuses with the model leg at rank one"
        );
        Check(
            !Directory
                .EnumerateFiles(Path.Combine(store, ".memfind"))
                .Any(p => p.EndsWith(".vec") || p.EndsWith(".meta.jsonl") || p.EndsWith(".state.json") || p.EndsWith(".json")),
            "SQLite-only index"
        );

        // index records hook displays and reads into hits.db, resuming each transcript where the last run stopped.
        var hooked = Path.Combine(Folder("claude/hooked"), "session.jsonl");
        var block =
            "memfind: memories, past chats and subagent chats matching this prompt - Read the relevant ones "
            + "before searching the filesystem; source is the second column (memory = curated store, chat = main session, "
            + "agent = subagent transcript whose \"user\" is the brief); chat and agent hits are speculative "
            + "(`memfind show <path:line> -c 3` for context):\n  0.62  memory  kubernetes.md  Kubernetes - Deploy containers";
        File.WriteAllText(hooked, Prompt("p1", null) + Shown("p1") + Opened("p1") + Prompt("p2", "r-p1"));
        var indexed = Invoke(0, true, "index", "--chats-only", "--sources", "claude").Error;
        Check(indexed.Contains("claude: 3 transcripts, 2 new events, 2 new hits, 0 already seen"), $"index records hits: {indexed}");
        Check(HitEvents() == "opened:p1,shown:p1", "index records shown and opened events");
        indexed = Invoke(0, true, "index", "--chats-only", "--sources", "claude").Error;
        Check(indexed.Contains("claude: 3 transcripts, 0 new events, 0 new hits, 0 already seen"), $"unchanged transcripts are skipped: {indexed}");
        File.AppendAllText(hooked, Shown("p2") + Prompt("p3", "a-p2"));
        Call(0, "index", "--chats-only", "--sources", "claude");
        Check(HitEvents() == "opened:p1,shown:p1,shown:p2", "an appended turn is recorded by the next index");
        Check(Invoke(0, true, "backfill-hits").Output.Contains("claude: 3 transcripts, 0 new events, 0 new hits, 0 already seen"), "backfill-hits after index adds nothing");
        Check(
            Invoke(0, true, "backfill-hits", "--full").Output.Contains("claude: 3 transcripts, 0 new events, 0 new hits, 3 already seen"),
            "a full backfill finds every indexed event"
        );
        Console.WriteLine("PASS: CLI paths, fallback, source switching, memory edits, transcript updates, anchors and full-text fusion");

        var documents = Folder("documents");
        File.WriteAllText(Path.Combine(documents, "baking.md"), "# Sourdough\n\nBread starters need flour.\n");
        File.WriteAllText(Path.Combine(documents, "hosting.md"), "# Hosting\n\nContainers need health probes.\n");
        Call(0, "collection", "add", "sample", documents);
        Call(0, "index", "--docs");
        using (var db = new SqliteConnection($"Data Source={Path.Combine(store, ".memfind", "memfind.db")};Pooling=False"))
        {
            db.Open();
            Check(Db.Scalar(db, "SELECT count(DISTINCT v) FROM doc_vec") is 2L, "separate passages have distinct vectors");
            Db.Exec(db, "UPDATE doc_vec SET v = zeroblob(length(v))");
            Call(0, "index", "--docs", "--rebuild");
            Check(Db.Scalar(db, "SELECT count(DISTINCT v) FROM doc_vec") is 2L, "explicit document rebuild replaces stale vectors");
        }

        // context-hook starts a detached backfill-hits --transcript that records the transcript's finished turns.
        File.AppendAllText(hooked, Shown("p3") + Prompt("p4", "a-p3"));
        stdin = JsonSerializer.Serialize(
            new
            {
                hook_event_name = "UserPromptSubmit",
                prompt = "next",
                session_id = "hooked",
                transcript_path = hooked,
                cwd = root,
            }
        );
        Call(0, "context-hook");
        Until(
            () => HookedHits() == "opened:p1,shown:p1,shown:p2,shown:p3|" + (new FileInfo(hooked).Length - Prompt("p4", "a-p3").Length),
            "context-hook records the finished turn"
        );
        File.AppendAllText(hooked, Shown("p4") + Prompt("p5", "a-p4"));
        Call(0, "context-hook");
        Call(0, "context-hook");
        stdin = null;
        Until(
            () => HookedHits() == "opened:p1,shown:p1,shown:p2,shown:p3,shown:p4|" + (new FileInfo(hooked).Length - Prompt("p5", "a-p4").Length),
            "concurrent detached backfills record the next turn once"
        );
        File.AppendAllText(hooked, Shown("p5"));
        var backfill = Invoke(0, true, "backfill-hits").Output;
        Check(backfill.Contains("claude: 3 transcripts, 1 new events, 1 new hits, 0 already seen"), $"backfill resumes where the hook stopped: {backfill}");
        Check(HitEvents().EndsWith(",shown:p4,shown:p5"), "backfill adds only the unseen turn");
        Console.WriteLine("PASS: context-hook records finished turns through a detached backfill-hits --transcript");

        // The prompt hook asks the serve host for its whole output; without a host it computes the same bytes itself.
        var hookLog = Path.Combine(root, "hook.log");
        var since = DateTime.Now;
        try
        {
            var prompt = "How should I deploy Kubernetes containers with readiness probes?";
            var local = Hook(prompt, false);
            Check(local.Length > 0 && LastHookPath() == "local", "local hook output");
            Check(
                Hook(prompt, true) == local && LastHookPath() == "local" && File.ReadLines(hookLog).Last().Contains("gemma=started("),
                "hook falls back to its own search and starts the absent host"
            );
            var hosted = "";
            for (var wait = Stopwatch.StartNew(); wait.Elapsed < TimeSpan.FromSeconds(60) && LastHookPath() != "host-context"; )
            {
                Thread.Sleep(250);
                hosted = Hook(prompt, true);
            }

            Check(LastHookPath() == "host-context" && hosted == local, "host-context output equals local output");
            Check(
                Hook("too short", true) == "" && Hook("Unrelated words about nothing in particular", true) == Hook("Unrelated words about nothing in particular", false),
                "host and local agree on skipped prompts"
            );

            if (OperatingSystem.IsWindows())
            {
                var pattern = $"search-v1-cpu-memfind-gemma-{Environment.UserName}-{SearchPipe.StoreKey(store)}-*";
                var pipe = Path.GetFileName(Directory.GetFiles(@"\\.\pipe\", pattern).Single());
                var expected = Rows("Kubernetes", "--chats", "-k", "2");
                var reply = Request(pipe, """{"query":"Kubernetes","k":2}""");
                var actual = reply.GetProperty("hits").EnumerateArray().ToArray();
                Check(actual.Length > 0 && actual.Select(Anchor).SequenceEqual(expected.Select(Anchor)), "resident chat search matches CLI anchors");
                Check(Request(pipe, "{}").GetProperty("error").GetString() == "invalid_request", "bad JSONL request leaves the host running");
                Check(Request(pipe, """{"query":"Kubernetes","k":1}""").GetProperty("hits").GetArrayLength() == 1, "resident chat limit");

                static string Anchor(JsonElement row) => $"{row.GetProperty("file")}:{row.GetProperty("line")}:{row.GetProperty("chunk")}";
            }

            // An index run rebuilding a schema 2 store (no schema 5 tables) under the host's pooled readers.
            using (var db = new SqliteConnection($"Data Source={Path.Combine(store, ".memfind", "memfind.db")};Pooling=False"))
            {
                db.Open();
                Db.Exec(db, "DROP TABLE memory_fts; DROP TABLE memories; DROP TABLE chat_fts; DROP TABLE chats; PRAGMA user_version = 2");
            }

            Check(Hook(prompt, true) == "" && LastHookPath() == "host-context", "host sees a store that is no longer ready");
            Call(0, "index", "--sources", "claude");
            local = Hook(prompt, false);
            Check(local.Length > 0 && Hook(prompt, true) == local && LastHookPath() == "host-context", "host survives a schema migration");
        }
        finally
        {
            StopHosts(exe, since);
        }

        Console.WriteLine("PASS: prompt hook through the serve host, local fallback and schema migration");

        var relay = Path.Combine(Path.GetDirectoryName(exe)!, "memfind-hook.exe");
        if (OperatingSystem.IsWindows() && exe.EndsWith(".exe", StringComparison.OrdinalIgnoreCase) && File.Exists(relay))
        {
            VerifyWindowsHook();
        }

        void VerifyWindowsHook()
        {
            // Configure a private copy. Never overwrite an installed hook's profile or use its host.
            var app = Folder("hook Ω");
            var cli = Path.Combine(app, "memfind.exe");
            var client = Path.Combine(app, "memfind-hook.exe");
            var profile = Path.Combine(app, "memfind-hook.bin");
            var source = Path.GetDirectoryName(exe)!;
            File.Copy(relay, client);
            File.Copy(exe, cli);
            foreach (var dll in new[] { "onnxruntime.dll", "e_sqlite3.dll", "sqlite-vector/vector.dll" })
            {
                var copy = Path.Combine(app, dll);
                Directory.CreateDirectory(Path.GetDirectoryName(copy)!);
                File.Copy(Path.Combine(source, dll), copy);
            }

            const string prompt = "How should I deploy Kubernetes containers with readiness probes?";
            Check(Hook(prompt, true, client) == "", "unconfigured relay leaves the prompt alone");
            var configure = new ProcessStartInfo(cli)
            {
                UseShellExecute = false,
                ArgumentList = { "configure-hook", "--store", store, "--threads", "2", "--budget-ms", "20000" },
            };
            using (var process = Process.Start(configure)!)
            {
                Check(process.WaitForExit(10000) && process.ExitCode == 0 && File.Exists(profile), "configure the Windows hook");
            }

            var config = File.ReadAllBytes(profile);
            const int headerSize = 4 + sizeof(int) + 29 + sizeof(bool); // MFH1, budget, serialized search options, CLI-only flag
            var pipe = Encoding.Unicode.GetString(config.AsSpan(headerSize)).Split('\0')[0];
            var name = Path.GetFileName(pipe);
            foreach (var hang in new[] { false, true })
            {
                using var stub = new NamedPipeServerStream(name, PipeDirection.InOut, 1, PipeTransmissionMode.Byte, PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
                var connected = stub.WaitForConnectionAsync();
                var result = Task.Run(() => Hook(prompt, true, client));
                Check(connected.Wait(5000), "relay connected to the configured pipe");
                using var reader = new BinaryReader(stub, Encoding.UTF8, true);
                Check(reader.ReadInt32() == -1, "context request");
                // Read the whole frame before replying. A synchronous client can still be blocked in WriteFile.
                var size = reader.ReadInt32();
                var frame = reader.ReadBytes(size);
                using var body = new BinaryReader(new MemoryStream(frame));
                Check(frame.Length == size && body.ReadString().Contains(prompt), "relay sends the input event");
                if (!hang)
                {
                    stub.Write([10, 0, 0, 0, 1]);
                    stub.Disconnect();
                }

                Check(result.Wait(4000) && result.Result == "", "a stalled or partial reply leaves stdout empty");
            }

            var started = DateTime.Now;
            try
            {
                var expected = Hook(prompt, false);
                Check(
                    expected.Length > 0 && Hook(prompt, true, client) == expected && File.ReadLines(hookLog).Last().Contains("gemma=started("),
                    "cold relay starts the host"
                );
                Check(SpinWait.SpinUntil(() => Directory.GetFiles(@"\\.\pipe\", name).Length > 0, 10000), "relay host ready");
                var lines = File.ReadAllLines(hookLog).Length;
                Check(Hook(prompt, true, client) == expected && Hook("too short", true, client) == "", "warm relay matches the original hook");
                Check(File.ReadAllLines(hookLog).Length == lines, "warm relay bypasses the CLI");
                Check(Hook(prompt, false, client) == expected && File.ReadAllLines(hookLog).Length == lines + 1, "MEMFIND_HOOK_HOST=off uses local fallback");

                configure.ArgumentList.Add("--fts-weight");
                configure.ArgumentList.Add("0.75");
                using var process = Process.Start(configure)!;
                Check(process.WaitForExit(10000) && process.ExitCode == 0, "replace the profile");
                Check(Hook(prompt, true, client) == expected && File.ReadAllLines(hookLog).Length == lines + 2, "custom weight uses the CLI fallback");
            }
            finally
            {
                StopHosts(cli, started);
            }

            File.WriteAllBytes(profile, config[..10]);
            Check(Hook(prompt, true, client) == "", "truncated hook profile leaves stdout empty");
            Console.WriteLine("PASS: Windows Rust hook, cold start, direct pipe, local fallback and timeouts");
        }

        string Folder(string path) => Directory.CreateDirectory(Path.Combine(root, path)).FullName;
        void CheckCount(string name, int expected) => Check(Rows("stats").Single().GetProperty(name).GetInt32() == expected, name);
        JsonElement[] Rows(params string[] args) => ReadRows(Invoke(0, true, [.. args, "--json"]).Output);
        JsonElement[] EnvRows(params string[] args) => ReadRows(Invoke(0, false, [.. args, "--json"]).Output);
        void Call(int expected, params string[] args) => Invoke(expected, true, args);
        string? LastHookPath() =>
            File.Exists(hookLog)
                ? File.ReadLines(hookLog).Last().Split(' ')[1] switch
                {
                    "path=host-context" => "host-context",
                    "path=local" => "local",
                    _ => null,
                }
                : null;

        string Hook(string prompt, bool host, string? client = null)
        {
            var isDll = client is null && exe.EndsWith(".dll", StringComparison.OrdinalIgnoreCase);
            var start = new ProcessStartInfo(isDll ? Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet" : client ?? exe)
            {
                UseShellExecute = false,
                RedirectStandardInput = true,
                RedirectStandardError = true,
                RedirectStandardOutput = true,
                WorkingDirectory = root,
            };
            if (isDll)
            {
                start.ArgumentList.Add(exe);
            }

            if (client is null)
            {
                foreach (var arg in new[] { "context-hook", "--store", store, "--threads", "2", "--budget-ms", "20000" })
                {
                    start.ArgumentList.Add(arg);
                }
            }

            start.Environment["MEMFIND_HOOK_LOG"] = hookLog;
            if (!host)
            {
                start.Environment["MEMFIND_HOOK_HOST"] = "off";
            }

            using var process = Process.Start(start)!;
            process.StandardInput.Write(
                JsonSerializer.Serialize(
                    new
                    {
                        hook_event_name = "UserPromptSubmit",
                        session_id = "hook",
                        prompt,
                    }
                )
            );
            process.StandardInput.Close();
            var output = process.StandardOutput.ReadToEndAsync();
            process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(60_000))
            {
                process.Kill(true);
                throw new TimeoutException(prompt);
            }

            Check(process.ExitCode == 0, $"context-hook exited {process.ExitCode}");
            return output.GetAwaiter().GetResult();
        }

        string HitEvents()
        {
            using var db = new SqliteConnection($"Data Source={Path.Combine(store, ".memfind", "hits.db")};Pooling=False");
            db.Open();
            return (string?)Db.Scalar(db, "SELECT group_concat(action || ':' || turn, ',') FROM (SELECT action, turn FROM events ORDER BY turn, action)") ?? "";
        }

        string Line(object record) => JsonSerializer.Serialize(record) + "\n";

        string Prompt(string id, string? parent) =>
            Line(
                new
                {
                    type = "user",
                    uuid = "u-" + id,
                    parentUuid = parent,
                    promptId = id,
                    sessionId = "hooked",
                    timestamp = "2026-12-01T00:00:00Z",
                    message = new { role = "user", content = "prompt " + id },
                }
            );

        string Shown(string id) =>
            Line(
                new
                {
                    type = "attachment",
                    uuid = "a-" + id,
                    parentUuid = "u-" + id,
                    sessionId = "hooked",
                    timestamp = "2026-12-01T00:00:00Z",
                    attachment = new
                    {
                        type = "hook_additional_context",
                        hookEvent = "UserPromptSubmit",
                        content = new[] { block },
                    },
                }
            );

        string Opened(string id) =>
            Line(
                new
                {
                    type = "assistant",
                    uuid = "t-" + id,
                    parentUuid = "a-" + id,
                    sessionId = "hooked",
                    timestamp = "2026-12-01T00:00:00Z",
                    message = new
                    {
                        role = "assistant",
                        content = new[]
                        {
                            new
                            {
                                type = "tool_use",
                                id = "tool-" + id,
                                name = "Read",
                                input = new { file_path = Path.Combine(store, "kubernetes.md") },
                            },
                        },
                    },
                }
            )
            + Line(
                new
                {
                    type = "user",
                    uuid = "r-" + id,
                    parentUuid = "t-" + id,
                    sessionId = "hooked",
                    timestamp = "2026-12-01T00:00:00Z",
                    message = new
                    {
                        role = "user",
                        content = new[]
                        {
                            new
                            {
                                type = "tool_result",
                                tool_use_id = "tool-" + id,
                                content = "fixture",
                            },
                        },
                    },
                }
            );

        // The hooked transcript's events, then its saved resume offset.
        string HookedHits()
        {
            using var db = new SqliteConnection($"Data Source={Path.Combine(store, ".memfind", "hits.db")};Pooling=False");
            db.Open();
            return HitEvents() + "|" + Db.Scalar(db, "SELECT length FROM transcripts WHERE path = $path", ("$path", hooked));
        }

        void Until(Func<bool> condition, string name)
        {
            var wait = Stopwatch.StartNew();
            while (true)
            {
                try
                {
                    if (condition())
                    {
                        return;
                    }
                }
                catch (SqliteException)
                {
                    // The detached backfill may still be creating the schema.
                }

                Check(wait.Elapsed < TimeSpan.FromSeconds(30), name);
                Thread.Sleep(50);
            }
        }

        (string Output, string Error) Invoke(int expected, bool explicitPaths, params string[] args)
        {
            var isDll = exe.EndsWith(".dll", StringComparison.OrdinalIgnoreCase);
            var start = new ProcessStartInfo(isDll ? Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet" : exe)
            {
                UseShellExecute = false,
                RedirectStandardError = true,
                RedirectStandardOutput = true,
                RedirectStandardInput = stdin != null,
                WorkingDirectory = root,
            };
            if (isDll)
            {
                start.ArgumentList.Add(exe);
            }

            start.Environment["MEMFIND_STORE"] = envStore;
            start.Environment["CODEX_HOME"] = codexHome;
            string[] paths = explicitPaths
                ? ["--store", store, "--claude-projects", claude, "--codex-sessions", codex, "--codex-memories", memory]
                : ["--claude-projects", claude];
            foreach (var arg in paths.Concat(["--threads", "2", "--offline"]).Concat(args))
            {
                start.ArgumentList.Add(arg);
            }
            using var process = Process.Start(start)!;
            if (stdin != null)
            {
                process.StandardInput.Write(stdin);
                process.StandardInput.Close();
            }

            var output = process.StandardOutput.ReadToEndAsync();
            var error = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(180_000))
            {
                process.Kill(true);
                throw new TimeoutException(string.Join(' ', args));
            }
            var stdout = output.GetAwaiter().GetResult();
            var stderr = error.GetAwaiter().GetResult();
            Check(process.ExitCode == expected, $"{string.Join(' ', args)} exited {process.ExitCode}: {stderr}");
            return (stdout, stderr);
        }
    }

    private static JsonElement Request(string name, string json)
    {
        using var pipe = new NamedPipeClientStream(".", name, PipeDirection.InOut, PipeOptions.CurrentUserOnly | PipeOptions.Asynchronous);
        pipe.Connect(3000);
        pipe.Write(Encoding.UTF8.GetBytes(json + "\n"));
        using var reader = new StreamReader(pipe);
        var line = reader.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(10)).GetAwaiter().GetResult();
        return JsonSerializer.Deserialize<JsonElement>(line!);
    }

    /// <summary>Stops the serve hosts the hooks under test started: this build's processes, started since the run began.</summary>
    private static void StopHosts(string exe, DateTime since)
    {
        var dll = exe.EndsWith(".dll", StringComparison.OrdinalIgnoreCase);
        foreach (var process in Process.GetProcessesByName(dll ? "dotnet" : Path.GetFileNameWithoutExtension(exe)))
        {
            using (process)
            {
                try
                {
                    if (process.StartTime >= since && process.Modules.Cast<ProcessModule>().Any(module => Paths.Comparer.Equals(module.FileName, exe)))
                    {
                        process.Kill();
                        process.WaitForExit(10_000);
                    }
                }
                catch (Exception e) when (e is InvalidOperationException or System.ComponentModel.Win32Exception) { }
            }
        }
    }

    private static JsonElement[] ReadRows(string output)
    {
        return output.Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(line => JsonSerializer.Deserialize<JsonElement>(line)).ToArray();
    }

    private static HashSet<string?> Sources(JsonElement[] hits)
    {
        return hits.Select(hit => hit.GetProperty("source").GetString()).ToHashSet();
    }

    private static JsonElement[] Legs(JsonElement hit)
    {
        return hit.GetProperty("models").EnumerateArray().ToArray();
    }

    private static string Message(string role, string text) =>
        JsonSerializer.Serialize(
            new
            {
                type = "response_item",
                timestamp = "2026-12-01T00:00:00Z",
                payload = new
                {
                    type = "message",
                    role,
                    content = new[] { new { type = role == "assistant" ? "output_text" : "input_text", text } },
                },
            }
        );

    private static string Claude(string text) =>
        JsonSerializer.Serialize(
            new
            {
                type = "user",
                uuid = Guid.NewGuid().ToString(),
                sessionId = "fixture",
                message = new { role = "user", content = text },
            }
        ) + "\n";

    private static void Check(bool value, string name)
    {
        if (!value)
        {
            throw new InvalidOperationException(name);
        }
    }
}
