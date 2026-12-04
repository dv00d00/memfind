using System.Diagnostics;
using System.Text.Json;
using MemFind;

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
        File.WriteAllLines(file, [
            """{"type":"session_meta","payload":{"id":"fixture","cwd":"/kitchen","source":"cli"}}""",
            Message("user", "How do I bake sourdough bread?"),
            """{"type":"event_msg","payload":{"type":"user_message","message":"DO_NOT_INDEX"}}""",
            Message("assistant", "Ferment a sourdough starter overnight before baking the bread."),
            Message("developer", "SYSTEM_DO_NOT_INDEX"),
            """{"type":"response_item","payload":{"type":"function_call_output","output":"TOOL_DO_NOT_INDEX"}}""",
            """{"type":"response_item","payload":{"type":"reasoning","summary":"REASONING_DO_NOT_INDEX"}}"""
        ]);
        File.WriteAllText(Path.Combine(claude, "main.jsonl"), Claude("Explain how to deploy a Docker container onto Kubernetes safely."));
        var agentDir = Folder("claude/subagents");
        File.WriteAllText(Path.Combine(agentDir, "worker.jsonl"), Claude("Check the Kubernetes deployment health and container readiness probes."));
        File.WriteAllText(Path.Combine(store, "MEMORY.md"), "- [Kubernetes](kubernetes.md)\n");
        File.WriteAllText(Path.Combine(store, "kubernetes.md"), "---\nname: Kubernetes\ndescription: Deploy containers with readiness probes.\n---\n");
        var memoryFile = Path.Combine(memory, "MEMORY.md");
        File.WriteAllText(memoryFile, "# Baking\nFerment the sourdough bread starter overnight.\n\n# Gardening\nTomatoes need sunshine.\n");
        File.WriteAllText(Path.Combine(memory, "memory_summary.md"), "# Preferences\nUse readiness probes for Docker deployments.\n");
        File.WriteAllText(
            Path.Combine(Folder("codex-home/memories/rollout_summaries"), "baking.md"),
            "# Baking session\nBake sourdough slowly.\n"
        );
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
        Check(hits.Any(hit => hit.GetProperty("source").GetString() == "memory"
            && hit.GetProperty("theme").GetString() == "codex"
            && hit.GetProperty("line").GetInt64() > 0), "Codex memory anchor");
        var recency = Rows("sourdough bread", "-k", "30", "--recency-boost", "10", "--recency-half-life", "1");
        Check(hits.Select(hit => hit.GetRawText()).SequenceEqual(recency.Select(hit => hit.GetRawText())),
            "prompt recency settings do not affect ordinary CLI search");
        foreach (var source in new[] { "codex", "codex-agent" })
        {
            var hit = hits.First(h => h.GetProperty("source").GetString() == source);
            var shown = Rows("show", $"{hit.GetProperty("file").GetString()}:{hit.GetProperty("line").GetInt64()}", "-c", "0").Single();
            Check(shown.GetProperty("anchor").GetBoolean() && shown.GetProperty("uuid").GetString() == hit.GetProperty("uuid").GetString(),
                "stored source anchor resolves");
            Check(shown.GetProperty("text").GetString() == hit.GetProperty("text").GetString(), "whole fixture message round-trips");
        }

        var context = Rows("show", $"{file}:2", "-c", "1");
        Check(context.Length == 2 && context[0].GetProperty("anchor").GetBoolean()
            && context[1].GetProperty("line").GetInt64() == 4, "show context skips event rows");
        Call(1, "show", $"{file}:3");
        Check(Invoke(0, true, "index").Error.Contains("read 0 file(s)"), "unchanged transcript index skips every file");
        File.AppendAllText(file, Message("user","What oven temperature should I use?"));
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
        Check(Rows("bread", "--memories", "-k", "30").All(hit => hit.GetProperty("theme").GetString() != "codex"),
            "Claude-only index omits Codex memory");
        var unchanged = Invoke(0, true, "index", "--sources", "claude").Error;
        Check(unchanged.Contains("read 0 file(s)") && !unchanged.Contains("rebuilding"), "unchanged source filter preserves state");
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
        Call(1, "index", "--sources", "claude", "--claude-projects", Path.Combine(root, "absent"),
            "--store", Path.Combine(root, "missing-sources-store"));

        Invoke(0, false, "index", "--memory-only", "--sources", "codex");
        var defaults = EnvRows("stats").Single();
        Check(defaults.GetProperty("store").GetString() == envStore && defaults.GetProperty("memories").GetInt32() == 3,
            "MEMFIND_STORE and CODEX_HOME memory defaults");
        Check(Sources(EnvRows("bread", "-k", "30")).SetEquals(["memory"]), "combined query falls back to memories");
        Invoke(1, false, "bread", "--chats");

        var chatsStore = Path.Combine(root, "chats-only-store");
        Invoke(0, false, "--store", chatsStore, "index", "--chats-only", "--sources", "codex");
        Check(Sources(EnvRows("--store", chatsStore, "bread", "-k", "30")).SetEquals(["codex"]),
            "combined query falls back to chats through CODEX_HOME sessions");
        Invoke(1, false, "--store", chatsStore, "bread", "--memories");
        var homeChild = Path.GetFileName(root) + "-unused";
        var expanded = EnvRows("stats", "--store", $"~/{homeChild}").Single().GetProperty("store").GetString();
        Check(Paths.Comparer.Equals(expanded, Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), homeChild)),
            "store flag expands tilde and takes precedence over MEMFIND_STORE");

        var fallback = Rows("Kubernetes readiness probes", "--memories", "--model", "gemma,gemma2", "--no-fts", "-k", "1").Single();
        Check(Legs(fallback).Single().GetProperty("model").GetString() == "gemma", "Gemma-only fallback without a second model index");
        Call(0, "index", "--memory-only", "--sources", "claude", "--model", "gemma,gemma2");
        foreach (var model in new[] { "gemma", "gemma2" })
        {
            var solo = Rows("Kubernetes readiness probes", "--memories", "--model", model, "--no-fts", "-k", "1").Single();
            Check(solo.GetProperty("file").GetString() == "kubernetes.md" && !solo.TryGetProperty("models", out _),
                "single-model cosine hit");
        }

        var fused = Rows("Kubernetes readiness probes", "--memories", "--model", "gemma,gemma2", "--no-fts", "-k", "1").Single();
        Check(Legs(fused).Select(leg => leg.GetProperty("model").GetString()).ToHashSet().SetEquals(["gemma", "gemma2"])
            && Legs(fused).All(leg => leg.GetProperty("rank").GetInt32() == 1)
            && fused.GetProperty("score").GetDouble() == Math.Round(2d / 61d, 4), "both model legs fuse at rank one");
        var hybrid = Rows("Kubernetes readiness probes", "--memories", "--model", "gemma,gemma2", "-k", "1").Single();
        Check(Legs(hybrid).Select(leg => leg.GetProperty("model").GetString()).ToHashSet().SetEquals(["gemma", "gemma2", "fts"]),
            "BM25 joins both model legs");
        Check(!Directory.EnumerateFiles(Path.Combine(store,".memfind")).Any(p =>
            p.EndsWith(".vec") || p.EndsWith(".meta.jsonl") || p.EndsWith(".state.json") || p.EndsWith(".json")), "SQLite-only index");
        Console.WriteLine("PASS: CLI paths, fallback, source switching, memory edits, transcript updates, anchors and model fusion");

        string Folder(string path) => Directory.CreateDirectory(Path.Combine(root, path)).FullName;
        void CheckCount(string name, int expected) => Check(Rows("stats").Single().GetProperty(name).GetInt32() == expected, name);
        JsonElement[] Rows(params string[] args) => ReadRows(Invoke(0, true, [.. args, "--json"]).Output);
        JsonElement[] EnvRows(params string[] args) => ReadRows(Invoke(0, false, [.. args, "--json"]).Output);
        void Call(int expected, params string[] args) => Invoke(expected, true, args);

        (string Output, string Error) Invoke(int expected, bool explicitPaths, params string[] args)
        {
            var isDll = exe.EndsWith(".dll", StringComparison.OrdinalIgnoreCase);
            var start = new ProcessStartInfo(isDll ? Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet" : exe)
            {
                UseShellExecute = false,
                RedirectStandardError = true,
                RedirectStandardOutput = true,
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
            var output = process.StandardOutput.ReadToEndAsync();
            var error = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(180_000))
            {
                process.Kill(true);
                throw new TimeoutException(string.Join(' ', args));
            }
            var stdout = output.GetAwaiter().GetResult();
            var stderr = error.GetAwaiter().GetResult();
            Check(process.ExitCode == expected, $"{string.Join(' ',args)} exited {process.ExitCode}: {stderr}");
            return (stdout, stderr);
        }
    }

    private static JsonElement[] ReadRows(string output)
    {
        return output.Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Select(line => JsonSerializer.Deserialize<JsonElement>(line)).ToArray();
    }

    private static HashSet<string?> Sources(JsonElement[] hits)
    {
        return hits.Select(hit => hit.GetProperty("source").GetString()).ToHashSet();
    }

    private static JsonElement[] Legs(JsonElement hit)
    {
        return hit.GetProperty("models").EnumerateArray().ToArray();
    }

    private static string Message(string role, string text) => JsonSerializer.Serialize(new {
        type = "response_item", timestamp = "2026-12-01T00:00:00Z",
        payload = new { type = "message", role, content = new[] { new { type = role == "assistant" ? "output_text" : "input_text", text } } }
    });

    private static string Claude(string text) => JsonSerializer.Serialize(new {
        type = "user", uuid = Guid.NewGuid().ToString(), sessionId = "fixture", message = new { role = "user", content = text }
    }) + "\n";

    private static void Check(bool value, string name)
    {
        if (!value)
        {
            throw new InvalidOperationException(name);
        }
    }
}
