using System.Globalization;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace MemFind.Usage;

internal sealed partial class CodexUsageHistory(string path, HistoryInput input)
{
    private readonly Dictionary<string, Call> calls = [];
    private bool copied;
    private DateTimeOffset? forkTime;
    private string? session,
        cwd,
        turn;

    public bool TurnStarted { get; private set; }

    public void Read(JsonElement record, long line)
    {
        TurnStarted = false;
        var a = Field(record, "payload");
        var type = String(record, "type");
        var kind = String(a, "type");
        if (type == "session_meta")
        {
            if (session == null)
            {
                session = String(a, "id") ?? Path.GetFileName(path);
                cwd = String(a, "cwd");
                if (String(a, "forked_from_id") != null)
                {
                    forkTime = Timestamp(a);
                    copied = true;
                }
            }
            else if (String(a, "id") != session)
            {
                copied = true;
            }

            return;
        }

        if (session == null)
        {
            return;
        }

        if (type == "event_msg" && kind == "task_started")
        {
            if (
                copied
                && forkTime is { } fork
                && Field(a, "started_at") is { ValueKind: JsonValueKind.Number } start
                && start.TryGetInt64(out var seconds)
                && seconds >= fork.ToUnixTimeSeconds()
            )
            {
                copied = false;
            }

            turn = String(a, "turn_id");
            calls.Clear();
            TurnStarted = !copied;
            return;
        }

        if (copied)
        {
            return;
        }

        if (type == "turn_context")
        {
            turn = String(a, "turn_id");
            cwd = String(a, "cwd") ?? cwd;
            return;
        }

        var meta = Field(a, "internal_chat_message_metadata_passthrough");
        var currentTurn = String(meta, "turn_id") ?? String(a, "turn_id") ?? turn;
        var at = UnixTime(meta, "create_time", 1000) ?? Timestamp(record);
        if (at == null)
        {
            return;
        }

        if (type == "event_msg")
        {
            if (
                kind == "item_completed"
                && (String(a, "thread_id") is not { } thread || thread == session)
            )
            {
                Completed(
                    Field(a, "item"),
                    currentTurn,
                    UnixTime(a, "completed_at_ms", 1) ?? at.Value,
                    line
                );
            }

            if (kind is "task_complete" or "turn_aborted")
            {
                turn = null;
                calls.Clear();
            }

            return;
        }

        if (type != "response_item")
        {
            return;
        }

        if (kind == "message" && String(a, "role") == "developer")
        {
            var content = Field(a, "content");
            var kinds = Field(meta, "content_item_kinds");
            if (content.ValueKind != JsonValueKind.Array || kinds.ValueKind != JsonValueKind.Array)
            {
                return;
            }

            for (var i = 0; i < content.GetArrayLength(); i++)
            {
                if (
                    i >= kinds.GetArrayLength()
                    || kinds[i].ValueKind != JsonValueKind.String
                    || kinds[i].GetString() != "hooks.additional_context"
                )
                {
                    continue;
                }

                if (
                    String(content[i], "type") != "input_text"
                    || String(content[i], "text") is not { } block
                    || !block.StartsWith("memfind:", StringComparison.Ordinal)
                )
                {
                    continue;
                }

                var hits = input.Displayed(block);
                if (hits.Count > 0)
                {
                    input.Emit(
                        session,
                        currentTurn,
                        Key(String(a, "id"), line) + "/" + i,
                        at.Value,
                        "shown",
                        hits
                    );
                }
            }

            return;
        }

        if (String(a, "call_id") is not { } id)
        {
            return;
        }

        if (
            (
                kind == "function_call"
                && String(a, "name") is "exec_command" or "functions.exec_command"
            ) || (kind == "custom_tool_call" && String(a, "name") is "exec" or "functions.exec")
        )
        {
            var command = Arguments(a, kind == "custom_tool_call", out var workdir);
            if (command != null && input.CommandRead(command, workdir ?? cwd) is { } hit)
            {
                calls[id] = new Call(command, workdir ?? cwd, currentTurn, hit);
            }
        }
        else if (
            kind is "function_call_output" or "custom_tool_call_output"
            && calls.Remove(id, out var call)
            && Successful(Field(a, "output"), kind == "custom_tool_call_output")
        )
        {
            input.Emit(session, call.Turn, Key(id, line), at.Value, "opened", [call.Hit]);
        }
    }

    private void Completed(JsonElement item, string? currentTurn, DateTimeOffset at, long line)
    {
        if (String(item, "type") != "CommandExecution")
        {
            return;
        }

        var argv = Field(item, "command");
        if (argv.ValueKind != JsonValueKind.Array || argv.GetArrayLength() < 3)
        {
            return;
        }

        var n = argv.GetArrayLength();
        if (
            argv[0].ValueKind != JsonValueKind.String
            || argv[n - 1].ValueKind != JsonValueKind.String
            || argv[n - 2].ValueKind != JsonValueKind.String
        )
        {
            return;
        }

        var shell = Path.GetFileNameWithoutExtension(argv[0].GetString())?.ToLowerInvariant();
        var flag = argv[n - 2].GetString();
        if (
            !(
                shell is "pwsh" or "powershell"
                && string.Equals(flag, "-Command", StringComparison.OrdinalIgnoreCase)
            ) && !(shell is "sh" or "bash" or "zsh" && flag is "-c" or "-lc")
        )
        {
            return;
        }

        var command = argv[n - 1].GetString()!;
        var workdir = String(item, "cwd") ?? cwd;
        var id = String(item, "id");
        // The same invocation also produces a tool output. Its per-command receipt is authoritative.
        if (id == null || !calls.Remove(id))
        {
            var match = calls.FirstOrDefault(pair =>
                pair.Value.Command == command
                && string.Equals(pair.Value.Cwd, workdir, StringComparison.OrdinalIgnoreCase)
                && pair.Value.Turn == currentTurn
            );
            if (match.Key != null)
            {
                calls.Remove(match.Key);
            }
        }

        if (String(item, "status") == "completed"
            && SuccessFields(item, "aggregated_output")
            && input.CommandRead(command, workdir) is { } hit)
        {
            input.Emit(session!, currentTurn, Key(id, line), at, "opened", [hit]);
        }
    }

    private static string? Arguments(JsonElement a, bool wrapper, out string? workdir)
    {
        workdir = null;
        try
        {
            if (wrapper)
            {
                var script = String(a, "input");
                if (script == null || script.Length > 8192)
                {
                    return null;
                }

                var match = DirectExec().Match(script);
                if (!match.Success)
                {
                    return null;
                }

                if (match.Groups["cwd"].Success)
                {
                    using var dir = JsonDocument.Parse(match.Groups["cwd"].Value);
                    workdir = dir.RootElement.GetString();
                }

                using var cmd = JsonDocument.Parse(match.Groups["cmd"].Value);
                return cmd.RootElement.GetString();
            }

            using var args = JsonDocument.Parse(String(a, "arguments") ?? "");
            workdir = String(args.RootElement, "workdir");
            return String(args.RootElement, "cmd");
        }
        catch (JsonException)
        {
            return null;
        }
    }
    
    private const string Literal = "\"(?:[^\"\\\\]|\\\\.)*\"";

    [GeneratedRegex(
        """^\s*text\(\s*await\s+tools\.exec_command\(\s*\{\s*"?cmd"?\s*:\s*(?<cmd>"""
            + Literal
            + """)(?:\s*,\s*"?workdir"?\s*:\s*(?<cwd>"""
            + Literal
            + """))?(?:\s*,\s*"?(?:max_output_tokens|yield_time_ms)"?\s*:\s*\d+)*\s*\}\s*\)\s*\)\s*;?\s*$"""
    )]
    private static partial Regex DirectExec();

    private static bool Successful(JsonElement result, bool wrapper)
    {
        return result.ValueKind switch
        {
            JsonValueKind.Object => !wrapper && SuccessFields(result, "output"),
            JsonValueKind.Array when wrapper && result.GetArrayLength() == 2 &&
                                     String(result[0], "text") is { } header &&
                                     header.StartsWith("Script completed\n", StringComparison.Ordinal) &&
                                     String(result[1], "text") is { } body => JsonSuccess(body),
            JsonValueKind.Array when !wrapper && result.GetArrayLength() == 1 && String(result[0], "text") is { } text
                => NativeSuccess(text),
            JsonValueKind.Array => false,
            _ => !wrapper && result.ValueKind == JsonValueKind.String && NativeSuccess(result.GetString()!)
        };
    }

    private static bool NativeSuccess(string text)
    {
        if (text.StartsWith('{'))
        {
            return JsonSuccess(text);
        }

        using var reader = new StringReader(text);
        if (
            reader.ReadLine()?.StartsWith("Chunk ID: ", StringComparison.Ordinal) != true
            || reader.ReadLine()?.StartsWith("Wall time: ", StringComparison.Ordinal) != true
            || reader.ReadLine() != "Process exited with code 0"
        )
        {
            return false;
        }

        var marker = reader.ReadLine();
        if (marker?.StartsWith("Original token count: ", StringComparison.Ordinal) == true)
        {
            marker = reader.ReadLine();
        }

        return marker is "Output:" or "Final output:"
               && !string.IsNullOrWhiteSpace(reader.ReadToEnd());
    }

    private static bool JsonSuccess(string text)
    {
        try
        {
            using var doc = JsonDocument.Parse(text);
            return SuccessFields(doc.RootElement, "output");
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private static bool SuccessFields(JsonElement obj, string output)
    {
        return Field(obj, "exit_code") is { ValueKind: JsonValueKind.Number } code
            && code.TryGetInt32(out var value)
            && value == 0
            && !string.IsNullOrWhiteSpace(String(obj, output));
    }

    private static string Key(string? id, long line)
    {
        if (string.IsNullOrEmpty(id))
        {
            return "line/" + line;
        }

        var suffix = id.StartsWith("exec-", StringComparison.Ordinal)
            ? id[5..]
            : id[(id.IndexOf('_') + 1)..];
        return Guid.TryParse(suffix, out _) ? "global:" + id : id;
    }

    private static JsonElement Field(JsonElement obj, string name)
    {
        return obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(name, out var value)
            ? value
            : default;
    }

    private static string? String(JsonElement obj, string name)
    {
        return Field(obj, name) is { ValueKind: JsonValueKind.String } s ? s.GetString() : null;
    }

    private static DateTimeOffset? Timestamp(JsonElement obj)
    {
        return DateTimeOffset.TryParse(
            String(obj, "timestamp"),
            CultureInfo.InvariantCulture,
            DateTimeStyles.AssumeUniversal,
            out var at
        )
            ? at
            : null;
    }

    private static DateTimeOffset? UnixTime(JsonElement obj, string name, int factor)
    {
        if (
            Field(obj, name) is not { ValueKind: JsonValueKind.Number } n
            || !n.TryGetDouble(out var value)
        )
        {
            return null;
        }

        var ms = value * factor;
        return ms is >= -62135596800000 and <= 253402300799999
            ? DateTimeOffset.FromUnixTimeMilliseconds((long)ms)
            : null;
    }

    private sealed record Call(string Command, string? Cwd, string? Turn, SearchHit Hit);
}
