using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace MemFind.Usage;

internal sealed class ClaudeUsageHistory(string path, HistoryInput input)
{
    private readonly string? agentFile = Path.GetFileName(path)
        .StartsWith("agent-", StringComparison.OrdinalIgnoreCase)
        ? Path.GetFileName(path).Split('.')[0][6..]
        : null;

    private readonly Dictionary<string, List<(string Fingerprint, List<SearchHit> Hits)>> blobs = [];
    private readonly HashSet<string> displayed = [];
    private readonly Dictionary<string, (string Session, string? Turn, SearchHit Hit, bool Shell)> pending = [];
    private readonly Dictionary<string, string> turns = [];
    private readonly Dictionary<string, string> unresolvedParents = [];

    public bool TurnStarted { get; private set; }

    public void Read(JsonElement record, long line)
    {
        TurnStarted = false;
        var type = Str(record, "type");
        if (Str(record, "sessionId") is not { Length: > 0 } session)
        {
            return;
        }

        var fileAgent = Field(record, "isSidechain").ValueKind == JsonValueKind.False ? null : agentFile;
        
        if ((Str(record, "agentId") ?? fileAgent) is { Length: > 0 } agent)
        {
            session += "/" + agent;
        }

        var message = Field(record, "message");
        var content = Field(message, "content");
        var attachment = Field(record, "attachment");
        var uuid = Str(record, "uuid");
        var parent = Str(record, "parentUuid");
        var turn = FindTurn(parent);
        if (
            type == "user"
            && !Flag(record, "isMeta")
            && !Flag(record, "isCompactSummary")
            && (
                content.ValueKind == JsonValueKind.String
                || (
                    content.ValueKind == JsonValueKind.Array
                    && content.GetArrayLength() > 0
                    && content.EnumerateArray().All(b => Str(b, "type") is "text" or "image" or "document")
                )
            )
        )
        {
            turn = Str(record, "promptId") ?? uuid;
            TurnStarted = (Str(record, "agentId") ?? fileAgent) == agentFile;
        }

        if (type == "attachment" && Str(attachment, "type") == "queued_command" && Flag(attachment, "humanTurn"))
        {
            turn = Str(attachment, "source_uuid") ?? uuid;
            TurnStarted = (Str(record, "agentId") ?? fileAgent) == agentFile;
        }

        if (uuid != null && turn != null)
        {
            turns[uuid] = turn;
        }
        else if (uuid != null && parent != null)
        {
            unresolvedParents[uuid] = parent;
        }

        if (type == "api-request-blob")
        {
            if (
                Str(message, "role") == "system"
                && Str(record, "hash") is { } hash
                && content.ValueKind == JsonValueKind.Array
            )
            {
                foreach (var part in content.EnumerateArray())
                {
                    if (Str(part, "type") == "text" && Str(part, "text") is { } text)
                    {
                        ReadBlob(hash, text);
                    }
                }
            }

            return;
        }

        if (
            Field(record, "timestamp") is not { ValueKind: JsonValueKind.String } timestamp
            || !timestamp.TryGetDateTimeOffset(out var at)
        )
        {
            return;
        }

        if (type == "api-request")
        {
            var tail = Field(record, "tail");
            if (tail.ValueKind == JsonValueKind.Array)
            {
                foreach (var part in tail.EnumerateArray())
                {
                    if (
                        part.ValueKind == JsonValueKind.String
                        && blobs.Remove(part.GetString()!, out var blocks)
                    )
                    {
                        foreach (var block in blocks)
                        {
                            if (displayed.Add(block.Fingerprint))
                            {
                                input.Emit(
                                    session,
                                    null,
                                    "blob:" + block.Fingerprint,
                                    at,
                                    "shown",
                                    block.Hits
                                );
                            }
                        }
                    }
                }
            }

            return;
        }

        if (
            type == "attachment"
            && Str(attachment, "type") == "hook_additional_context"
            && (Str(attachment, "hookEvent") ?? Str(attachment, "hookName")) == "UserPromptSubmit"
            && Field(attachment, "content") is { ValueKind: JsonValueKind.Array } contexts
            && uuid != null
        )
        {
            foreach (var context in contexts.EnumerateArray())
            {
                if (context.ValueKind != JsonValueKind.String || Block(context.GetString()!) is not { } block)
                {
                    continue;
                }

                displayed.Add(block.Fingerprint);
                input.Emit(session, turn, "global:" + uuid + ":" + block.Fingerprint, at, "shown", block.Hits);
            }

            return;
        }

        if (type is not ("assistant" or "user") || content.ValueKind != JsonValueKind.Array)
        {
            return;
        }

        foreach (var part in content.EnumerateArray())
        {
            if (type == "assistant" && Str(part, "type") == "tool_use" && Str(part, "id") is { } id)
            {
                var args = Field(part, "input");
                var cwd = Str(record, "cwd");
                var name = Str(part, "name");
                var offset = Field(args, "offset");
                var hit = name switch
                {
                    "Read" when Str(args, "file_path") is { } file => 
                        input.Opened(
                            file,
                            offset.ValueKind == JsonValueKind.Number
                            && offset.TryGetInt64(out var start)
                                ? start
                                : 0,
                            cwd
                        ),
                    
                    "Bash" or "PowerShell" when Str(args, "command") is { } command && !Flag(args, "run_in_background") => 
                        input.CommandRead(command, cwd),
                    
                    _ => null,
                };
                
                if (hit != null)
                {
                    pending[id] = (session, turn, hit, name != "Read");
                }
            }

            if (
                type == "user"
                && Str(part, "type") == "tool_result"
                && Str(part, "tool_use_id") is { } tool
                && pending.Remove(tool, out var call)
                && !Flag(part, "is_error")
                && Confirmed(call.Shell, Field(record, "toolUseResult"), Field(part, "content"))
            )
            {
                input.Emit(call.Session, call.Turn, "global:" + tool, at, "opened", [call.Hit]);
            }
        }
    }

    private string? FindTurn(string? uuid)
    {
        // Some subagent attachments precede their parents in the transcript.
        for (var remaining = unresolvedParents.Count; uuid != null && remaining >= 0; remaining--)
        {
            if (turns.TryGetValue(uuid, out var turn))
            {
                return turn;
            }

            if (!unresolvedParents.TryGetValue(uuid, out uuid))
            {
                break;
            }
        }

        return null;
    }

    private static bool Confirmed(bool shell, JsonElement result, JsonElement content)
    {
        if (result.ValueKind == JsonValueKind.Object)
        {
            if (!shell)
            {
                return Str(result, "type") == "text"
                       && Nonempty(Field(Field(result, "file"), "content"));
            }

            return !Flag(result, "interrupted")
                   && Str(result, "backgroundTaskId") == null
                   && !Nonempty(Field(result, "stderr"))
                   && Nonempty(Field(result, "stdout"));
        }

        if (result.ValueKind is not (JsonValueKind.Undefined or JsonValueKind.Null))
        {
            return false;
        }

        return content.ValueKind == JsonValueKind.String
            ? !string.IsNullOrWhiteSpace(content.GetString())
            : content.ValueKind == JsonValueKind.Array
                && content
                    .EnumerateArray()
                    .Any(b =>
                        Str(b, "type") == "text" && !string.IsNullOrWhiteSpace(Str(b, "text"))
                    );
    }

    private void ReadBlob(string hash, string text)
    {
        const string prefix = "UserPromptSubmit hook additional context: ";
        var start = 0;
        while ((start = text.IndexOf(prefix, start, StringComparison.Ordinal)) >= 0)
        {
            var atLineStart = start == 0 || text[start - 1] == '\n';
            start += prefix.Length;
            if (
                atLineStart
                && Block(text[start..]) is { } block
                && !displayed.Contains(block.Fingerprint)
            )
            {
                if (!blobs.TryGetValue(hash, out var list))
                {
                    blobs[hash] = list = [];
                }

                list.Add(block);
            }
        }
    }

    private (string Fingerprint, List<SearchHit> Hits)? Block(string text)
    {
        if (!text.StartsWith("memfind:", StringComparison.Ordinal))
        {
            return null;
        }

        using var reader = new StringReader(text);
        var lines = new StringBuilder(reader.ReadLine());
        while (reader.ReadLine() is { } row && row.StartsWith("  ", StringComparison.Ordinal))
        {
            lines.Append('\n').Append(row);
        }

        var block = lines.ToString();
        var hits = input.Displayed(block);
        return hits.Count == 0
            ? null
            : (Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(block))), hits);
    }

    private static JsonElement Field(JsonElement obj, string key)
    {
        return obj.ValueKind == JsonValueKind.Object && obj.TryGetProperty(key, out var value)
            ? value
            : default;
    }

    private static string? Str(JsonElement obj, string key)
    {
        return Field(obj, key) is { ValueKind: JsonValueKind.String } value
            ? value.GetString()
            : null;
    }

    private static bool Flag(JsonElement obj, string key)
    {
        return Field(obj, key).ValueKind == JsonValueKind.True;
    }

    private static bool Nonempty(JsonElement text)
    {
        return text.ValueKind == JsonValueKind.String && !text.ValueEquals("");
    }
}
