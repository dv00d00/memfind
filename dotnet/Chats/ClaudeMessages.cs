using System.Text.Json;

namespace MemFind.Chats;

internal static class ClaudeMessages
{
    public const int MinChars = 40;
    public const int AssistantMinChars = 200;

    /// <summary>The indexer's keep/skip filter, shared with <c>memfind show</c>.</summary>
    public static bool TryReadKept(ReadOnlySpan<byte> line, bool includeAgents, out TranscriptMessage message)
    {
        return TryReadKept(new Utf8JsonReader(line), includeAgents, out message);
    }

    internal static bool TryReadKept(Utf8JsonReader reader, bool includeAgents, out TranscriptMessage message)
    {
        message = TranscriptMessage.Empty;
        try
        {
            return reader.Read()
                && reader.TokenType == JsonTokenType.StartObject
                && IsUserOrAssistant(reader)
                && TryRead(ref reader, includeAgents, ref message);
        }
        catch (JsonException)
        {
            message = TranscriptMessage.Empty;
            return false;
        }
    }

    private static bool IsUserOrAssistant(Utf8JsonReader reader)
    {
        while (Transcript.ReadProperty(ref reader, out var property))
        {
            if (property.ValueTextEquals("type"u8))
            {
                return reader.TokenType == JsonTokenType.String
                    && (reader.ValueTextEquals("user"u8) || reader.ValueTextEquals("assistant"u8));
            }

            reader.Skip();
        }

        return false;
    }

    private static bool TryRead(ref Utf8JsonReader reader, bool includeAgents, ref TranscriptMessage message)
    {
        List<string>? texts = null;
        while (Transcript.ReadProperty(ref reader, out var property))
        {
            if (reader.TokenType == JsonTokenType.True
                && (property.ValueTextEquals("isMeta"u8) || !includeAgents && property.ValueTextEquals("isSidechain"u8)))
            {
                return false;
            }

            if (reader.TokenType == JsonTokenType.String)
            {
                if (property.ValueTextEquals("timestamp"u8))
                {
                    message.Ts = reader.GetString() ?? "";
                }
                else if (property.ValueTextEquals("cwd"u8))
                {
                    message.Cwd = reader.GetString() ?? "";
                }
                else if (property.ValueTextEquals("uuid"u8))
                {
                    message.Uuid = reader.GetString() ?? "";
                }
                else if (property.ValueTextEquals("sessionId"u8))
                {
                    message.Session = reader.GetString() ?? "";
                }
            }
            else if (reader.TokenType == JsonTokenType.StartObject && property.ValueTextEquals("message"u8))
            {
                ReadMessageObject(ref reader, ref message, ref texts);
            }
            else
            {
                reader.Skip();
            }
        }

        if (texts is null || texts.Count == 0)
        {
            return false;
        }

        if (message.Model == "<synthetic>")
        {
            return false;
        }

        if (message.Role.Length == 0)
        {
            message.Role = "user";
        }

        var text = Clean(string.Join("\n\n", texts));
        if (text.Length < (message.Role == "assistant" ? AssistantMinChars : MinChars))
        {
            return false;
        }

        if (text == "No response requested.")
        {
            return false;
        }

        if (text.StartsWith("<command-name>", StringComparison.Ordinal))
        {
            return false;
        }

        if (text.StartsWith("<local-command-stdout>", StringComparison.Ordinal))
        {
            return false;
        }

        if (text.StartsWith("<local-command-caveat>", StringComparison.Ordinal))
        {
            return false;
        }

        if (text.StartsWith("[Request interrupted", StringComparison.Ordinal))
        {
            return false;
        }

        if (text.StartsWith("<task-notification>", StringComparison.Ordinal))
        {
            return false;
        }

        if (text.StartsWith("[SYSTEM NOTIFICATION", StringComparison.Ordinal))
        {
            return false;
        }

        message.Text = text;
        return true;
    }

    private static void ReadMessageObject(
        ref Utf8JsonReader reader,
        ref TranscriptMessage message,
        ref List<string>? texts
    )
    {
        while (Transcript.ReadProperty(ref reader, out var property))
        {
            if (property.ValueTextEquals("content"u8))
            {
                ReadContent(ref reader, ref texts);
            }
            else if (reader.TokenType == JsonTokenType.String && property.ValueTextEquals("role"u8))
            {
                message.Role = reader.GetString() ?? "";
            }
            else if (reader.TokenType == JsonTokenType.String && property.ValueTextEquals("model"u8))
            {
                message.Model = reader.GetString() ?? "";
            }
            else
            {
                reader.Skip();
            }
        }
    }

    private static void ReadContent(ref Utf8JsonReader reader, ref List<string>? texts)
    {
        if (reader.TokenType == JsonTokenType.String)
        {
            (texts ??= []).Add(reader.GetString() ?? "");
            return;
        }

        if (reader.TokenType != JsonTokenType.StartArray)
        {
            reader.Skip();
            return;
        }

        while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
        {
            if (reader.TokenType == JsonTokenType.StartObject)
            {
                ReadBlock(ref reader, ref texts);
            }
            else
            {
                reader.Skip();
            }
        }
    }

    private static void ReadBlock(ref Utf8JsonReader reader, ref List<string>? texts)
    {
        var isText = false;
        var isToolUse = false;
        var isReport = false;
        Utf8JsonReader text = default;

        while (Transcript.ReadProperty(ref reader, out var property))
        {
            if (property.ValueTextEquals("type"u8))
            {
                isText = reader.TokenType == JsonTokenType.String && reader.ValueTextEquals("text"u8);
                isToolUse = reader.TokenType == JsonTokenType.String && reader.ValueTextEquals("tool_use"u8);
            }
            else if (reader.TokenType == JsonTokenType.String && property.ValueTextEquals("text"u8))
            {
                text = reader;
            }
            else if (reader.TokenType == JsonTokenType.String && property.ValueTextEquals("name"u8))
            {
                isReport = reader.ValueTextEquals("SubagentHandback"u8) || reader.ValueTextEquals("StructuredOutput"u8);
            }
            else if (isToolUse && isReport && reader.TokenType == JsonTokenType.StartObject && property.ValueTextEquals("input"u8))
            {
                ReadReport(ref reader, ref texts);
                continue;
            }

            reader.Skip();
        }

        if (isText && text.TokenType == JsonTokenType.String)
        {
            (texts ??= []).Add(text.GetString() ?? "");
        }
    }

    /// <summary>
    ///     A subagent's report is the input of its last tool call, not a text block: SubagentHandback carries one
    ///     <c>message</c>, StructuredOutput whatever the workflow's schema asked for. Takes every string value. Claude
    ///     Code writes <c>name</c> before <c>input</c>; a block in another order is skipped, like any other tool call.
    /// </summary>
    private static void ReadReport(ref Utf8JsonReader reader, ref List<string>? texts)
    {
        var depth = reader.CurrentDepth;
        while (reader.Read() && reader.CurrentDepth > depth)
        {
            if (
                reader.TokenType == JsonTokenType.String
                && reader.GetString() is { Length: > 0 } value
                && !string.IsNullOrWhiteSpace(value)
            )
            {
                (texts ??= []).Add(value);
            }
        }
    }

    private static string Clean(string text)
    {
        while (true)
        {
            var start = text.IndexOf("<system-reminder>", StringComparison.Ordinal);
            if (start < 0)
            {
                break;
            }

            var end = text.IndexOf("</system-reminder>", start, StringComparison.Ordinal);
            text =
                end < 0
                    ? text[..start]
                    : text[..start] + text[(end + "</system-reminder>".Length)..];
        }

        return text.Trim();
    }
}
