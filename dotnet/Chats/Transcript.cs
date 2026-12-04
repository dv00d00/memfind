using System.Buffers;
using System.Text.Json;

namespace MemFind.Chats;

/// <summary>Session metadata and the canonical message reader, shared by indexing and show.</summary>
internal sealed record Transcript(bool Codex, bool Agent, string Session, string Cwd)
{
    public string Source =>
        Codex
            ? Agent
                ? "codex-agent"
                : "codex"
            : Agent
                ? "agent"
                : "chat";

    public static Transcript Inspect(string path)
    {
        var agent = path.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
            .Any(part => part.Equals("subagents", StringComparison.OrdinalIgnoreCase));
        using var stream = TranscriptFiles.Open(path);
        var transcript = new Transcript(false, agent, "", "");
        Jsonl.ReadHeader(stream, 3 * 65536 + 4, line => transcript = InspectHeader(line, agent));
        return transcript;
    }

    private static Transcript InspectHeader(ReadOnlySequence<byte> line, bool agent)
    {
        var reader = new SequenceReader<byte>(line);
        reader.IsNext("﻿"u8, advancePast: true);
        try
        {
            using var document = JsonDocument.Parse(reader.UnreadSequence);
            var root = document.RootElement;
            if (
                Get(root, "type") == "session_meta"
                && root.TryGetProperty("payload", out var payload)
                && payload.ValueKind == JsonValueKind.Object
            )
            {
                agent |=
                    payload.TryGetProperty("source", out var source)
                    && (
                        (
                            source.ValueKind == JsonValueKind.Object
                            && source.TryGetProperty("subagent", out _)
                        )
                        || (
                            source.ValueKind == JsonValueKind.String
                            && source.GetString() == "subagent"
                        )
                    );
                return new Transcript(true, agent, Get(payload, "id"), Get(payload, "cwd"));
            }
        }
        catch (JsonException) { }

        return new Transcript(false, agent, "", "");
    }

    public bool TryRead(
        ReadOnlySequence<byte> line,
        long number,
        bool includeAgents,
        out TranscriptMessage message
    )
    {
        message = TranscriptMessage.Empty;
        if (Agent && !includeAgents)
        {
            return false;
        }

        var reader = line.IsSingleSegment ? new Utf8JsonReader(line.FirstSpan) : new Utf8JsonReader(line);
        if (!Codex)
        {
            return ClaudeMessages.TryReadKept(reader, includeAgents, out message);
        }

        try
        {
            return TryReadCodex(ref reader, number, ref message);
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private bool TryReadCodex(ref Utf8JsonReader reader, long number, ref TranscriptMessage message)
    {
        if (!reader.Read() || reader.TokenType != JsonTokenType.StartObject)
        {
            return false;
        }

        var response = false;
        Utf8JsonReader payload = default;
        Utf8JsonReader timestamp = default;
        while (ReadProperty(ref reader, out var property))
        {
            if (property.ValueTextEquals("type"u8))
            {
                response = StringEquals(reader, "response_item"u8);
            }
            else if (property.ValueTextEquals("payload"u8))
            {
                payload = reader;
            }
            else if (property.ValueTextEquals("timestamp"u8))
            {
                timestamp = reader;
            }

            reader.Skip();
        }

        if (!response || payload.TokenType != JsonTokenType.StartObject)
        {
            return false;
        }

        var authored = false;
        Utf8JsonReader role = default;
        Utf8JsonReader content = default;
        Utf8JsonReader id = default;
        while (ReadProperty(ref payload, out var property))
        {
            if (property.ValueTextEquals("type"u8))
            {
                authored = StringEquals(payload, "message"u8);
            }
            else if (property.ValueTextEquals("role"u8))
            {
                role = payload;
            }
            else if (property.ValueTextEquals("content"u8))
            {
                content = payload;
            }
            else if (property.ValueTextEquals("id"u8))
            {
                id = payload;
            }

            payload.Skip();
        }

        if (!authored || content.TokenType != JsonTokenType.StartArray)
        {
            return false;
        }

        var roleName = GetString(role);
        if (roleName is not ("user" or "assistant"))
        {
            return false;
        }

        var body = ReadCodexContent(ref content);
        if (body.Length == 0 || ImportedToolRecord(body))
        {
            return false;
        }

        message = new TranscriptMessage
        {
            Role = roleName,
            Text = body,
            Ts = GetString(timestamp),
            Session = Session,
            Cwd = Cwd,
            Uuid = GetString(id) is { Length: > 0 } uuid ? uuid : $"{Session}:{number}",
            Model = "",
        };
        return true;
    }

    private static string ReadCodexContent(ref Utf8JsonReader reader)
    {
        var texts = new List<string>();
        while (reader.Read() && reader.TokenType != JsonTokenType.EndArray)
        {
            if (reader.TokenType != JsonTokenType.StartObject)
            {
                reader.Skip();
                continue;
            }

            var authored = false;
            Utf8JsonReader text = default;
            while (ReadProperty(ref reader, out var property))
            {
                if (property.ValueTextEquals("type"u8))
                {
                    authored = StringEquals(reader, "input_text"u8) || StringEquals(reader, "output_text"u8);
                }
                else if (property.ValueTextEquals("text"u8))
                {
                    text = reader;
                }

                reader.Skip();
            }

            if (authored && GetString(text) is { Length: > 0 } value)
            {
                texts.Add(value);
            }
        }

        return string.Join("\n\n", texts).Trim();
    }

    internal static bool ReadProperty(ref Utf8JsonReader reader, out Utf8JsonReader property)
    {
        if (!reader.Read() || reader.TokenType != JsonTokenType.PropertyName)
        {
            property = default;
            return false;
        }

        property = reader;
        return reader.Read();
    }

    private static bool StringEquals(Utf8JsonReader reader, ReadOnlySpan<byte> value)
    {
        return reader.TokenType == JsonTokenType.String && reader.ValueTextEquals(value);
    }

    private static string GetString(Utf8JsonReader reader)
    {
        return reader.TokenType == JsonTokenType.String ? reader.GetString() ?? "" : "";
    }

    /// <summary>
    ///     A tool call or tool result of a Claude session imported into Codex. The import writes each one as an assistant
    ///     message, but nobody said it. A subagent's report arrives as a user message and is kept.
    /// </summary>
    internal static bool ImportedToolRecord(string body)
    {
        return body.StartsWith("[external_agent_tool_call", StringComparison.Ordinal)
            || body.StartsWith("[external_agent_tool_result", StringComparison.Ordinal);
    }

    private static string Get(JsonElement element, string name)
    {
        return
            element.ValueKind == JsonValueKind.Object
            && element.TryGetProperty(name, out var value)
            && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? ""
            : "";
    }
}
