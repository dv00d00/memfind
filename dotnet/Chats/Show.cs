using System.Text.Json;
using System.Text.Json.Serialization;

namespace MemFind.Chats;

/// <summary>Prints the message a hit's <c>path:line</c> anchor points at, with its neighbours.</summary>
internal static class Show
{
    public static int Run(
        string path,
        long anchor,
        int context,
        bool json,
        bool includeAgents,
        Stream stdout
    )
    {
        if (!File.Exists(path))
        {
            Console.Error.WriteLine($"no such transcript: {path}");
            return 1;
        }

        var before = new Queue<Shown>();
        var shown = new List<Shown>();
        var (found, bad) = Scan(path, includeAgents, anchor, context, before, shown);

        if (bad)
        {
            Console.Error.WriteLine(
                $"line {anchor} of {path} is not an indexed user/assistant message"
            );
            return 1;
        }

        if (!found)
        {
            Console.Error.WriteLine($"no line {anchor} in {path}");
            return 1;
        }

        var messages = new List<Shown>(before);
        messages.AddRange(shown);

        if (json)
        {
            foreach (var message in messages)
            {
                JsonSerializer.Serialize(stdout, message, Ctx.Default.Shown);
                stdout.WriteByte((byte)'\n');
            }

            return 0;
        }

        for (var i = 0; i < messages.Count; i++)
        {
            if (i > 0)
            {
                Console.WriteLine();
            }

            var message = messages[i];
            var time = DateTimeOffset.TryParse(message.Ts, out var parsed)
                ? parsed.ToLocalTime().ToString("yyyy-MM-dd HH:mm")
                : message.Ts;
            Console.WriteLine(
                $"{(message.Anchor ? ">>>" : "---")} {message.Role}  {time}  line {message.Line}"
            );
            Console.WriteLine(message.Text);
        }

        return 0;
    }

    private static (bool Found, bool Bad) Scan(
        string path,
        bool includeAgents,
        long anchor,
        int context,
        Queue<Shown> before,
        List<Shown> shown
    )
    {
        using var stream = TranscriptFiles.Open(path);
        var transcript = Transcript.Inspect(path);
        var found = false;
        var bad = false;
        Jsonl.Read(
            stream,
            (line, number) =>
            {
                var isAnchor = number == anchor;
                if (line.IsEmpty || !transcript.TryRead(line, number, includeAgents, out var message))
                {
                    bad = isAnchor;
                    return !bad;
                }

                var item = new Shown(message.Role, message.Ts, number, message.Uuid, isAnchor, message.Text);
                found |= isAnchor;
                if (found)
                {
                    shown.Add(item);
                    return shown.Count <= context;
                }

                before.Enqueue(item);
                if (before.Count > context)
                {
                    before.Dequeue();
                }

                return true;
            }
        );

        return (found, bad);
    }

    internal sealed record Shown(
        [property: JsonPropertyName("role")] string Role,
        [property: JsonPropertyName("ts")] string Ts,
        [property: JsonPropertyName("line")] long Line,
        [property: JsonPropertyName("uuid")] string Uuid,
        [property: JsonPropertyName("anchor")] bool Anchor,
        [property: JsonPropertyName("text")] string Text
    );
}
