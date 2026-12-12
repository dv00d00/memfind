using System.Buffers;
using System.Diagnostics;
using System.IO.MemoryMappedFiles;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace MemFind;

internal sealed class ChatFileState
{
    [JsonPropertyName("path")]
    public string Path { get; set; } = "";

    [JsonPropertyName("length")]
    public long Length { get; set; }

    [JsonPropertyName("lines")]
    public long Lines { get; set; }

    [JsonPropertyName("lastWriteUtc")]
    public string LastWriteUtc { get; set; } = "";

    [JsonPropertyName("itemsFrom")]
    public long ItemsFrom { get; set; }

    [JsonPropertyName("itemsCount")]
    public int ItemsCount { get; set; }
}

// Search only needs the header. Skip the per-file records in the incremental index.
internal sealed record ChatHeader(
    [property: JsonPropertyName("model")] string Model,
    [property: JsonPropertyName("metaVersion")] int MetaVersion,
    [property: JsonPropertyName("includeAgents")] bool IncludeAgents);

internal sealed class ChatState
{
    [JsonPropertyName("model")]
    public string Model { get; set; } = "";

    [JsonPropertyName("dim")]
    public int Dim { get; set; }

    [JsonPropertyName("metaVersion")]
    public int MetaVersion { get; set; }

    [JsonPropertyName("includeAgents")]
    public bool IncludeAgents { get; set; }

    [JsonPropertyName("sources")]
    public TranscriptSources Sources { get; set; } = TranscriptSources.All;

    [JsonPropertyName("files")]
    public List<ChatFileState> Files { get; set; } = [];
}

internal static class ChatIndex
{
    /// <summary>Layout of chats.meta.jsonl; a lower value in chats.state.json is refused at search time.</summary>
    public const int MetaVersion = 3;

    public static string Dir(string root) => System.IO.Path.Combine(root, ".memfind");

    public static string VecPath(string root, ModelSpec spec) =>
        System.IO.Path.Combine(Dir(root), $"chats{spec.Suffix}.vec");

    public static string MetaPath(string root, ModelSpec spec) =>
        System.IO.Path.Combine(Dir(root), $"chats{spec.Suffix}.meta.jsonl");

    public static string StatePath(string root, ModelSpec spec) =>
        System.IO.Path.Combine(Dir(root), $"chats{spec.Suffix}.state.json");

    public static ChatState LoadState(string root, ModelSpec spec)
    {
        var path = StatePath(root, spec);
        if (!File.Exists(path))
            return new ChatState();
        using var stream = File.OpenRead(path);
        return JsonSerializer.Deserialize(stream, Ctx.Default.ChatState) ?? new ChatState();
    }

    public static ChatHeader? LoadHeader(string root, ModelSpec spec)
    {
        var path = StatePath(root, spec);
        if (!File.Exists(path))
            return null;
        using var stream = File.OpenRead(path);
        return JsonSerializer.Deserialize(stream, Ctx.Default.ChatHeader);
    }

    public static int Build(
        string root,
        bool rebuild,
        bool includeAgents,
        TranscriptSources sources,
        ModelSpec spec,
        bool gpu
    )
    {
        var roots = new List<string>();
        if (sources.HasFlag(TranscriptSources.Claude))
            roots.Add(Paths.ClaudeProjects);
        if (sources.HasFlag(TranscriptSources.Codex))
            roots.Add(Paths.CodexSessions);
        if (!roots.Any(Directory.Exists))
        {
            Console.Error.WriteLine($"transcripts not found: {string.Join(", ", roots)}");
            return 1;
        }

        var dir = Dir(root);
        Directory.CreateDirectory(dir);
        File.WriteAllText(System.IO.Path.Combine(dir, ".gitignore"), "*\n");

        var vectorBytes = spec.Dim * sizeof(float);
        var state = rebuild ? new ChatState() : LoadState(root, spec);

        if (
            state.Files.Count > 0
            && (
                state.Model != spec.Name
                || state.IncludeAgents != includeAgents
                || state.Sources != sources
                || state.MetaVersion != MetaVersion
            )
        )
        {
            Console.Error.WriteLine(
                $"chats index was built with model={state.Model} includeAgents={state.IncludeAgents} "
                    + $"sources={state.Sources} metaVersion={state.MetaVersion} — rebuilding"
            );
            rebuild = true;
            state = new ChatState();
        }

        state.Model = spec.Name;
        state.Dim = spec.Dim;
        state.IncludeAgents = includeAgents;
        state.Sources = sources;
        state.MetaVersion = MetaVersion;

        if (rebuild)
        {
            state.Files.Clear();
            if (File.Exists(VecPath(root, spec)))
                File.Delete(VecPath(root, spec));
            if (File.Exists(MetaPath(root, spec)))
                File.Delete(MetaPath(root, spec));
        }

        var total = Stopwatch.StartNew();
        var files = Chats.Discover(roots, includeAgents);

        var known = new Dictionary<string, ChatFileState>(Paths.Comparer);
        foreach (var record in state.Files)
        {
            if (!known.TryGetValue(record.Path, out var last) || record.Length > last.Length)
                known[record.Path] = record;
        }

        var work =
            new List<(
                string Path,
                string Relative,
                long From,
                long FromLine,
                long Length,
                string LastWrite
            )>();
        var present = new HashSet<string>(Paths.Comparer);
        var dropped = new HashSet<string>(Paths.Comparer);
        var skipped = 0;

        foreach (var path in files)
        {
            var relative = System.IO.Path.GetFullPath(path);
            present.Add(relative);

            var info = new FileInfo(path);
            var lastWrite = info.LastWriteTimeUtc.ToString("o");

            if (known.TryGetValue(relative, out var last))
            {
                if (info.Length == last.Length && lastWrite == last.LastWriteUtc)
                {
                    skipped++;
                    continue;
                }
                if (info.Length > last.Length && !Transcript.IsCompressed(path))
                {
                    work.Add((path, relative, last.Length, last.Lines, info.Length, lastWrite));
                    continue;
                }
                dropped.Add(relative);
            }

            work.Add((path, relative, 0L, 0L, info.Length, lastWrite));
        }

        foreach (var relative in known.Keys)
            if (!present.Contains(relative))
                dropped.Add(relative);

        if (dropped.Count > 0)
        {
            Console.Error.WriteLine($"re-indexing {dropped.Count} changed/removed transcript(s)");
            Compact(root, spec, state, dropped);
        }

        var existing = File.Exists(VecPath(root, spec))
            ? new FileInfo(VecPath(root, spec)).Length / vectorBytes
            : 0;

        using var embedder = work.Count == 0 ? null : Embedder.Load(spec, gpu);

        var parse = Stopwatch.StartNew();
        var results = new ParseResult[work.Count];

        Parallel.For(
            0,
            work.Count,
            new ParallelOptions { MaxDegreeOfParallelism = Embedder.Threads },
            i =>
            {
                var item = work[i];
                results[i] = Chats.ParseFile(
                    item.Path,
                    item.Relative,
                    item.From,
                    item.FromLine,
                    embedder,
                    includeAgents
                );
            }
        );

        parse.Stop();

        long lines = 0;
        var items = new List<ChatItem>(results.Sum(r => r.Items.Count));
        var next = existing;

        for (var i = 0; i < work.Count; i++)
        {
            var result = results[i];
            lines += result.Lines;
            state.Files.Add(new ChatFileState
            {
                Path = work[i].Relative,
                Length = Transcript.IsCompressed(work[i].Path) ? work[i].Length : result.Consumed,
                Lines = work[i].FromLine + result.Lines,
                LastWriteUtc = work[i].LastWrite,
                ItemsFrom = next,
                ItemsCount = result.Items.Count,
            });
            next += result.Items.Count;
            items.AddRange(result.Items);
        }

        var users = items.Count(i => i.Role == "user");
        var assistants = items.Count - users;

        Console.Error.WriteLine(
            $"read {work.Count} file(s) ({skipped} unchanged), {lines} lines, kept {items.Count} items "
                + $"(user {users}, assistant {assistants}) — parse+tokenize {parse.Elapsed.TotalSeconds:F1} s"
        );

        if (items.Count > 0 && embedder is not null)
        {
            var tokens = new int[items.Count][];
            var characters = new int[items.Count];
            for (var i = 0; i < items.Count; i++)
            {
                tokens[i] = items[i].Tokens;
                characters[i] = items[i].Characters;
            }

            var vectors = new float[(long)items.Count * spec.Dim];
            var embed = Stopwatch.StartNew();
            var reportedAt = TimeSpan.Zero;
            long reportedCharacters = 0;
            embedder.EmbedMany(
                tokens,
                vectors,
                (done, chars) =>
                {
                    if (embed.Elapsed - reportedAt < TimeSpan.FromSeconds(10) && done < items.Count)
                        return;
                    var rate = (chars - reportedCharacters) / Math.Max((embed.Elapsed - reportedAt).TotalSeconds, 0.001);
                    reportedAt = embed.Elapsed;
                    reportedCharacters = chars;
                    Console.Error.WriteLine(
                        $"  embedded {done} / {items.Count} in {embed.Elapsed.TotalSeconds:F0} s, "
                            + $"{rate:F0} chars/s (average {chars / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0})"
                    );
                },
                characters
            );
            embed.Stop();

            Console.Error.WriteLine(
                $"embedded {items.Count} items in {embed.Elapsed.TotalSeconds:F1} s "
                    + $"({items.Count / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0} items/s, "
                    + $"{characters.Sum(c => (long)c) / Math.Max(embed.Elapsed.TotalSeconds, 0.001):F0} chars/s, "
                    + $"1 session x {embedder.IntraOpThreads} intra-op threads)"
            );

            AppendVectors(VecPath(root, spec), vectors);
            AppendMeta(MetaPath(root, spec), items, existing);
        }

        using (var stream = File.Create(StatePath(root, spec)))
            JsonSerializer.Serialize(stream, state, Ctx.Default.ChatState);

        total.Stop();
        Console.Error.WriteLine(
            $"chats: {next} items, {state.Files.Count} file record(s), "
                + $"{Size(VecPath(root, spec)) / 1048576} MB vectors, "
                + $"{Size(MetaPath(root, spec)) / 1048576} MB metadata "
                + $"in {total.Elapsed.TotalSeconds:F1} s"
        );

        return 0;
    }

    public static long Size(string path) => File.Exists(path) ? new FileInfo(path).Length : 0;

    private static void AppendVectors(string path, float[] vectors)
    {
        using var stream = new FileStream(
            path,
            FileMode.Append,
            FileAccess.Write,
            FileShare.None,
            1 << 20
        );

        const int slice = 1 << 22;
        for (var from = 0; from < vectors.Length; from += slice)
        {
            var count = Math.Min(slice, vectors.Length - from);
            stream.Write(MemoryMarshal.AsBytes(vectors.AsSpan(from, count)));
        }
    }

    private static void AppendMeta(string path, List<ChatItem> items, long from)
    {
        using var stream = new FileStream(
            path,
            FileMode.Append,
            FileAccess.Write,
            FileShare.None,
            1 << 20
        );
        var buffer = new ArrayBufferWriter<byte>(4096);
        using var writer = new Utf8JsonWriter(
            buffer,
            new JsonWriterOptions { SkipValidation = true }
        );

        for (var i = 0; i < items.Count; i++)
        {
            WriteMeta(writer, from + i, items[i]);
            stream.Write(buffer.WrittenSpan);
            stream.WriteByte((byte)'\n');
            buffer.ResetWrittenCount();
            writer.Reset(buffer);
        }
    }

    private static void WriteMeta(Utf8JsonWriter writer, long index, ChatItem item)
    {
        writer.WriteStartObject();
        writer.WriteNumber("i"u8, index);
        writer.WriteString("file"u8, item.File);
        writer.WriteString("source"u8, item.Source);
        writer.WriteString("session"u8, item.Session);
        writer.WriteString("cwd"u8, item.Cwd);
        writer.WriteString("role"u8, item.Role);
        writer.WriteString("ts"u8, item.Ts);
        writer.WriteNumber("line"u8, item.Line);
        writer.WriteString("uuid"u8, item.Uuid);
        writer.WriteNumber("chunk"u8, item.Chunk);
        writer.WriteString("text"u8, item.Preview);
        writer.WriteEndObject();
        writer.Flush();
    }

    private static void Compact(
        string root,
        ModelSpec spec,
        ChatState state,
        HashSet<string> dropped
    )
    {
        var vectorBytes = spec.Dim * sizeof(float);

        var survivors = state
            .Files.Where(f => !dropped.Contains(f.Path))
            .OrderBy(f => f.ItemsFrom)
            .ToList();

        state.Files = survivors;

        var vec = VecPath(root, spec);
        var meta = MetaPath(root, spec);
        if (!File.Exists(vec))
            return;

        var keep = survivors.Where(f => f.ItemsCount > 0).ToList();

        var vecTmp = vec + ".tmp";
        using (
            var source = new FileStream(
                vec,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                1 << 20
            )
        )
        using (
            var target = new FileStream(
                vecTmp,
                FileMode.Create,
                FileAccess.Write,
                FileShare.None,
                1 << 20
            )
        )
        {
            var buffer = new byte[1 << 20];
            foreach (var record in keep)
            {
                source.Position = record.ItemsFrom * vectorBytes;
                var remaining = (long)record.ItemsCount * vectorBytes;
                while (remaining > 0)
                {
                    var n = source.Read(buffer, 0, (int)Math.Min(buffer.Length, remaining));
                    if (n <= 0)
                        break;
                    target.Write(buffer, 0, n);
                    remaining -= n;
                }
            }
        }

        var ranges = keep.Select(r => (From: r.ItemsFrom, To: r.ItemsFrom + r.ItemsCount)).ToList();

        var metaTmp = meta + ".tmp";
        if (File.Exists(meta))
        {
            using var source = new FileStream(
                meta,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                1 << 20,
                FileOptions.SequentialScan
            );
            using var target = new FileStream(
                metaTmp,
                FileMode.Create,
                FileAccess.Write,
                FileShare.None,
                1 << 20
            );
            using var reader = new StreamReader(source);
            using var writer = new StreamWriter(target);

            long index = 0;
            long written = 0;
            long expected = ranges.Sum(r => r.To - r.From);
            var range = 0;

            string? line;
            while ((line = reader.ReadLine()) is not null)
            {
                while (range < ranges.Count && index >= ranges[range].To)
                    range++;
                if (range >= ranges.Count)
                    break;

                if (index >= ranges[range].From)
                {
                    var comma = line.IndexOf(',');
                    writer.Write("{\"i\":");
                    writer.Write(written);
                    writer.Write(comma < 0 ? "}".AsSpan() : line.AsSpan(comma));
                    writer.Write('\n');
                    written++;
                }

                index++;
            }

            if (written != expected)
                Console.Error.WriteLine(
                    $"warning: metadata had {written} of {expected} expected lines"
                );
        }

        File.Move(vecTmp, vec, overwrite: true);
        if (File.Exists(metaTmp))
            File.Move(metaTmp, meta, overwrite: true);

        long position = 0;
        foreach (var record in survivors)
        {
            record.ItemsFrom = position;
            position += record.ItemsCount;
        }
    }

    private static unsafe List<Row>? Rows(
        string root,
        ModelSpec spec,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders
    )
    {
        var vec = VecPath(root, spec);
        var info = new FileInfo(vec);
        if (!info.Exists || info.Length == 0)
        {
            Console.Error.WriteLine($"no {spec.Key} chat index — run: memfind index --model {spec.Key} --chats-only");
            return null;
        }

        Embedder.Preload(embedders, spec);
        var state = LoadHeader(root, spec);
        if (state?.MetaVersion != MetaVersion)
        {
            Console.Error.WriteLine("chats.meta.jsonl is old — run: memfind index --rebuild");
            return null;
        }

        var loaded = ModelSpec.ByName(state.Model) ?? spec;
        var vectorBytes = loaded.Dim * sizeof(float);

        var q = Embedder.QueryVector(embedders, loaded, query);

        var heap = new TopK(k);

        using (
            var map = MemoryMappedFile.CreateFromFile(
                vec,
                FileMode.Open,
                null,
                0,
                MemoryMappedFileAccess.Read
            )
        )
        using (var view = map.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read))
        {
            var count = (int)(Math.Min(info.Length, view.Capacity) / vectorBytes);
            byte* pointer = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
            try
            {
                for (var i = 0; i < count; i++)
                {
                    var row = new ReadOnlySpan<float>(
                        pointer + (long)i * vectorBytes,
                        loaded.Dim
                    );
                    heap.Add(TensorPrimitives.Dot(q.AsSpan(), row), i);
                }
            }
            finally
            {
                view.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }

        var hits = heap.Sorted();
        var meta = ReadMeta(MetaPath(root, spec), hits.Select(h => h.Index).ToHashSet());

        var rows = new List<Row>(hits.Count);
        foreach (var (score, index) in hits)
        {
            if (!meta.TryGetValue(index, out var line))
                continue;

            using var document = JsonDocument.Parse(line);
            var element = document.RootElement;
            rows.Add(
                MakeRow(
                    Get(element, "source"),
                    score,
                    Get(element, "file"),
                    GetNumber(element, "line"),
                    Get(element, "uuid"),
                    (int)GetNumber(element, "chunk"),
                    Get(element, "session"),
                    Get(element, "cwd"),
                    Get(element, "role"),
                    Get(element, "ts"),
                    Get(element, "text")
                )
            );
        }

        return rows;
    }

    internal static Row MakeRow(string source, float score, string file, long line, string uuid, int chunk,
        string session, string cwd, string role, string ts, string text)
    {
        var time = DateTimeOffset.TryParse(ts, out var parsed)
            ? parsed.ToLocalTime().ToString("yyyy-MM-dd HH:mm")
            : ts;
        return new Row(source, score, file, line, uuid, chunk, session, cwd, role, ts,
            System.IO.Path.GetFileName(cwd), session.Length >= 8 ? session[..8] : session, time, text);
    }

    public static int Search(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        bool json,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        Stream stdout,
        bool lexical = false
    )
    {
        var hits = Hits(root, specs, query, k, embedders, lexical);
        if (hits is null)
            return 1;

        if (json)
        {
            foreach (var result in hits)
            {
                JsonSerializer.Serialize(stdout, ToHit(result), Ctx.Default.ChatHit);
                stdout.WriteByte((byte)'\n');
            }

            return 0;
        }

        Print(hits);
        return 0;
    }

    internal static ChatHit ToHit((Row Row, float Score, List<Index.Leg>? Legs) result)
    {
        var (row, score, legs) = result;
        return new ChatHit(row.Source, Math.Round(score, 4), row.Path, row.Line, row.Uuid, row.Chunk,
            row.Session, row.Cwd, row.Role, row.Ts, row.Text, HitLeg.From(legs));
    }

    /// <summary>
    /// The top k chat items: one model's cosines, or the RRF fusion of each leg's top 3k (with legs). With
    /// <paramref name="lexical"/> the BM25 ranking of the full text is one more leg, weighted by Index.LexicalWeight.
    /// </summary>
    public static List<(Row Row, float Score, List<Index.Leg>? Legs)>? Hits(
        string root,
        ModelSpec[] specs,
        string query,
        int k,
        Dictionary<ModelSpec, Task<Embedder>> embedders,
        bool lexical = false
    )
    {
        var text = lexical ? TextIndex.ChatRows(root, query, 3 * k) : [];
        if (specs.Length == 1 && text.Count == 0)
            return Rows(root, specs[0], query, k, embedders)
                ?.Select(r => (r, r.Score, (List<Index.Leg>?)null)).ToList();

        var fused = new Dictionary<
            (string Path, long Line, int Chunk),
            (Row Row, float Score, List<Index.Leg> Legs)
        >();
        var legs = 0;

        foreach (var spec in specs)
        {
            var rows = Rows(root, spec, query, 3 * k, embedders);
            if (rows is null)
                continue;
            legs++;

            for (var rank = 1; rank <= rows.Count; rank++)
            {
                var row = rows[rank - 1];
                var key = (row.Path, row.Line, row.Chunk);
                if (!fused.TryGetValue(key, out var entry))
                    entry = (row, 0f, []);
                entry.Legs.Add(new Index.Leg(spec.Key, row.Score, rank));
                fused[key] = (entry.Row, entry.Score + 1f / (Index.RrfK + rank), entry.Legs);
            }
        }

        if (legs == 0)
            return null;

        for (var rank = 1; rank <= text.Count; rank++)
        {
            var row = text[rank - 1];
            var key = (row.Path, row.Line, row.Chunk);
            if (!fused.TryGetValue(key, out var entry))
                entry = (row, 0f, []);
            entry.Legs.Add(new Index.Leg("fts", row.Score, rank));
            fused[key] = (entry.Row, entry.Score + Index.LexicalWeight / (Index.RrfK + rank), entry.Legs);
        }

        return fused
            .Values.OrderByDescending(h => h.Score)
            .ThenBy(h => h.Row.Path, StringComparer.Ordinal)
            .ThenBy(h => h.Row.Line)
            .Take(k)
            .Select(h => (h.Row, h.Score, (List<Index.Leg>?)h.Legs))
            .ToList();
    }

    private static void Print(List<(Row Row, float Score, List<Index.Leg>? Legs)> hits)
    {
        var roleWidth = hits.Count == 0 ? 0 : hits.Max(h => h.Row.Role.Length);
        var slugWidth = hits.Count == 0 ? 0 : hits.Max(h => h.Row.Slug.Length);

        foreach (var (row, score, legs) in hits)
        {
            Console.WriteLine(
                $"{score:F3}  {row.Source,-6}  {row.Time}  {row.Role.PadRight(roleWidth)}   {row.Slug.PadRight(slugWidth)}   {row.ShortSession}"
                    + (legs is null ? "" : $"   [{Index.Describe(legs)}]")
            );
            Console.WriteLine($"       {row.Path}:{row.Line}");
            Console.WriteLine($"       {Truncate(row.Text, 160)}");
        }
    }

    internal readonly record struct Row(
        string Source,
        float Score,
        string Path,
        long Line,
        string Uuid,
        int Chunk,
        string Session,
        string Cwd,
        string Role,
        string Ts,
        string Slug,
        string ShortSession,
        string Time,
        string Text
    );

    private static string Get(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) ? value.GetString() ?? "" : "";

    private static long GetNumber(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number
            ? value.GetInt64()
            : 0;

    private static string Truncate(string s, int max)
    {
        s = s.Replace('\n', ' ').Replace('\r', ' ').Replace('\t', ' ').Trim();
        while (s.Contains("  ", StringComparison.Ordinal))
            s = s.Replace("  ", " ", StringComparison.Ordinal);
        return s.Length <= max ? s : s[..max] + "...";
    }

    private static Dictionary<int, byte[]> ReadMeta(string path, HashSet<int> wanted)
    {
        var found = new Dictionary<int, byte[]>(wanted.Count);
        if (!File.Exists(path) || wanted.Count == 0)
            return found;

        // The file is UTF-8 JSONL in vector order. Skip unselected rows without decoding them.
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1, FileOptions.SequentialScan);
        var buffer = new byte[64 * 1024];
        var line = new ArrayBufferWriter<byte>();
        var index = 0;
        int read;
        while ((read = stream.Read(buffer)) > 0)
        {
            var rest = buffer.AsSpan(0, read);
            while (!rest.IsEmpty)
            {
                var end = rest.IndexOf((byte)'\n');
                if (wanted.Contains(index))
                {
                    line.Write(end < 0 ? rest : rest[..end]);
                    if (end >= 0)
                    {
                        found[index] = line.WrittenSpan.ToArray();
                        if (found.Count == wanted.Count)
                            return found;
                        line.ResetWrittenCount();
                    }
                }
                if (end < 0)
                    break;
                index++;
                rest = rest[(end + 1)..];
            }
        }
        if (line.WrittenCount > 0)
            found[index] = line.WrittenSpan.ToArray();
        return found;
    }

    private struct TopK(int k)
    {
        private readonly float[] _scores = new float[k];
        private readonly int[] _indices = new int[k];
        private int _count = 0;

        public void Add(float score, int index)
        {
            if (_count < _scores.Length)
            {
                _scores[_count] = score;
                _indices[_count] = index;
                _count++;
                if (_count == _scores.Length)
                    Heapify();
                return;
            }

            if (score <= _scores[0])
                return;
            _scores[0] = score;
            _indices[0] = index;
            SiftDown(0);
        }

        private void Heapify()
        {
            for (var i = _count / 2 - 1; i >= 0; i--)
                SiftDown(i);
        }

        private void SiftDown(int i)
        {
            while (true)
            {
                var smallest = i;
                var left = 2 * i + 1;
                var right = left + 1;

                if (left < _count && _scores[left] < _scores[smallest])
                    smallest = left;
                if (right < _count && _scores[right] < _scores[smallest])
                    smallest = right;
                if (smallest == i)
                    return;

                (_scores[i], _scores[smallest]) = (_scores[smallest], _scores[i]);
                (_indices[i], _indices[smallest]) = (_indices[smallest], _indices[i]);
                i = smallest;
            }
        }

        public List<(float Score, int Index)> Sorted()
        {
            var hits = new List<(float, int)>(_count);
            for (var i = 0; i < _count; i++)
                hits.Add((_scores[i], _indices[i]));
            hits.Sort((a, b) => b.Item1.CompareTo(a.Item1));
            return hits;
        }
    }
}
