using System.Text.Json;
using MemFind.Chats;
using MemFind.Documents;
using Index = MemFind.Memories.Index;

namespace MemFind.Search;

internal static class IndexStats
{
    public static int Run(string store, bool json, Stream stdout)
    {
        var counts = ModelSpec.All.Select(spec => Count(store, spec)).ToList();
        var main = counts[0];

        if (json)
        {
            using var writer = new Utf8JsonWriter(stdout);
            writer.WriteStartObject();
            writer.WriteString("store"u8, store);
            writer.WriteNumber("memories"u8, main.Memories);
            writer.WriteNumber("memoryBytes"u8, ChatIndex.Size(main.IndexPath));
            writer.WriteString("memoryModel"u8, main.MemoryModel);
            writer.WriteNumber("chatItems"u8, main.ChatItems);
            writer.WriteNumber("transcripts"u8, main.Transcripts);
            writer.WriteString("chatModel"u8, main.State.Model);
            writer.WriteBoolean("includeAgents"u8, main.State.IncludeAgents);
            writer.WriteNumber("metaVersion"u8, main.State.MetaVersion);
            writer.WriteNumber("vecBytes"u8, main.VecSize);
            writer.WriteNumber("metaBytes"u8, ChatIndex.Size(ChatIndex.MetaPath(store, main.Spec)));
            writer.WriteNumber(
                "stateBytes"u8,
                ChatIndex.Size(ChatIndex.StatePath(store, main.Spec))
            );
            writer.WriteNumber("threads"u8, Embedder.Threads);
            writer.WriteNumber("batch"u8, Embedder.BatchSize);
            writer.WriteNumber("cores"u8, Environment.ProcessorCount);
            writer.WriteStartArray("models"u8);
            foreach (var c in counts)
            {
                if (c.Spec != main.Spec && c.Memories == 0 && c.ChatItems == 0)
                    continue;
                writer.WriteStartObject();
                writer.WriteString("key"u8, c.Spec.Key);
                writer.WriteNumber("memories"u8, c.Memories);
                writer.WriteNumber("memoryBytes"u8, ChatIndex.Size(c.IndexPath));
                writer.WriteString("memoryModel"u8, c.MemoryModel);
                writer.WriteNumber("chatItems"u8, c.ChatItems);
                writer.WriteNumber("transcripts"u8, c.Transcripts);
                writer.WriteString("chatModel"u8, c.State.Model);
                writer.WriteNumber("vecBytes"u8, c.VecSize);
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
            writer.WriteNumber("dbBytes"u8, ChatIndex.Size(SearchDatabase.PathFor(store)));
            writer.WriteStartArray("collections"u8);
            foreach (var c in DocIndex.Collections(store, null))
                JsonSerializer.Serialize(writer, c, Ctx.Default.CollectionInfo);
            writer.WriteEndArray();
            writer.WriteEndObject();
            writer.Flush();
            stdout.WriteByte((byte)'\n');
            return 0;
        }

        Console.WriteLine($"store          {store}");
        Console.WriteLine(
            $"memories       {main.Memories} items, {ChatIndex.Size(main.IndexPath) / 1024} KB, model {main.MemoryModel}"
        );
        Console.WriteLine(
            $"chats          {main.ChatItems} items from {main.Transcripts} transcripts, model {(main.State.Model.Length == 0 ? "(none)" : main.State.Model)}, meta v{main.State.MetaVersion}"
        );
        Console.WriteLine(
            $"               agents {(main.State.IncludeAgents ? "included" : "skipped")}"
        );
        Console.WriteLine($"chats.vec      {main.VecSize / 1048576} MB");
        Console.WriteLine(
            $"chats.meta     {ChatIndex.Size(ChatIndex.MetaPath(store, main.Spec)) / 1048576} MB"
        );
        Console.WriteLine(
            $"chats.state    {ChatIndex.Size(ChatIndex.StatePath(store, main.Spec)) / 1024} KB"
        );

        foreach (var c in counts)
        {
            if (c.Spec == main.Spec || (c.Memories == 0 && c.ChatItems == 0))
                continue;
            Console.WriteLine(
                $"{("memories." + c.Spec.Key).PadRight(14)} {c.Memories} items, {ChatIndex.Size(c.IndexPath) / 1024} KB, model {c.MemoryModel}"
            );
            Console.WriteLine(
                $"{("chats." + c.Spec.Key).PadRight(14)} {c.ChatItems} items from {c.Transcripts} transcripts, {c.VecSize / 1048576} MB vectors"
            );
        }

        Console.WriteLine(
            $"memfind.db     {ChatIndex.Size(SearchDatabase.PathFor(store)) / 1048576} MB (full text; document passages and vectors)"
        );
        foreach (var c in DocIndex.Collections(store, null))
            Console.WriteLine(
                $"{("docs." + c.Name).PadRight(14)} {c.Files} files, {c.Passages} passages, models {(c.Models.Count == 0 ? "(none)" : string.Join(',', c.Models))}, {c.Root}"
            );
        Console.WriteLine(
            $"threads        {Embedder.Threads} intra-op, {Embedder.Threads} parse, 1 session, batch {Embedder.BatchSize} ({Environment.ProcessorCount} cores)"
        );
        return 0;
    }

    private static Counts Count(string store, ModelSpec spec)
    {
        var indexPath = Index.PathFor(store, spec);
        var memories = 0;
        var memoryModel = "(none)";

        if (File.Exists(indexPath))
        {
            using var document = JsonDocument.Parse(File.ReadAllText(indexPath));
            if (document.RootElement.TryGetProperty("items", out var items))
                memories = items.GetArrayLength();
            if (document.RootElement.TryGetProperty("model", out var model))
                memoryModel = model.GetString() ?? "";
        }

        var state = ChatIndex.LoadState(store, spec);
        var vecSize = ChatIndex.Size(ChatIndex.VecPath(store, spec));
        var dim = state.Dim > 0 ? state.Dim : spec.Dim;
        var tracked = state
            .Files.Select(f => f.Path)
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .Count();

        return new Counts(
            spec,
            indexPath,
            memories,
            memoryModel,
            state,
            vecSize,
            vecSize / (dim * sizeof(float)),
            tracked
        );
    }

    private sealed record Counts(
        ModelSpec Spec,
        string IndexPath,
        int Memories,
        string MemoryModel,
        ChatState State,
        long VecSize,
        long ChatItems,
        int Transcripts
    );
}
