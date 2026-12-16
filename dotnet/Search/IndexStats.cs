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
        var database = new FileInfo(SearchDatabase.PathFor(store));
        var databaseBytes = database.Exists ? database.Length : 0;

        if (json)
        {
            using var writer = new Utf8JsonWriter(stdout);
            writer.WriteStartObject();
            writer.WriteString("store"u8, store);
            writer.WriteNumber("memories"u8, main.Memories);
            writer.WriteNumber("memoryBytes"u8, main.MemoryBytes);
            writer.WriteString("memoryModel"u8, main.MemoryModel);
            writer.WriteNumber("chatItems"u8, main.ChatItems);
            writer.WriteNumber("transcripts"u8, main.Transcripts);
            writer.WriteString("chatModel"u8, main.ChatModel);
            writer.WriteBoolean("includeAgents"u8, main.IncludeAgents);
            writer.WriteNumber("metaVersion"u8, SearchDatabase.SchemaVersion);
            writer.WriteNumber("vecBytes"u8, main.VecSize);
            writer.WriteNumber("metaBytes"u8, 0);
            writer.WriteNumber("stateBytes"u8, 0);
            writer.WriteNumber("threads"u8, Embedder.Threads);
            writer.WriteNumber("batch"u8, Embedder.BatchSize);
            writer.WriteNumber("cores"u8, Environment.ProcessorCount);
            writer.WriteStartArray("models"u8);
            foreach (var c in counts)
            {
                if (c.Spec != main.Spec && c.Memories == 0 && c.ChatItems == 0)
                {
                    continue;
                }

                writer.WriteStartObject();
                writer.WriteString("key"u8, c.Spec.Key);
                writer.WriteNumber("memories"u8, c.Memories);
                writer.WriteNumber("memoryBytes"u8, c.MemoryBytes);
                writer.WriteString("memoryModel"u8, c.MemoryModel);
                writer.WriteNumber("chatItems"u8, c.ChatItems);
                writer.WriteNumber("transcripts"u8, c.Transcripts);
                writer.WriteString("chatModel"u8, c.ChatModel);
                writer.WriteNumber("vecBytes"u8, c.VecSize);
                writer.WriteEndObject();
            }

            writer.WriteEndArray();
            writer.WriteNumber("dbBytes"u8, databaseBytes);
            writer.WriteStartArray("collections"u8);
            foreach (var c in DocIndex.Collections(store, null))
            {
                JsonSerializer.Serialize(writer, c, Ctx.Default.CollectionInfo);
            }

            writer.WriteEndArray();
            writer.WriteEndObject();
            writer.Flush();
            stdout.WriteByte((byte)'\n');
            return 0;
        }

        Console.WriteLine($"store          {store}");
        Console.WriteLine($"memories       {main.Memories} items, {main.MemoryBytes / 1024} KB, model {main.MemoryModel}");
        Console.WriteLine(
            $"chats          {main.ChatItems} items from {main.Transcripts} transcripts, model {(main.ChatModel.Length == 0 ? "(none)" : main.ChatModel)}, meta v{SearchDatabase.SchemaVersion}"
        );
        Console.WriteLine($"               agents {(main.IncludeAgents ? "included" : "skipped")}");
        Console.WriteLine($"chat vectors   {main.VecSize / 1048576} MB");

        foreach (var c in counts)
        {
            if (c.Spec == main.Spec || (c.Memories == 0 && c.ChatItems == 0))
            {
                continue;
            }

            Console.WriteLine($"{"memories." + c.Spec.Key, -14} {c.Memories} items, {c.MemoryBytes / 1024} KB, model {c.MemoryModel}");
            Console.WriteLine($"{"chats." + c.Spec.Key, -14} {c.ChatItems} items from {c.Transcripts} transcripts, {c.VecSize / 1048576} MB vectors");
        }

        Console.WriteLine($"memfind.db     {databaseBytes / 1048576} MB (full text, passages and vectors)");
        foreach (var c in DocIndex.Collections(store, null))
        {
            Console.WriteLine(
                $"{"docs." + c.Name, -14} {c.Files} files, {c.Passages} passages, models {(c.Models.Count == 0 ? "(none)" : string.Join(',', c.Models))}, {c.Root}"
            );
        }

        Console.WriteLine($"threads        {Embedder.Threads} intra-op, {Embedder.Threads} parse, 1 session, batch {Embedder.BatchSize} ({Environment.ProcessorCount} cores)");
        return 0;
    }

    private static Counts Count(string store, ModelSpec spec)
    {
        var (memories, model, bytes) = Index.Stats(store, spec);
        var (chatItems, vecBytes, transcripts, chatModel, includeAgents) = ChatIndex.Stats(store, spec);
        return new Counts(spec, bytes, memories, model, chatModel, includeAgents, vecBytes, chatItems, transcripts);
    }

    private sealed record Counts(
        ModelSpec Spec,
        long MemoryBytes,
        int Memories,
        string MemoryModel,
        string ChatModel,
        bool IncludeAgents,
        long VecSize,
        long ChatItems,
        long Transcripts
    );
}
