using System.Text.Json.Serialization;
using MemFind.Chats;
using MemFind.Documents;
using MemFind.Memories;

namespace MemFind;

[JsonSourceGenerationOptions(WriteIndented = false)]
[JsonSerializable(typeof(IndexFile))]
[JsonSerializable(typeof(ChatState))]
[JsonSerializable(typeof(MemoryHit))]
[JsonSerializable(typeof(ChatHit))]
[JsonSerializable(typeof(Show.Shown))]
[JsonSerializable(typeof(DocHit))]
[JsonSerializable(typeof(CollectionInfo))]
[JsonSerializable(typeof(ShownPassage))]
internal sealed partial class Ctx : JsonSerializerContext;
