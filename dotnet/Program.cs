using System.Globalization;
using MemFind;

var store = Store.DefaultRoot;
var k = 5;
var words = new List<string>();

var chatsOnly = false;
var memoryOnly = false;
var rebuild = false;
var includeAgents = true;
var sources = TranscriptSources.All;
var gpu = false;
string? model = null;
var chats = false;
var json = false;
var context = 3;
var recency = new RecencyOptions();
var budgetMs = 7000;
var idleMinutes = 30;
var docs = false;
string? collection = null;
var lexical = true;
var hookFts = false;

for (var i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--help" or "-h" or "/?":
            Usage();
            return 0;

        case "--store":
            if (i + 1 >= args.Length)
            {
                Console.Error.WriteLine("--store needs a path");
                return 2;
            }
            store = Paths.Expand(args[++i]);
            break;

        case "--claude-projects" or "--codex-sessions" or "--codex-memories":
            var flag = args[i];
            if (i + 1 >= args.Length)
            {
                Console.Error.WriteLine($"{flag} needs a path");
                return 2;
            }
            var path = Paths.Expand(args[++i]);
            if (flag == "--claude-projects")
            {
                Paths.ClaudeProjects = path;
            }
            else if (flag == "--codex-sessions")
            {
                Paths.CodexSessions = path;
            }
            else
            {
                Paths.CodexMemories = path;
            }
            break;

        case "-k":
            if (i + 1 >= args.Length || !int.TryParse(args[++i], out k) || k < 1)
            {
                Console.Error.WriteLine("-k needs a positive integer");
                return 2;
            }
            break;

        case "--chats-only":
            chatsOnly = true;
            break;

        case "--memory-only" or "--memories":
            memoryOnly = true;
            break;

        case "--rebuild":
            rebuild = true;
            break;

        case "--include-agents":
            break;

        case "--no-agents":
            includeAgents = false;
            break;

        case "--sources":
            sources = 0;
            foreach (var source in i + 1 < args.Length ? args[++i].Split(',') : Array.Empty<string>())
            {
                if (source.Trim().Equals("claude", StringComparison.OrdinalIgnoreCase))
                    sources |= TranscriptSources.Claude;
                else if (source.Trim().Equals("codex", StringComparison.OrdinalIgnoreCase))
                    sources |= TranscriptSources.Codex;
                else
                {
                    Console.Error.WriteLine($"--sources needs a comma-separated list of claude, codex (got '{source}')");
                    return 2;
                }
            }
            if (sources == 0)
            {
                Console.Error.WriteLine("--sources needs a comma-separated list of claude, codex");
                return 2;
            }
            break;

        case "--gpu":
            gpu = true;
            break;

        case "--offline":
            Embedder.AllowDownloads = false;
            break;

        case "--model":
            if (i + 1 >= args.Length)
            {
                Console.Error.WriteLine($"--model needs one of {ModelSpec.Keys}, or a comma list");
                return 2;
            }
            model = args[++i];
            break;

        case "--recency-boost":
            if (i + 1 >= args.Length
                || !double.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out var boost)
                || !double.IsFinite(boost) || boost < 0)
            {
                Console.Error.WriteLine("--recency-boost needs a non-negative number");
                return 2;
            }
            recency = recency with { Boost = boost };
            break;

        case "--recency-half-life":
            if (i + 1 >= args.Length
                || !double.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out var halfLife)
                || !double.IsFinite(halfLife) || halfLife <= 0)
            {
                Console.Error.WriteLine("--recency-half-life needs a positive number of days");
                return 2;
            }
            recency = recency with { HalfLifeDays = halfLife };
            break;

        case "--budget-ms":
            if (i + 1 >= args.Length || !int.TryParse(args[++i], out budgetMs) || budgetMs < 1)
            {
                Console.Error.WriteLine("--budget-ms needs a positive integer");
                return 2;
            }
            break;

        case "--idle-minutes":
            if (i + 1 >= args.Length || !int.TryParse(args[++i], out idleMinutes) || idleMinutes < 1)
            {
                Console.Error.WriteLine("--idle-minutes needs a positive integer");
                return 2;
            }
            break;

        case "--threads":
            if (i + 1 >= args.Length || !int.TryParse(args[++i], out var threads) || threads < 1)
            {
                Console.Error.WriteLine("--threads needs a positive integer");
                return 2;
            }
            Embedder.Threads = threads;
            break;

        case "-c":
            if (i + 1 >= args.Length || !int.TryParse(args[++i], out context) || context < 0)
            {
                Console.Error.WriteLine("-c needs a non-negative integer");
                return 2;
            }
            break;

        case "--json":
            json = true;
            break;

        case "--chats":
            chats = true;
            break;

        case "--all":
            break;

        case "--docs":
            docs = true;
            break;

        case "--collection":
            if (i + 1 >= args.Length)
            {
                Console.Error.WriteLine("--collection needs a name");
                return 2;
            }
            collection = args[++i];
            docs = true;
            break;

        case "--no-fts":
            lexical = false;
            break;

        case "--fts":
            hookFts = true;
            break;

        case "--fts-weight":
            if (i + 1 >= args.Length
                || !float.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out var weight)
                || !float.IsFinite(weight) || weight < 0)
            {
                Console.Error.WriteLine("--fts-weight needs a non-negative number");
                return 2;
            }
            MemFind.Index.LexicalWeight = weight;
            break;

        default:
            words.Add(args[i]);
            break;
    }
}

ModelSpec[] specs;
if (model is null)
{
    specs = [ModelSpec.Default];
}
else if (ModelSpec.ByKey(model) is { } picked)
{
    specs = [picked];
}
else if (model.Contains(',') && model.Split(',').Select(ModelSpec.ByKey).ToArray() is var listed
         && listed.All(m => m is not null) && listed.Distinct().Count() == listed.Length)
{
    // A comma list fuses those models, e.g. --model gemma,gemma2.
    specs = listed!;
}
else
{
    Console.Error.WriteLine($"--model needs one of {ModelSpec.Keys}, or a comma list");
    return 2;
}

if (words.Count == 0)
{
    Usage();
    return 0;
}

using var stdout = new BufferedStream(Console.OpenStandardOutput());

if (words[0] == "backfill-hits")
{
    if (words.Count > 2)
    {
        Console.Error.WriteLine("backfill-hits takes an optional destination SQLite file");
        return 2;
    }
    var database = words.Count == 2 ? Paths.Expand(words[1]) : Path.Combine(store, ".memfind", "hits.db");
    return HistoryBackfill.Run(store, database, sources, includeAgents);
}

if (words.Count == 1 && words[0] == "context-hook")
{
    // The hook's own default is three hits per source, not the CLI's five.
    return ContextHook.Run(store, specs, recency,
        args.Contains("-k") ? k : 3, budgetMs, stdout, hookFts, gpu);
}

if (words.Count == 1 && words[0] == "serve")
{
    if (specs.Length != 1)
    {
        Console.Error.WriteLine("serve hosts one model: --model gemma or --model gemma2");
        return 2;
    }
    return ContextHook.Serve(idleMinutes, specs[0], gpu);
}

if (words.Count == 1 && words[0] == "index")
{
    Directory.CreateDirectory(store);
    using var indexLock = IndexLock.TryAcquire(store);
    if (indexLock is null)
    {
        Console.Error.WriteLine("memfind: another index is running, skipping");
        return 0;
    }

    var code = 0;
    if (!docs)
    {
        foreach (var spec in specs)
        {
            if (!chatsOnly)
                code = MemFind.Index.Build(store, spec, gpu, sources);
            if (code == 0 && !memoryOnly)
                code = ChatIndex.Build(store, rebuild, includeAgents, sources, spec, gpu);
            if (code != 0)
                break;
        }
        if (code == 0 && !chatsOnly)
            code = TextIndex.SyncMemories(store, sources);
        if (code == 0 && !memoryOnly)
            code = TextIndex.SyncChats(store, rebuild, includeAgents, sources);
    }
    // Registered collections get their passages and full text refreshed with everything else; their vectors
    // only under --docs/--collection, so a SessionStart `memfind index` never embeds documents on the CPU.
    if (code == 0 && !chatsOnly && !memoryOnly)
        code = DocIndex.Build(store, collection, specs, gpu, rebuild, embed: docs);
    return code;
}

if (words.Count > 0 && words[0] == "collection")
{
    if (words.Count == 4 && words[1] == "add")
        return DocIndex.Add(store, words[2], words[3]);
    if (words.Count == 3 && words[1] == "remove")
        return DocIndex.Remove(store, words[2]);
    if (words.Count == 2 && words[1] == "list")
        return DocIndex.List(store, json, stdout);
    Console.Error.WriteLine("collection needs: add <name> <folder> | remove <name> | list");
    return 2;
}

if (words.Count == 1 && words[0] == "stats")
    return Stats(store, json, stdout);

if (words.Count > 0 && words[0] == "show")
{
    if (words.Count != 2)
    {
        Console.Error.WriteLine("show needs one <file>:<line> anchor, as printed by a chat hit");
        return 2;
    }

    // A Windows path carries its own colon after the drive letter, so the anchor is the last one.
    var anchor = words[1];
    var colon = anchor.LastIndexOf(':');
    if (colon <= 0 || !long.TryParse(anchor[(colon + 1)..], out var showLine) || showLine < 1)
    {
        Console.Error.WriteLine($"not a <file>:<line> anchor: {anchor}");
        return 2;
    }

    if (anchor[..colon].EndsWith(".md", StringComparison.OrdinalIgnoreCase))
        return DocIndex.Show(store, anchor[..colon], showLine, context, json, stdout);

    return Show.Run(
        anchor[..colon],
        showLine,
        context,
        json,
        includeAgents || ChatIndex.LoadState(store, specs[0]).IncludeAgents,
        stdout
    );
}

chatsOnly |= chats;
if (chatsOnly && memoryOnly)
{
    Console.Error.WriteLine("--chats/--chats-only and --memory-only/--memories exclude each other");
    return 2;
}

var query = string.Join(' ', words);
var embedders = new Dictionary<ModelSpec, Task<Embedder>>();

try
{
    if (docs && (chatsOnly || memoryOnly))
    {
        Console.Error.WriteLine("--docs/--collection searches documents only; it excludes --chats and --memories");
        return 2;
    }
    if (docs)
        // Without --model, documents are searched with every model that has vectors for them.
        return DocIndex.Search(store, model is null ? DocIndex.Models(store, collection) : specs, query, k, collection,
            lexical, json, embedders, stdout);
    if (chatsOnly)
        return ChatIndex.Search(store, specs, query, k, json, embedders, stdout, lexical);
    if (memoryOnly)
        return MemFind.Index.Search(store, specs, query, k, json, embedders, stdout, lexical);

    var code = MemFind.Index.Search(store, specs, query, k, json, embedders, stdout, lexical);
    if (!json)
        Console.WriteLine();
    var chatCode = ChatIndex.Search(store, specs, query, k, json, embedders, stdout, lexical);
    return code == 0 || chatCode == 0 ? 0 : 1;
}
finally
{
    Embedder.DisposeAll(embedders);
}

static int Stats(string store, bool json, Stream stdout)
{
    var counts = ModelSpec.All.Select(spec => Count(store, spec)).ToList();
    var main = counts[0];

    if (json)
    {
        using var writer = new System.Text.Json.Utf8JsonWriter(stdout);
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
        writer.WriteNumber("stateBytes"u8, ChatIndex.Size(ChatIndex.StatePath(store, main.Spec)));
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
        writer.WriteNumber("dbBytes"u8, ChatIndex.Size(Db.PathFor(store)));
        writer.WriteStartArray("collections"u8);
        foreach (var c in DocIndex.Collections(store, null))
            System.Text.Json.JsonSerializer.Serialize(writer, c, Ctx.Default.CollectionInfo);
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

    Console.WriteLine($"memfind.db     {ChatIndex.Size(Db.PathFor(store)) / 1048576} MB (full text; document passages and vectors)");
    foreach (var c in DocIndex.Collections(store, null))
        Console.WriteLine(
            $"{("docs." + c.Name).PadRight(14)} {c.Files} files, {c.Passages} passages, models {(c.Models.Count == 0 ? "(none)" : string.Join(',', c.Models))}, {c.Root}"
        );
    Console.WriteLine(
        $"threads        {Embedder.Threads} intra-op, {Embedder.Threads} parse, 1 session, batch {Embedder.BatchSize} ({Environment.ProcessorCount} cores)"
    );
    return 0;
}

static Counts Count(string store, ModelSpec spec)
{
    var indexPath = MemFind.Index.PathFor(store, spec);
    var memories = 0;
    var memoryModel = "(none)";

    if (File.Exists(indexPath))
    {
        using var document = System.Text.Json.JsonDocument.Parse(File.ReadAllText(indexPath));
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

static void Usage()
{
    Console.WriteLine(
        """
        memfind — semantic search over memories, Claude Code and Codex transcripts

          memfind index [options]              build both indexes (<store>/.memfind/)
          memfind <query words...> [-k N]      search memories, chats and agent chats; default k=5
          memfind ... --model gemma|gemma2     which model to index/search with
          memfind <query words...> --chats     search chat transcripts only (main and agent)
          memfind <query words...> --memories  search memories only
          memfind show <file>:<line> [-c N]    print that transcript message, or document passage, in full
          memfind collection add <name> <dir>  register a folder of Markdown (*.md, recursive) as a collection
          memfind collection remove <name>     drop a collection and its index
          memfind collection list              registered collections
          memfind <query words...> --docs      search every document collection
          memfind <query words...> --collection <name>   search one collection
          memfind stats                        what is indexed
          memfind backfill-hits [database]      import recorded hook displays and successful reads
          memfind context-hook [options]       Claude Code / Codex prompt hook (stdin/stdout JSON);
                                               --model defaults to gemma, -k to 3 per source
          memfind serve [--idle-minutes N]     keep gemma's query session loaded for context-hook;
                                               context-hook starts it when absent; exits after
                                               N idle minutes (default 30)
          memfind --help                       this screen

        Index options:
          --chats-only     skip the memory store
          --memory-only    skip the transcripts
          --rebuild        ignore the incremental state and re-read every transcript and document
          --docs           index document collections only (all registered)
          --collection <n> index that collection only
          --no-agents      skip subagent transcripts (indexed by default)
          --sources <list> claude, codex or claude,codex (default: both); codex covers its
                           rollouts and memories. Codex can import Claude chats, so
                           `index --sources claude` avoids indexing them twice
          --gpu            try the CUDA execution provider, fall back to CPU
          --threads N      intra-op and parse threads (default: half the cores)

        Options:
          --store <path>   memory/index root (MEMFIND_STORE or local app data/memfind/memory)
          --claude-projects <path>  Claude transcripts (default: ~/.claude/projects)
          --codex-sessions <path>   Codex rollouts (default: $CODEX_HOME/sessions or ~/.codex/sessions)
          --codex-memories <path>   Codex memory (default: $CODEX_HOME/memories or ~/.codex/memories)
          -k N             number of hits to print per source (default: 5)
          -c N             messages of context on each side of a shown message (default: 3)
          --json           one JSON object per line instead of columns
          --offline        fail instead of downloading missing model files
          --budget-ms N    context-hook only: give up silently N ms after process start
                           (default: 7000)
          --recency-boost <score>   context-hook only: additive RRF bonus for chats
                           (default: 0.001; 0 disables; memories never decay)
          --recency-half-life <days>   context-hook only: age at half the power-law bonus
                           (default: 21, > 0); bonus = boost / sqrt(1 + 3 * age / days)
          --model <name>   gemma (default), gemma2, or a comma list such as gemma,gemma2
          --chats, --chats-only     search chat transcripts only (main and agent)
          --memories, --memory-only search memories only
          --all            search memories and chats (the default; collections need --docs)
          --no-fts         vectors only: leave out the full-text (BM25) leg of the fusion

        Every hit names its source: memory, chat/agent (Claude), codex/codex-agent, or doc
        (with its collection, source_url and captured date from the document's front matter).
        --json carries the same value in "source". Paths support ~ and native separators.

        A chat hit prints three lines: the score row, the transcript path with the
        1-based line number of the message, then a 160-char preview. Feed that
        <path>:<line> straight back to `memfind show`.

        Exit codes: 0 ok, 1 missing/old index or an anchor that is not a message,
        2 bad arguments.

        Models: embeddinggemma-300m (768-dim, int8, the default) and embeddinggemma-2
        (768-dim, int8), cached in local app data/memfind/, downloaded from
        huggingface.co on first use. Each keeps its own index files, with a .gemma or
        .gemma2 suffix. --model gemma,gemma2 searches each and fuses the two rankings (RRF),
        printing the fused score. Indexing reads both Claude and Codex session roots unless --sources narrows it.

        Examples:
          memfind index
          memfind how do I switch which clone IIS serves
          memfind "unsigned installer" -k 10
          memfind NUL-filled build output --chats
          memfind junction scope dir --memories
          memfind show ~/.codex/sessions/2026/10/22/rollout-example.jsonl:42 -c 2
        """
    );
}

internal sealed record Counts(
    ModelSpec Spec,
    string IndexPath,
    int Memories,
    string MemoryModel,
    ChatState State,
    long VecSize,
    long ChatItems,
    int Transcripts
);
