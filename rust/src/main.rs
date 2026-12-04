//! memfind-rs: memfind's search, in Rust. Embeds the query with bge-small-en-v1.5 (int8) and
//! ranks the memory index, the chat index, or both. Building the indexes stays with `memfind index`.

mod chats;
mod embedder;
mod memories;
mod output;
mod rank;
mod timings;
mod tokenizer;

use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc;
use std::thread;

use anyhow::Result;
use clap::Parser;

use chats::ChatIndex;
use embedder::Embedder;
use memories::MemoryIndex;
use timings::Timings;
use tokenizer::Tokenizer;

/// Semantic search over the memfind indexes.
#[derive(Parser)]
#[command(name = "memfind-rs", version)]
struct Args {
    /// Words to search for; put `--` before a query that starts with `-`.
    #[arg(required = true)]
    query: Vec<String>,

    /// Hits per source.
    #[arg(short, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    k: u32,

    /// Search the chat transcripts instead of the memories.
    #[arg(long)]
    chats: bool,

    /// Search the memories, then the chat transcripts.
    #[arg(long)]
    all: bool,

    /// One JSON object per line instead of columns.
    #[arg(long)]
    json: bool,

    /// Memory store root.
    #[arg(long, default_value = r"C:\Git\docs\memory")]
    store: PathBuf,

    /// ONNX Runtime intra-op threads [default: half the cores, at most 4].
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    threads: Option<u32>,

    /// Print the wall time of each phase to stderr.
    #[arg(long)]
    timings: bool,
}

fn main() -> ExitCode {
    let args = Args::parse();
    let mut timings = Timings::new(args.timings);
    let code = match run(&args, &mut timings) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("memfind-rs: {e:#}");
            ExitCode::FAILURE
        }
    };
    timings.report();
    code
}

/// Returns false when a source had no usable index; the other source is still searched.
fn run(args: &Args, timings: &mut Timings) -> Result<bool> {
    let k = args.k as usize;
    let threads = args.threads.map_or_else(default_threads, |n| n as usize);
    let (search_memories, search_chats) = (args.all || !args.chats, args.all || args.chats);

    thread::scope(|scope| {
        // Loading ONNX Runtime and the model is most of a query's time, so it runs while this
        // thread tokenises and opens the indexes. The query is embedded on the same thread that
        // built the session, where the first run is about twice as fast.
        let (send_ids, ids) = mpsc::channel::<Vec<i64>>();
        let embedding = scope.spawn(move || {
            let mut timings = Timings::new(args.timings);
            let query = Embedder::load(threads, &mut timings).and_then(|mut embedder| {
                let ids = ids.recv()?;
                timings.lap("wait for tokens");
                let query = embedder.embed(&ids);
                timings.lap("inference");
                query
            });
            (query, timings)
        });

        let tokenizer = Tokenizer::load(&embedder::model_dir()?.join("vocab.txt"))?;
        // The ORT thread only stops listening if it failed, and join reports that failure.
        let _ = send_ids.send(embedder::encode_query(&tokenizer, &args.query.join(" ")));
        timings.lap("tokenizer load + encode");
        let memories = search_memories.then(|| MemoryIndex::load(&args.store));
        timings.lap("memory index load");
        let chats = search_chats.then(|| ChatIndex::open(&args.store));
        timings.lap("chat index open");

        let (query, ort_timings) = embedding.join().expect("the ORT thread panicked");
        timings.lap("wait for ORT thread");
        timings.absorb("ORT thread", ort_timings);
        let query = query?;

        let mut out = BufWriter::new(io::stdout().lock());
        let mut ok = true;
        if let Some(memories) = memories {
            match memories {
                Ok(index) => {
                    let hits = index.search(&query, k);
                    timings.lap("memory scoring");
                    output::memories(&mut out, &hits, args.json)?;
                }
                Err(e) => {
                    eprintln!("{e:#}");
                    ok = false;
                }
            }
            if search_chats && !args.json {
                writeln!(out)?;
            }
        }
        if let Some(chats) = chats {
            match chats.and_then(|index| index.search(&query, k)) {
                Ok(hits) => {
                    timings.lap("chat scoring + meta read");
                    output::chats(&mut out, &hits, args.json)?;
                }
                Err(e) => {
                    eprintln!("{e:#}");
                    ok = false;
                }
            }
        }
        out.flush()?;
        timings.lap("output");
        Ok(ok)
    })
}

/// A single short query stops gaining from more threads at about four, and each costs start-up.
fn default_threads() -> usize {
    thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 4))
}
