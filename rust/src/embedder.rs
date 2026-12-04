//! bge-small-en-v1.5 (int8) on ONNX Runtime.
//!
//! Session creation dominates a query, so the graph ONNX Runtime optimises on first use is saved
//! beside the model and later sessions load that copy with optimisation off.

use std::borrow::Cow;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::UNIX_EPOCH;

use anyhow::{Context, Result, ensure};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::{Session, SessionInputValue};
use ort::value::Tensor;

use crate::timings::Timings;
use crate::tokenizer::Tokenizer;

pub const MODEL: &str = "bge-small-en-v1.5-int8";
pub const DIM: usize = 384;

const MAX_TOKENS: usize = 512;
const QUERY_PREFIX: &str = "Represent this sentence for searching relevant passages: ";
const OUTPUT: &str = "last_hidden_state";

pub struct Embedder {
    session: Session,
    inputs: Vec<String>,
}

/// Where `memfind` keeps the model: `%LOCALAPPDATA%\memfind\bge-small-en-v1.5-int8`.
pub fn model_dir() -> Result<PathBuf> {
    Ok(PathBuf::from(env::var("LOCALAPPDATA")?)
        .join("memfind")
        .join(MODEL))
}

pub fn encode_query(tokenizer: &Tokenizer, query: &str) -> Vec<i64> {
    tokenizer.encode(&format!("{QUERY_PREFIX}{query}"), MAX_TOKENS)
}

/// Fails for an index built with any other model: its vectors would not be comparable.
pub fn check_model(built_with: &str) -> Result<()> {
    ensure!(
        built_with == MODEL,
        "index was built with {built_with}; memfind-rs only runs {MODEL}"
    );
    Ok(())
}

impl Embedder {
    pub fn load(threads: usize, timings: &mut Timings) -> Result<Self> {
        let source = model_dir()?.join("model.onnx");
        ensure!(
            source.is_file(),
            "{} not found; run memfind once to download it",
            source.display()
        );

        let session = thread::scope(|scope| {
            // ONNX Runtime spends ~60 ms creating its environment; read the saved graph meanwhile.
            let saved = scope.spawn(|| read_saved(&source));
            ort::init_from(runtime_path()?)?.commit();
            let builder = builder(threads)?;
            let key = cache_key(&source)?;
            timings.lap("runtime + environment");

            let session = match saved.join().expect("the model reader panicked") {
                Some((saved_key, graph)) if saved_key == key => load_optimized(builder, &graph)?,
                _ => optimize_and_save(builder, &source, &key)?,
            };
            timings.lap("session");
            anyhow::Ok(session)
        })?;

        let inputs = ["input_ids", "attention_mask", "token_type_ids"]
            .into_iter()
            .filter(|name| session.inputs().iter().any(|input| input.name() == *name))
            .map(String::from)
            .collect();
        Ok(Self { session, inputs })
    }

    /// The unit-length CLS vector for the token ids.
    pub fn embed(&mut self, ids: &[i64]) -> Result<Vec<f32>> {
        let shape = [1, ids.len()];
        let feed: Vec<(Cow<str>, SessionInputValue)> = self
            .inputs
            .iter()
            .map(|name| {
                let values = match name.as_str() {
                    "input_ids" => ids.to_vec(),
                    "attention_mask" => vec![1; ids.len()],
                    _ => vec![0; ids.len()],
                };
                Ok((
                    name.as_str().into(),
                    Tensor::from_array((shape, values))?.into(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        let outputs = self.session.run(feed)?;
        let (_, hidden) = outputs[OUTPUT].try_extract_tensor::<f32>()?;
        let mut cls = hidden[..DIM].to_vec();
        let norm = cls.iter().map(|x| x * x).sum::<f32>().sqrt();
        cls.iter_mut().for_each(|x| *x /= norm);
        Ok(cls)
    }
}

fn builder(threads: usize) -> ort::Result<SessionBuilder> {
    Ok(Session::builder()?
        .with_intra_threads(threads)?
        .with_inter_threads(1)?
        // Prepacking weights pays off over many runs; a query process runs once.
        .with_prepacking(false)?)
}

/// `model.optimized.key` and `model.optimized.onnx`, beside the model.
fn saved_paths(source: &Path) -> (PathBuf, PathBuf) {
    let graph = source.with_file_name("model.optimized.onnx");
    (graph.with_extension("key"), graph)
}

/// What a saved graph was built from: the model file and the ONNX Runtime build.
fn cache_key(source: &Path) -> Result<String> {
    let metadata = fs::metadata(source)?;
    let modified = metadata.modified()?.duration_since(UNIX_EPOCH)?.as_nanos();
    Ok(format!(
        "{} bytes, modified {modified} ns, {}",
        metadata.len(),
        ort::info()
    ))
}

/// The saved key and graph, if both are there.
fn read_saved(source: &Path) -> Option<(String, Vec<u8>)> {
    let (key, graph) = saved_paths(source);
    Some((fs::read_to_string(key).ok()?, fs::read(graph).ok()?))
}

fn load_optimized(builder: SessionBuilder, graph: &[u8]) -> ort::Result<Session> {
    builder
        .with_optimization_level(GraphOptimizationLevel::Disable)?
        .commit_from_memory(graph)
}

fn optimize_and_save(builder: SessionBuilder, source: &Path, key: &str) -> Result<Session> {
    let (key_path, graph) = saved_paths(source);
    let partial = graph.with_extension(format!("{}.tmp", std::process::id()));
    let session = optimize(builder, source, &partial)?;
    // The key goes last, so a key that matches always has its graph beside it.
    fs::rename(&partial, &graph).context("saving the optimised model")?;
    fs::write(key_path, key)?;
    Ok(session)
}

fn optimize(builder: SessionBuilder, source: &Path, save_to: &Path) -> ort::Result<Session> {
    builder
        .with_optimization_level(GraphOptimizationLevel::All)?
        .with_optimized_model_path(save_to)?
        .commit_from_file(source)
}

/// `ORT_DYLIB_PATH`, else the onnxruntime.dll that ships beside the installed C# memfind.exe.
fn runtime_path() -> Result<PathBuf> {
    match env::var_os("ORT_DYLIB_PATH") {
        Some(path) => Ok(path.into()),
        None => Ok(PathBuf::from(env::var("USERPROFILE")?).join(r"bin\memfind\onnxruntime.dll")),
    }
}
