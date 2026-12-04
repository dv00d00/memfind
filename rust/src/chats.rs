//! The chat index under `<store>\.memfind\`: `chats.vec` holds one float32[384] per transcript
//! chunk (memory-mapped), line `i` of `chats.meta.jsonl` describes vector `i`, and
//! `chats.state.json` records the model and meta layout they were built with.

use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::embedder::{self, DIM};
use crate::rank::{dot, top_k};

/// Layout of `chats.meta.jsonl` this reader understands.
const META_VERSION: u32 = 2;

pub struct ChatIndex {
    vectors: Mmap,
    meta: PathBuf,
}

#[derive(Deserialize, Default)]
#[serde(default, rename_all = "camelCase")]
struct State {
    model: String,
    meta_version: u32,
}

/// One transcript chunk. `file` is read relative to the projects root and made absolute.
#[derive(Deserialize, Serialize)]
pub struct Chat {
    /// The transcript's directory under the projects root, e.g. `C--Git-coderig`.
    #[serde(skip)]
    pub project: String,
    pub file: String,
    pub line: u64,
    pub uuid: String,
    pub chunk: u32,
    pub session: String,
    pub cwd: String,
    pub role: String,
    pub ts: String,
    pub text: String,
}

impl ChatIndex {
    pub fn open(store: &Path) -> Result<Self> {
        let dir = store.join(".memfind");
        let vec_path = dir.join("chats.vec");
        if fs::metadata(&vec_path).map_or(true, |m| m.len() == 0) {
            bail!("no chat index — run: memfind index --chats-only");
        }

        let state: State = match fs::read(dir.join("chats.state.json")) {
            Ok(json) => serde_json::from_slice(&json).context("reading chats.state.json")?,
            Err(_) => State::default(),
        };
        ensure!(
            state.meta_version == META_VERSION,
            "chats.meta.jsonl is old — run: memfind index --rebuild"
        );
        embedder::check_model(&state.model)?;

        // SAFETY: `memfind index` only appends to chats.vec or replaces it whole, and Windows
        // leaves a mapped file's existing bytes in place under either.
        let vectors = unsafe { Mmap::map(&File::open(&vec_path)?)? };
        prefault(&vectors);
        Ok(Self {
            vectors,
            meta: dir.join("chats.meta.jsonl"),
        })
    }

    pub fn search(&self, query: &[f32], k: usize) -> Result<Vec<(f32, Chat)>> {
        let whole = self.vectors.len() / (DIM * size_of::<f32>()) * DIM * size_of::<f32>();
        let vectors: &[f32] = bytemuck::try_cast_slice(&self.vectors[..whole])
            .map_err(|e| anyhow::anyhow!("chats.vec: {e:?}"))?;
        let best = top_k(vectors.chunks_exact(DIM).map(|v| dot(query, v)).zip(0..), k);

        let mut chats = self.read_meta(best.iter().map(|&(_, i)| i))?;
        let projects = PathBuf::from(env::var("USERPROFILE")?).join(r".claude\projects");
        // A vector with no meta line (an index mid-write) is skipped, as the C# side does.
        Ok(best
            .into_iter()
            .filter_map(|(score, i)| {
                let mut chat = chats.remove(&i)?;
                chat.project = chat
                    .file
                    .split(['\\', '/'])
                    .next()
                    .unwrap_or_default()
                    .to_owned();
                chat.file = projects.join(&chat.file).display().to_string();
                Some((score, chat))
            })
            .collect())
    }

    /// The meta lines for `wanted`, reading only as far as the last of them.
    fn read_meta(&self, wanted: impl Iterator<Item = usize>) -> Result<HashMap<usize, Chat>> {
        let wanted: Vec<usize> = wanted.collect();
        let Some(&last) = wanted.iter().max() else {
            return Ok(HashMap::new());
        };
        let Ok(file) = File::open(&self.meta) else {
            return Ok(HashMap::new());
        };

        let mut found = HashMap::new();
        for (i, line) in BufReader::new(file).split(b'\n').enumerate().take(last + 1) {
            let line = line?;
            if wanted.contains(&i) {
                let chat = serde_json::from_slice(&line)
                    .with_context(|| format!("chats.meta.jsonl line {}", i + 1))?;
                found.insert(i, chat);
            }
        }
        Ok(found)
    }
}

/// Touches every page of the mapping. `open` runs while the model loads on another thread, and
/// taking the page faults here keeps them (~5 ms) out of scoring.
fn prefault(bytes: &[u8]) {
    const PAGE: usize = 4096;
    std::hint::black_box(bytes.iter().step_by(PAGE).fold(0u8, |acc, &b| acc ^ b));
}
