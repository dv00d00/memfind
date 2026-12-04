//! The memory index, `<store>\.memfind\index.json`: every memory with its vector, read whole.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::embedder;
use crate::rank::{dot, top_k};

#[derive(Deserialize)]
pub struct MemoryIndex {
    model: String,
    items: Vec<Memory>,
}

#[derive(Deserialize, Serialize)]
pub struct Memory {
    pub file: String,
    pub theme: String,
    pub title: String,
    pub description: String,
    #[serde(skip_serializing)]
    vec: Vec<f32>,
}

impl MemoryIndex {
    pub fn load(store: &Path) -> Result<Self> {
        let path = store.join(".memfind").join("index.json");
        let Ok(json) = fs::read(&path) else {
            bail!("no index — run: memfind index");
        };
        let index: Self =
            serde_json::from_slice(&json).with_context(|| format!("reading {}", path.display()))?;
        if index.items.is_empty() {
            bail!("no index — run: memfind index");
        }
        embedder::check_model(&index.model)?;
        Ok(index)
    }

    pub fn search(&self, query: &[f32], k: usize) -> Vec<(f32, &Memory)> {
        top_k(self.items.iter().map(|m| (dot(query, &m.vec), m)), k)
    }
}
