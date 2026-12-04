//! BERT WordPiece over bge's `vocab.txt`: lowercase, split into words and single punctuation
//! marks, then greedy longest-match subwords.
//!
//! The split follows the tokenizer the index was built with (Microsoft.ML.Tokenizers, the .NET
//! regex `\w+|\p{P}`), because each difference below moved rankings or scores when dropped:
//! symbols such as `+` or `©` separate words but are not tokens (`N+1`); control characters,
//! newlines and tabs included, are deleted rather than read as spaces; CJK ideographs stand alone.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result};
use regex::Regex;

/// A longer word is `[UNK]`, as in BERT.
const MAX_WORD_CHARS: usize = 100;

pub struct Tokenizer {
    vocab: HashMap<String, i64>,
    cls: i64,
    sep: i64,
    unk: i64,
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let vocab: HashMap<String, i64> = text
            .lines()
            .zip(0..)
            .map(|(token, id)| (token.to_owned(), id))
            .collect();
        let id = |token: &str| {
            vocab
                .get(token)
                .copied()
                .with_context(|| format!("{token} missing from {}", path.display()))
        };
        Ok(Self {
            cls: id("[CLS]")?,
            sep: id("[SEP]")?,
            unk: id("[UNK]")?,
            vocab,
        })
    }

    /// `[CLS] ... [SEP]`, at most `max_tokens` ids. Truncation drops whole words.
    pub fn encode(&self, text: &str, max_tokens: usize) -> Vec<i64> {
        let text: String = text.chars().filter(|c| !c.is_control()).collect();
        let mut ids = vec![self.cls];
        for word in WORD.find_iter(&text.to_lowercase()) {
            let before = ids.len();
            self.push_pieces(word.as_str(), &mut ids);
            if ids.len() >= max_tokens {
                ids.truncate(before);
                break;
            }
        }
        ids.push(self.sep);
        ids
    }

    fn push_pieces(&self, word: &str, ids: &mut Vec<i64>) {
        if word.chars().count() > MAX_WORD_CHARS {
            ids.push(self.unk);
            return;
        }

        let before = ids.len();
        let mut rest = word;
        while !rest.is_empty() {
            let prefix = if rest.len() < word.len() { "##" } else { "" };
            let piece = rest
                .char_indices()
                .map(|(i, c)| i + c.len_utf8())
                .rev()
                .find_map(|end| {
                    let id = self.vocab.get(&format!("{prefix}{}", &rest[..end]))?;
                    Some((*id, end))
                });
            let Some((id, end)) = piece else {
                ids.truncate(before);
                ids.push(self.unk);
                return;
            };
            ids.push(id);
            rest = &rest[end..];
        }
    }
}

/// Runs of .NET `\w` (letters, nonspacing marks, decimal digits, `_`), and each `\p{P}` mark or
/// CJK ideograph on its own; everything else separates.
static WORD: LazyLock<Regex> = LazyLock::new(|| {
    const CJK: &str = r"\u{3400}-\u{4DBF}\u{4E00}-\u{9FFF}\u{F900}-\u{FAFF}";
    Regex::new(&format!(r"[{CJK}]|[\p{{L}}\p{{Mn}}\p{{Nd}}\p{{Pc}}--[{CJK}]]+|\p{{P}}"))
        .expect("valid word pattern")
});
