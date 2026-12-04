//! Hits as JSON lines or as text columns, in the shapes `..\README.md` gives under "Output".

use std::io::Write;

use anyhow::Result;
use chrono::{DateTime, Local};
use serde::{Serialize, Serializer};

use crate::chats::Chat;
use crate::memories::Memory;

/// Text-mode previews are cut to this many characters.
const PREVIEW_CHARS: usize = 160;

#[derive(Serialize)]
struct JsonHit<'a, T> {
    source: &'static str,
    #[serde(serialize_with = "four_places")]
    score: f32,
    #[serde(flatten)]
    hit: &'a T,
}

fn four_places<S: Serializer>(score: &f32, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64((f64::from(*score) * 1e4).round() / 1e4)
}

fn json_lines<T: Serialize>(
    out: &mut impl Write,
    source: &'static str,
    hits: &[(f32, T)],
) -> Result<()> {
    for (score, hit) in hits {
        serde_json::to_writer(
            &mut *out,
            &JsonHit {
                source,
                score: *score,
                hit,
            },
        )?;
        writeln!(out)?;
    }
    Ok(())
}

/// Two lines per hit: score, theme, file and title, then the description.
pub fn memories(out: &mut impl Write, hits: &[(f32, &Memory)], json: bool) -> Result<()> {
    if json {
        return json_lines(out, "memory", hits);
    }
    let theme = width(hits.iter().map(|(_, m)| m.theme.as_str()));
    let file = width(hits.iter().map(|(_, m)| m.file.as_str()));
    for (score, m) in hits {
        writeln!(
            out,
            "{score:.3}  {:theme$}   {:file$}   {}",
            m.theme, m.file, m.title
        )?;
        writeln!(out, "       {}", preview(&m.description))?;
    }
    Ok(())
}

/// Three lines per hit: score, local time, role, project and session; the `<path>:<line>` anchor
/// that `memfind show` takes; then the preview.
pub fn chats(out: &mut impl Write, hits: &[(f32, Chat)], json: bool) -> Result<()> {
    if json {
        return json_lines(out, "chat", hits);
    }
    let role = width(hits.iter().map(|(_, c)| c.role.as_str()));
    let project = width(hits.iter().map(|(_, c)| c.project.as_str()));
    for (score, c) in hits {
        let session: String = c.session.chars().take(8).collect();
        let time = local_time(&c.ts);
        writeln!(
            out,
            "{score:.3}  {time}  {:role$}   {:project$}   {session}",
            c.role, c.project
        )?;
        writeln!(out, "       {}:{}", c.file, c.line)?;
        writeln!(out, "       {}", preview(&c.text))?;
    }
    Ok(())
}

fn width<'a>(values: impl Iterator<Item = &'a str>) -> usize {
    values.map(|v| v.chars().count()).max().unwrap_or(0)
}

fn local_time(ts: &str) -> String {
    DateTime::parse_from_rfc3339(ts).map_or_else(
        |_| ts.to_owned(),
        |t| t.with_timezone(&Local).format("%Y-%m-%d %H:%M").to_string(),
    )
}

fn preview(text: &str) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match flat.char_indices().nth(PREVIEW_CHARS) {
        Some((cut, _)) => format!("{}...", &flat[..cut]),
        None => flat,
    }
}
