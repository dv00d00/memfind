//! Scoring shared by both indexes: cosine as a dot product of unit vectors, and the best `k`.

/// Sixteen running sums, which the compiler keeps in SIMD registers.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let (a_chunks, b_chunks) = (a.chunks_exact(LANES), b.chunks_exact(LANES));
    let tail: f32 = a_chunks
        .remainder()
        .iter()
        .zip(b_chunks.remainder())
        .map(|(x, y)| x * y)
        .sum();

    let mut sums = [0.0f32; LANES];
    for (x, y) in a_chunks.zip(b_chunks) {
        for ((sum, x), y) in sums.iter_mut().zip(x).zip(y) {
            *sum += x * y;
        }
    }
    sums.iter().sum::<f32>() + tail
}

/// The `k` highest-scoring hits, best first.
pub fn top_k<T>(hits: impl Iterator<Item = (f32, T)>, k: usize) -> Vec<(f32, T)> {
    let by_score_desc = |a: &(f32, T), b: &(f32, T)| b.0.total_cmp(&a.0);
    let mut hits: Vec<_> = hits.collect();
    if hits.len() > k {
        hits.select_nth_unstable_by(k - 1, by_score_desc);
        hits.truncate(k);
    }
    hits.sort_unstable_by(by_score_desc);
    hits
}
