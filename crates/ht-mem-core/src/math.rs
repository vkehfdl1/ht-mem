use rayon::prelude::*;
use std::cmp::Ordering;

#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};
    let n = a.len();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    // SAFETY: bounds are checked by i + 16 <= n and i + 4 <= n before each vector load on aarch64.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        while i + 16 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
            acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
            acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            i += 4;
        }
        let sum01 = vaddq_f32(acc0, acc1);
        let sum23 = vaddq_f32(acc2, acc3);
        let mut acc = vaddvq_f32(vaddq_f32(sum01, sum23));
        while i < n {
            acc += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        acc
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = a.len();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            acc1,
        );
        i += 16;
    }
    while i + 8 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
        i += 8;
    }
    let sum = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        acc += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    acc
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let mut i = 0;
    for _ in 0..chunks {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
        i += 8;
    }
    let mut acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        return dot_f32_neon(a, b);
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: CPU feature detection guarantees AVX2 and FMA support.
            return unsafe { dot_f32_avx2(a, b) };
        }
        return dot_f32_scalar(a, b);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86", target_arch = "x86_64")))]
    {
        dot_f32_scalar(a, b)
    }
}

#[inline]
pub fn l2_norm_f32(v: &[f32]) -> f32 {
    dot_f32(v, v).sqrt()
}

pub fn l2_normalize_vec_in_place(v: &mut [f32], eps: f32) {
    let nrm = l2_norm_f32(v).max(eps);
    let inv = 1.0 / nrm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

pub fn l2_normalize_vec(v: &[f32], eps: f32) -> Vec<f32> {
    let mut out = v.to_vec();
    l2_normalize_vec_in_place(&mut out, eps);
    out
}

pub fn l2_normalize_rows(data: &[f32], n_rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = data.to_vec();
    if n_rows >= 512 {
        out.par_chunks_exact_mut(dim).for_each(|row| {
            l2_normalize_vec_in_place(row, eps);
        });
    } else {
        for row in out.chunks_exact_mut(dim) {
            l2_normalize_vec_in_place(row, eps);
        }
    }
    out
}

fn sgemm_nt_impl(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    parallel: bool,
) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), n * k);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    if m == 1 {
        for j in 0..n {
            c[j] = dot_f32(a, &b[j * k..(j + 1) * k]);
        }
        return;
    }
    if m * n * k < 16_384 {
        for i in 0..m {
            let ar = &a[i * k..(i + 1) * k];
            let cr = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                cr[j] = dot_f32(ar, &b[j * k..(j + 1) * k]);
            }
        }
        return;
    }
    let par = if parallel && m * n * k >= 2_000_000 {
        gemm::Parallelism::Rayon(0)
    } else {
        gemm::Parallelism::None
    };
    // SAFETY: slice lengths are verified to equal m*k, n*k, and m*n with valid strides.
    unsafe {
        gemm::gemm::<f32>(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            k as isize,
            1,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            par,
        );
    }
}

pub fn sgemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    sgemm_nt_impl(a, b, c, m, n, k, false);
}

pub fn sgemm_nt_par(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    sgemm_nt_impl(a, b, c, m, n, k, true);
}

pub fn sgemm_nn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    // SAFETY: slice lengths are verified to equal m*k, k*n, and m*n with valid strides.
    unsafe {
        gemm::gemm::<f32>(
            m,
            n,
            k,
            c.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            b.as_ptr(),
            1,
            n as isize,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

pub fn zscore(x: &[f32], floor: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let n = x.len() as f64;
    let mu = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v as f64 - mu;
            d * d
        })
        .sum::<f64>()
        / n;
    let sd = (var.sqrt() as f32).max(floor);
    let mu_f = mu as f32;
    let inv_sd = 1.0 / sd;
    x.iter().map(|&v| (v - mu_f) * inv_sd).collect()
}

#[inline]
pub fn logsumexp_scaled_masked(vals: &[f32], mask: &[bool], scale: f32) -> f32 {
    let mut mx = f32::NEG_INFINITY;
    for (&v, &m) in vals.iter().zip(mask.iter()) {
        let s = if m { v * scale } else { -1e4 };
        if s > mx {
            mx = s;
        }
    }
    let mut sum = 0.0f64;
    for (&v, &m) in vals.iter().zip(mask.iter()) {
        let s = if m { v * scale } else { -1e4 };
        sum += ((s - mx) as f64).exp();
    }
    (mx as f64 + (sum + 1e-12).ln()) as f32 / scale
}

#[inline]
pub fn softmax_in_place(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mx = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn layer_norm_into(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let inv_n = 1.0 / (n.max(1) as f32);
    let mean = x.iter().copied().sum::<f32>() * inv_n;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        * inv_n;
    let inv_std = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    layer_norm_into(x, weight, bias, eps, &mut out);
    out
}

pub fn linear_forward(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let mut acc = dot_f32(x, &weight[o * in_dim..(o + 1) * in_dim]);
        if let Some(b) = bias {
            acc += b[o];
        }
        out[o] = acc;
    }
    out
}

pub fn quantile_linear(vals: &[f32], q: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let q_clamped = q.clamp(0.0, 1.0) as f64;
    let pos = q_clamped * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = (pos - lo as f64) as f32;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

pub fn median_f32(vals: &[f32]) -> f32 {
    quantile_linear(vals, 0.5)
}

pub fn topk_desc_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let n = scores.len();
    let take = k.min(n);
    if take == 0 {
        return Vec::new();
    }
    let mut idxs: Vec<usize> = (0..n).collect();
    if take < n {
        idxs.select_nth_unstable_by(take - 1, |&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        idxs.truncate(take);
    }
    idxs.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idxs
}

pub fn dedup_topk_desc(pairs: &mut Vec<(f32, i32)>, top_k: usize) -> (Vec<i32>, Vec<f32>) {
    if pairs.is_empty() || top_k == 0 {
        return (Vec::new(), Vec::new());
    }
    let fetch = ((top_k * 4).max(64)).min(pairs.len());
    if fetch < pairs.len() {
        pairs.select_nth_unstable_by(fetch - 1, |a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        pairs.truncate(fetch);
    }
    pairs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut doc_ids = Vec::with_capacity(top_k);
    let mut scores = Vec::with_capacity(top_k);
    for &(sc, di) in pairs.iter() {
        if di < 0 || doc_ids.contains(&di) {
            continue;
        }
        doc_ids.push(di);
        scores.push(sc);
        if doc_ids.len() >= top_k {
            break;
        }
    }
    (doc_ids, scores)
}

pub fn compute_informative_fraction<S: AsRef<str>>(doc_texts: &[S], min_chars: usize) -> f32 {
    if doc_texts.is_empty() {
        return 0.0;
    }
    let n_inf = doc_texts
        .iter()
        .filter(|s| s.as_ref().trim().chars().count() >= min_chars)
        .count();
    (n_inf as f32) / (doc_texts.len() as f32)
}

pub fn gini_coefficient(counts: &[usize]) -> f32 {
    if counts.is_empty() {
        return 0.0;
    }
    let total: f64 = counts.iter().map(|&c| c as f64).sum();
    if total <= 0.0 {
        return 0.0;
    }
    let mut sorted: Vec<f64> = counts.iter().map(|&c| c as f64).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = sorted.len() as f64;
    let weighted: f64 = sorted
        .iter()
        .enumerate()
        .map(|(i, &v)| (2.0 * (i as f64 + 1.0) - n - 1.0) * v)
        .sum();
    (weighted / (n * total)) as f32
}
