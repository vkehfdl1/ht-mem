use crate::config::{BatchLaw, PartitionerMode};
use crate::math::{
    dot_f32, l2_normalize_vec, l2_normalize_vec_in_place, median_f32, quantile_linear, sgemm_nt,
    sgemm_nt_par,
};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

fn gather_rows(keys: &[f32], dim: usize, indices: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(indices.len() * dim);
    for &idx in indices {
        out.extend_from_slice(&keys[idx * dim..(idx + 1) * dim]);
    }
    out
}

fn sample_indices_without_replacement(n: usize, sample_n: usize, rng: &mut ChaCha8Rng) -> Vec<usize> {
    if sample_n >= n {
        return (0..n).collect();
    }
    let mut idxs: Vec<usize> = (0..n).collect();
    for i in 0..sample_n {
        let j = rng.gen_range(i..n);
        idxs.swap(i, j);
    }
    idxs.truncate(sample_n);
    idxs
}

fn kmeans_pp_init(sample: &[f32], n_s: usize, dim: usize, k: usize, rng: &mut ChaCha8Rng) -> Vec<f32> {
    let mut c_init = vec![0.0f32; k * dim];
    let first = rng.gen_range(0..n_s);
    c_init[0..dim].copy_from_slice(&sample[first * dim..(first + 1) * dim]);
    let mut min_dist = vec![2.0f32; n_s];
    for ci in 1..k {
        let prev_c = &c_init[(ci - 1) * dim..ci * dim];
        let mut total = 0.0f64;
        for i in 0..n_s {
            let sim = dot_f32(&sample[i * dim..(i + 1) * dim], prev_c);
            let d = (1.0 - sim).max(0.0);
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            total += min_dist[i] as f64;
        }
        let pick = if total <= 1e-12 {
            rng.gen_range(0..n_s)
        } else {
            let target = rng.gen::<f64>() * total;
            let mut acc = 0.0f64;
            let mut chosen = n_s - 1;
            for i in 0..n_s {
                acc += min_dist[i] as f64;
                if acc >= target {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        c_init[ci * dim..(ci + 1) * dim].copy_from_slice(&sample[pick * dim..(pick + 1) * dim]);
    }
    for ci in 0..k {
        l2_normalize_vec_in_place(&mut c_init[ci * dim..(ci + 1) * dim], 1e-12);
    }
    c_init
}

pub fn estimate_cluster_margin(
    keys: &[f32],
    n: usize,
    dim: usize,
    centroids: &[f32],
    k: usize,
    sample_n: usize,
    seed: u64,
) -> f32 {
    if n == 0 || k < 2 {
        return 0.05;
    }
    let (sub_buf, m) = if n > sample_n {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let idxs = sample_indices_without_replacement(n, sample_n, &mut rng);
        (gather_rows(keys, dim, &idxs), idxs.len())
    } else {
        (keys.to_vec(), n)
    };
    let mut sims = vec![0.0f32; m * k];
    sgemm_nt(&sub_buf, centroids, &mut sims, m, k, dim);
    let mut margins = Vec::with_capacity(m);
    for i in 0..m {
        let row = &sims[i * k..(i + 1) * k];
        let mut top1 = f32::NEG_INFINITY;
        let mut top2 = f32::NEG_INFINITY;
        for &v in row {
            if v > top1 {
                top2 = top1;
                top1 = v;
            } else if v > top2 {
                top2 = v;
            }
        }
        margins.push(top1 - top2);
    }
    median_f32(&margins)
}

fn mean_unit_vector(keys: &[f32], n: usize, dim: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; dim];
    if n == 0 {
        return c;
    }
    for i in 0..n {
        let row = &keys[i * dim..(i + 1) * dim];
        for d in 0..dim {
            c[d] += row[d];
        }
    }
    let inv = 1.0 / (n as f32);
    for x in c.iter_mut() {
        *x *= inv;
    }
    l2_normalize_vec_in_place(&mut c, 1e-12);
    c
}

pub fn fast_spherical_kmeans(
    keys: &[f32],
    n: usize,
    dim: usize,
    n_clusters: usize,
    n_iters: usize,
    seed: u64,
) -> (Vec<i32>, Vec<f32>) {
    let k = n_clusters.min(n);
    if k <= 1 {
        return (vec![0; n], mean_unit_vector(keys, n, dim));
    }
    if k == n {
        return ((0..n as i32).collect(), keys.to_vec());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let sample_n = n.min((k * 16).max(4096));
    let (sample_buf, m_s) = if sample_n < n {
        let idxs = sample_indices_without_replacement(n, sample_n, &mut rng);
        (gather_rows(keys, dim, &idxs), idxs.len())
    } else {
        (keys.to_vec(), n)
    };
    let mut centroids = kmeans_pp_init(&sample_buf, m_s, dim, k, &mut rng);
    let chunk_size = 32_768usize.min(n);
    let mut sims = vec![0.0f32; chunk_size * k];
    let mut labels = vec![0i32; n];
    let mut new_c = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];

    for _ in 0..n_iters {
        new_c.fill(0.0);
        counts.fill(0);
        let mut start = 0;
        while start < n {
            let end = (start + chunk_size).min(n);
            let m = end - start;
            let x_chunk = &keys[start * dim..end * dim];
            let s_slice = &mut sims[0..m * k];
            sgemm_nt(x_chunk, &centroids, s_slice, m, k, dim);
            for i in 0..m {
                let row = &s_slice[i * k..(i + 1) * k];
                let mut best_j = 0usize;
                let mut best_v = row[0];
                for j in 1..k {
                    if row[j] > best_v {
                        best_v = row[j];
                        best_j = j;
                    }
                }
                counts[best_j] += 1;
                let dst = &mut new_c[best_j * dim..(best_j + 1) * dim];
                let src = &x_chunk[i * dim..(i + 1) * dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
            }
            start = end;
        }
        for j in 0..k {
            if counts[j] == 0 {
                let pick = rng.gen_range(0..n);
                new_c[j * dim..(j + 1) * dim].copy_from_slice(&keys[pick * dim..(pick + 1) * dim]);
            }
            l2_normalize_vec_in_place(&mut new_c[j * dim..(j + 1) * dim], 1e-12);
        }
        centroids.copy_from_slice(&new_c);
    }

    let mut start = 0;
    while start < n {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let x_chunk = &keys[start * dim..end * dim];
        let s_slice = &mut sims[0..m * k];
        sgemm_nt(x_chunk, &centroids, s_slice, m, k, dim);
        for i in 0..m {
            let row = &s_slice[i * k..(i + 1) * k];
            let mut best_j = 0usize;
            let mut best_v = row[0];
            for j in 1..k {
                if row[j] > best_v {
                    best_v = row[j];
                    best_j = j;
                }
            }
            labels[start + i] = best_j as i32;
        }
        start = end;
    }
    (labels, centroids)
}

pub fn balanced_spherical_kmeans(
    keys: &[f32],
    n: usize,
    dim: usize,
    n_clusters: usize,
    n_iters: usize,
    bias_margin_scale: f32,
    seed: u64,
) -> (Vec<i32>, Vec<f32>) {
    let k = n_clusters.min(n);
    if k <= 1 {
        return (vec![0; n], mean_unit_vector(keys, n, dim));
    }
    if k == n {
        return ((0..n as i32).collect(), keys.to_vec());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let sample_n = n.min((k * 16).max(4096));
    let (sample_buf, m_s) = if sample_n < n {
        let idxs = sample_indices_without_replacement(n, sample_n, &mut rng);
        (gather_rows(keys, dim, &idxs), idxs.len())
    } else {
        (keys.to_vec(), n)
    };
    let mut centroids = kmeans_pp_init(&sample_buf, m_s, dim, k, &mut rng);
    let mut sims_w = vec![0.0f32; m_s * k];
    let mut nc_w = vec![0.0f32; k * dim];
    let mut cnt_w = vec![0usize; k];
    for _ in 0..3 {
        nc_w.fill(0.0);
        cnt_w.fill(0);
        sgemm_nt(&sample_buf, &centroids, &mut sims_w, m_s, k, dim);
        for i in 0..m_s {
            let row = &sims_w[i * k..(i + 1) * k];
            let mut best_j = 0usize;
            let mut best_v = row[0];
            for j in 1..k {
                if row[j] > best_v {
                    best_v = row[j];
                    best_j = j;
                }
            }
            cnt_w[best_j] += 1;
            let dst = &mut nc_w[best_j * dim..(best_j + 1) * dim];
            let src = &sample_buf[i * dim..(i + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d];
            }
        }
        for j in 0..k {
            if cnt_w[j] == 0 {
                let pick = rng.gen_range(0..m_s);
                nc_w[j * dim..(j + 1) * dim]
                    .copy_from_slice(&sample_buf[pick * dim..(pick + 1) * dim]);
            }
            l2_normalize_vec_in_place(&mut nc_w[j * dim..(j + 1) * dim], 1e-12);
        }
        centroids.copy_from_slice(&nc_w);
    }

    let med_margin = estimate_cluster_margin(&sample_buf, m_s, dim, &centroids, k, m_s, seed);
    let eff_max_bias = (bias_margin_scale * med_margin).clamp(0.004, 0.06);
    margin_adaptive_dual_refine_inner(
        keys,
        n,
        dim,
        centroids,
        k,
        n_iters,
        eff_max_bias,
        &mut rng,
    )
}

fn margin_adaptive_dual_refine_inner(
    keys: &[f32],
    n: usize,
    dim: usize,
    mut centroids: Vec<f32>,
    k: usize,
    n_iters: usize,
    eff_max_bias: f32,
    rng: &mut ChaCha8Rng,
) -> (Vec<i32>, Vec<f32>) {
    let eff_dual_lr = 0.8 * eff_max_bias;
    let cap_target = (n as f32) / (k as f32);
    let mut bias = vec![0.0f32; k];
    let chunk_size = 32_768usize.min(n);
    let mut sims = vec![0.0f32; chunk_size * k];
    let mut new_c = vec![0.0f32; k * dim];
    let mut counts = vec![0usize; k];

    for it in 0..n_iters {
        new_c.fill(0.0);
        counts.fill(0);
        let mut start = 0;
        while start < n {
            let end = (start + chunk_size).min(n);
            let m = end - start;
            let x_chunk = &keys[start * dim..end * dim];
            let s_slice = &mut sims[0..m * k];
            sgemm_nt(x_chunk, &centroids, s_slice, m, k, dim);
            for i in 0..m {
                let row = &s_slice[i * k..(i + 1) * k];
                let mut best_j = 0usize;
                let mut best_v = row[0] - bias[0];
                for j in 1..k {
                    let v = row[j] - bias[j];
                    if v > best_v {
                        best_v = v;
                        best_j = j;
                    }
                }
                counts[best_j] += 1;
                let dst = &mut new_c[best_j * dim..(best_j + 1) * dim];
                let src = &x_chunk[i * dim..(i + 1) * dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
            }
            start = end;
        }
        for j in 0..k {
            if counts[j] == 0 {
                let pick = rng.gen_range(0..n);
                new_c[j * dim..(j + 1) * dim].copy_from_slice(&keys[pick * dim..(pick + 1) * dim]);
            }
            l2_normalize_vec_in_place(&mut new_c[j * dim..(j + 1) * dim], 1e-12);
        }
        centroids.copy_from_slice(&new_c);

        let step = eff_dual_lr / (1.0 + 0.06 * (it as f32));
        let mut b_sum = 0.0f32;
        for j in 0..k {
            let excess = ((counts[j] as f32) - cap_target) / cap_target.max(1.0);
            bias[j] = (bias[j] + step * excess).clamp(-eff_max_bias, eff_max_bias);
            b_sum += bias[j];
        }
        let b_mean = b_sum / (k as f32);
        for b in bias.iter_mut() {
            *b -= b_mean;
        }
    }

    let mut labels = vec![0i32; n];
    let mut start = 0;
    while start < n {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let x_chunk = &keys[start * dim..end * dim];
        let s_slice = &mut sims[0..m * k];
        sgemm_nt(x_chunk, &centroids, s_slice, m, k, dim);
        for i in 0..m {
            let row = &s_slice[i * k..(i + 1) * k];
            let mut best_j = 0usize;
            let mut best_v = row[0] - bias[0];
            for j in 1..k {
                let v = row[j] - bias[j];
                if v > best_v {
                    best_v = v;
                    best_j = j;
                }
            }
            labels[start + i] = best_j as i32;
        }
        start = end;
    }
    (labels, centroids)
}

fn round_power_of_two(val: f64) -> usize {
    if val <= 1.0 {
        return 1;
    }
    let low = 2.0f64.powi(val.log2().floor() as i32);
    let high = 2.0 * low;
    if val / low < high / val {
        low as usize
    } else {
        high as usize
    }
}

fn resolve_emeans_batch_and_alpha(
    n: usize,
    k: usize,
    nepochs: f64,
    law: BatchLaw,
    dim: usize,
) -> (usize, f64) {
    let eff_law = match law {
        BatchLaw::Auto => {
            if dim <= 16 {
                BatchLaw::Quality
            } else {
                BatchLaw::Throughput
            }
        }
        other => other,
    };
    let c_b = match eff_law {
        BatchLaw::Quality => 0.00439175,
        _ => 0.035134,
    };
    let raw_b = c_b
        * (k as f64).powf(0.134749)
        * (n as f64).powf(0.876473)
        * nepochs.max(0.1).powf(0.813344);
    let mut b = round_power_of_two(raw_b);
    let cap = match eff_law {
        BatchLaw::Quality => (n / 2).max(1),
        _ => round_power_of_two((n as f64) / 2.0),
    };
    b = b.min(cap).clamp(1, n);
    let alpha0 = (0.8244
        * (k as f64).powf(-0.4617)
        * (b as f64).powf(0.9003)
        * (n as f64).powf(-0.4498)
        * nepochs.max(0.1).powf(-0.1057))
    .clamp(1e-4, 1.0);
    (b, alpha0)
}

fn cosine_scale(step: usize, total: usize) -> f64 {
    let frac = (step.min(total) as f64) / (total.max(1) as f64);
    0.5 * (1.0 + (std::f64::consts::PI * frac).cos())
}

fn exact_spherical_assign(keys: &[f32], n: usize, dim: usize, centroids: &[f32], k: usize) -> Vec<i32> {
    let chunk_size = 32_768usize.min(n);
    let mut sims = vec![0.0f32; chunk_size * k];
    let mut labels = vec![0i32; n];
    let mut start = 0;
    while start < n {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let x_chunk = &keys[start * dim..end * dim];
        let s_slice = &mut sims[0..m * k];
        sgemm_nt(x_chunk, centroids, s_slice, m, k, dim);
        for i in 0..m {
            let row = &s_slice[i * k..(i + 1) * k];
            let mut best_j = 0usize;
            let mut best_v = row[0];
            for j in 1..k {
                if row[j] > best_v {
                    best_v = row[j];
                    best_j = j;
                }
            }
            labels[start + i] = best_j as i32;
        }
        start = end;
    }
    labels
}

fn split_centroid_multiplicative(donor: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
    let dim = donor.len();
    let mut a = vec![0.0f32; dim];
    let mut b = vec![0.0f32; dim];
    for d in 0..dim {
        let sign = if d % 2 == 0 { 1.0f32 } else { -1.0f32 };
        a[d] = donor[d] * (1.0 - eps * sign);
        b[d] = donor[d] * (1.0 + eps * sign);
    }
    (a, b)
}

pub fn emeans_spherical(
    keys: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    nepochs: f32,
    batch_law: BatchLaw,
    seed: u64,
) -> (Vec<i32>, Vec<f32>) {
    if k <= 1 {
        return (vec![0; n], mean_unit_vector(keys, n, dim));
    }
    let ne = (nepochs as f64).max(0.5);
    let (batch_size, alpha0) = resolve_emeans_batch_and_alpha(n, k, ne, batch_law, dim);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let init_idxs = sample_indices_without_replacement(n, k, &mut rng);
    let mut centroids = gather_rows(keys, dim, &init_idxs);
    for j in 0..k {
        l2_normalize_vec_in_place(&mut centroids[j * dim..(j + 1) * dim], 1e-12);
    }
    let init_usage = 2.0f64.powi(-16);
    let mut usage = vec![init_usage; k];

    let total_rows = ((ne * n as f64).round() as usize).max(batch_size);
    let total_steps = (total_rows / batch_size).max(1);
    let mut perm: Vec<usize> = (0..n).collect();
    perm.shuffle(&mut rng);
    let mut cursor = 0usize;

    let mut batch_x = vec![0.0f32; batch_size * dim];
    let mut sims = vec![0.0f32; batch_size * k];
    let mut b_sums = vec![0.0f64; k * dim];
    let mut b_counts = vec![0usize; k];

    for step in 0..total_steps {
        for bi in 0..batch_size {
            if cursor >= n {
                perm.shuffle(&mut rng);
                cursor = 0;
            }
            let idx = perm[cursor];
            cursor += 1;
            batch_x[bi * dim..(bi + 1) * dim].copy_from_slice(&keys[idx * dim..(idx + 1) * dim]);
        }
        sgemm_nt_par(&batch_x, &centroids, &mut sims, batch_size, k, dim);
        b_sums.fill(0.0);
        b_counts.fill(0);
        for bi in 0..batch_size {
            let row = &sims[bi * k..(bi + 1) * k];
            let mut best_j = 0usize;
            let mut best_v = row[0];
            for j in 1..k {
                if row[j] > best_v {
                    best_v = row[j];
                    best_j = j;
                }
            }
            b_counts[best_j] += 1;
            let dst = &mut b_sums[best_j * dim..(best_j + 1) * dim];
            let src = &batch_x[bi * dim..(bi + 1) * dim];
            for d in 0..dim {
                dst[d] += src[d] as f64;
            }
        }

        let alpha = alpha0 * (0.1 + 0.9 * cosine_scale(step, total_steps));
        let keep = 1.0 - alpha;
        for j in 0..k {
            let cnt = b_counts[j] as f64;
            let mass = keep * usage[j] + alpha * cnt;
            usage[j] = mass;
            if b_counts[j] > 0 && mass > 1e-12 {
                let w_new = (alpha * cnt) / mass;
                let w_old = 1.0 - w_new;
                let inv_m = alpha / mass;
                let bs_row = &b_sums[j * dim..(j + 1) * dim];
                let c_row = &mut centroids[j * dim..(j + 1) * dim];
                for d in 0..dim {
                    c_row[d] = (w_old * (c_row[d] as f64) + inv_m * bs_row[d]) as f32;
                }
                l2_normalize_vec_in_place(c_row, 1e-12);
            }
        }

        if (step + 1) % 5 == 0 {
            let mean_u = usage.iter().sum::<f64>() / (k as f64);
            let thresh = 0.1 * mean_u;
            let dead: Vec<usize> = (0..k).filter(|&j| usage[j] < thresh).collect();
            if !dead.is_empty() {
                let mut donors: Vec<usize> = (0..k).filter(|&j| usage[j] >= thresh).collect();
                donors.sort_by(|&a, &b| usage[b].partial_cmp(&usage[a]).unwrap_or(Ordering::Equal));
                let n_split = dead.len().min(donors.len());
                for si in 0..n_split {
                    let src = donors[si];
                    let dst = dead[si];
                    let (mut ca, mut cb) =
                        split_centroid_multiplicative(&centroids[src * dim..(src + 1) * dim], 1e-4);
                    l2_normalize_vec_in_place(&mut ca, 1e-12);
                    l2_normalize_vec_in_place(&mut cb, 1e-12);
                    let half_u = 0.5 * usage[src];
                    usage[src] = half_u;
                    usage[dst] = half_u;
                    centroids[src * dim..(src + 1) * dim].copy_from_slice(&ca);
                    centroids[dst * dim..(dst + 1) * dim].copy_from_slice(&cb);
                }
            }
        }
    }

    let labels = exact_spherical_assign(keys, n, dim, &centroids, k);
    (labels, centroids)
}

pub fn emeans_balanced(
    keys: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    nepochs: f32,
    batch_law: BatchLaw,
    u: f32,
    lower_factor: f32,
    upper_factor: f32,
    seed: u64,
) -> (Vec<i32>, Vec<f32>) {
    if k <= 1 {
        return (vec![0; n], mean_unit_vector(keys, n, dim));
    }
    let total_ep = (nepochs.round() as usize).max(1);
    let polish_ep = ((0.4 * total_ep as f64 + 0.5).floor() as usize).min(total_ep.saturating_sub(1));
    let train_ep = (total_ep - polish_ep).max(1);
    let eff_law = match batch_law {
        BatchLaw::Auto => BatchLaw::Quality,
        other => other,
    };
    let (batch_size, alpha0) =
        resolve_emeans_batch_and_alpha(n, k, train_ep as f64, eff_law, dim);
    let steps_per_pass = (n / batch_size).max(1);
    let train_steps = train_ep * steps_per_pass;
    let polish_steps = polish_ep * steps_per_pass;
    let total_steps = train_steps + polish_steps;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let init_idxs = sample_indices_without_replacement(n, k, &mut rng);
    let mut centroids = gather_rows(keys, dim, &init_idxs);
    let init_usage = 2.0f64.powi(-16);
    let mut usage = vec![init_usage; k];
    let mut c_sq_norms = vec![0.0f32; k];
    for j in 0..k {
        let row = &centroids[j * dim..(j + 1) * dim];
        c_sq_norms[j] = dot_f32(row, row);
    }

    let mut lam = vec![0.0f32; k];
    let mut mu = vec![0.0f32; k];
    let mut bias = vec![0.0f32; k];
    let mut d_scale = 0.0f64;
    let mut d_initialized = false;

    let fair_share = (batch_size as f32) / (k as f32);
    let upper_q = (upper_factor * fair_share).max(1e-6);
    let lower_q = (lower_factor * fair_share).max(1e-6);
    let polish_u = u.min(0.02);

    let mut perm: Vec<usize> = (0..n).collect();
    let mut batch_x = vec![0.0f32; batch_size * dim];
    let mut sims = vec![0.0f32; batch_size * k];
    let mut b_sums = vec![0.0f64; k * dim];
    let mut b_counts = vec![0usize; k];
    let mut assigned = vec![0usize; batch_size];
    let mut runner_up = vec![0usize; batch_size];
    let mut margins = vec![0.0f32; batch_size];
    let mut per_cluster_rows: Vec<Vec<usize>> = vec![Vec::new(); k];

    for ep in 0..total_ep {
        perm.shuffle(&mut rng);
        for s_in_ep in 0..steps_per_pass {
            let step = ep * steps_per_pass + s_in_ep;
            let in_train = step < train_steps;
            let scale = if in_train {
                cosine_scale(step, train_steps)
            } else {
                cosine_scale(step - train_steps, polish_steps)
            };
            let alpha = if in_train { alpha0 * scale } else { 0.0 };
            let eff_u = if in_train { u } else { polish_u };

            let base_off = s_in_ep * batch_size;
            for bi in 0..batch_size {
                let idx = perm[base_off + bi];
                batch_x[bi * dim..(bi + 1) * dim]
                    .copy_from_slice(&keys[idx * dim..(idx + 1) * dim]);
            }
            sgemm_nt_par(&batch_x, &centroids, &mut sims, batch_size, k, dim);

            for v in per_cluster_rows.iter_mut() {
                v.clear();
            }
            for bi in 0..batch_size {
                let row = &sims[bi * k..(bi + 1) * k];
                let mut best_j = 0usize;
                let mut best_v = 2.0 * row[0] - c_sq_norms[0] + bias[0];
                let mut sec_j = 1usize.min(k - 1);
                let mut sec_v = f32::NEG_INFINITY;
                for j in 1..k {
                    let v = 2.0 * row[j] - c_sq_norms[j] + bias[j];
                    if v > best_v {
                        sec_v = best_v;
                        sec_j = best_j;
                        best_v = v;
                        best_j = j;
                    } else if v > sec_v {
                        sec_v = v;
                        sec_j = j;
                    }
                }
                assigned[bi] = best_j;
                runner_up[bi] = sec_j;
                margins[bi] = best_v - sec_v;
                per_cluster_rows[best_j].push(bi);
            }

            let cap = (((2.0 * upper_factor as f64) / scale.max(1e-6))
                .min(1e9)
                * (batch_size as f64)
                / (k as f64))
                .ceil()
                .max(1.0) as usize;
            if cap < batch_size {
                for j in 0..k {
                    if per_cluster_rows[j].len() > cap {
                        per_cluster_rows[j].sort_by(|&a, &b| {
                            margins[b]
                                .partial_cmp(&margins[a])
                                .unwrap_or(Ordering::Equal)
                        });
                        let overflow: Vec<usize> = per_cluster_rows[j].drain(cap..).collect();
                        for bi in overflow {
                            let alt = runner_up[bi];
                            assigned[bi] = alt;
                        }
                    }
                }
            }

            b_sums.fill(0.0);
            b_counts.fill(0);
            let mut sq_dist_sum = 0.0f64;
            for bi in 0..batch_size {
                let j = assigned[bi];
                b_counts[j] += 1;
                let sim_ij = sims[bi * k + j];
                let sq = (1.0 - 2.0 * sim_ij + c_sq_norms[j]).max(0.0) as f64;
                sq_dist_sum += sq;
                if in_train {
                    let dst = &mut b_sums[j * dim..(j + 1) * dim];
                    let src = &batch_x[bi * dim..(bi + 1) * dim];
                    for d in 0..dim {
                        dst[d] += src[d] as f64;
                    }
                }
            }
            let mean_sq = sq_dist_sum / (batch_size as f64);
            if !d_initialized {
                d_scale = mean_sq;
                d_initialized = true;
            } else {
                d_scale = 0.9 * d_scale + 0.1 * mean_sq;
            }

            if in_train && (step + 1) % 5 == 0 {
                let mean_u = usage.iter().sum::<f64>() / (k as f64);
                let thresh = 0.1 * mean_u;
                let dead: Vec<usize> = (0..k).filter(|&j| usage[j] < thresh).collect();
                if !dead.is_empty() {
                    let live_biases: Vec<f32> = (0..k)
                        .filter(|&j| usage[j] >= thresh)
                        .map(|j| bias[j])
                        .collect();
                    let ref_bias = if live_biases.is_empty() {
                        0.0
                    } else {
                        median_f32(&live_biases)
                    };
                    let mut split_targets = Vec::new();
                    for &dj in &dead {
                        if bias[dj] < ref_bias {
                            bias[dj] = ref_bias;
                            if ref_bias >= 0.0 {
                                mu[dj] = ref_bias;
                                lam[dj] = 0.0;
                            } else {
                                mu[dj] = 0.0;
                                lam[dj] = -ref_bias;
                            }
                            usage[dj] = mean_u;
                        } else {
                            split_targets.push(dj);
                        }
                    }
                    if !split_targets.is_empty() {
                        let mut donors: Vec<usize> =
                            (0..k).filter(|&j| usage[j] >= thresh && usage[j] > 0.0).collect();
                        donors.sort_by(|&a, &b| {
                            usage[b].partial_cmp(&usage[a]).unwrap_or(Ordering::Equal)
                        });
                        let n_split = split_targets.len().min(donors.len());
                        for si in 0..n_split {
                            let src = donors[si];
                            let dst = split_targets[si];
                            let (ca, cb) = split_centroid_multiplicative(
                                &centroids[src * dim..(src + 1) * dim],
                                1e-4,
                            );
                            let half_u = 0.5 * usage[src];
                            usage[src] = half_u;
                            usage[dst] = half_u;
                            centroids[src * dim..(src + 1) * dim].copy_from_slice(&ca);
                            centroids[dst * dim..(dst + 1) * dim].copy_from_slice(&cb);
                            c_sq_norms[src] = dot_f32(&ca, &ca);
                            c_sq_norms[dst] = dot_f32(&cb, &cb);
                            lam[dst] = lam[src];
                            mu[dst] = mu[src];
                            bias[dst] = bias[src];
                        }
                    }
                }
            }

            let eta = (eff_u as f64 * d_scale * scale) as f32;
            for j in 0..k {
                let mj = b_counts[j] as f32;
                let hi = (mj - upper_q) / upper_q;
                let lo = (lower_q - mj) / lower_q;
                lam[j] = (lam[j] + eta * hi).max(0.0);
                mu[j] = (mu[j] + eta * lo).max(0.0);
                bias[j] = mu[j] - lam[j];
            }

            if in_train && alpha > 0.0 {
                let keep = 1.0 - alpha;
                for j in 0..k {
                    let cnt = b_counts[j] as f64;
                    let mass = keep * usage[j] + alpha * cnt;
                    usage[j] = mass;
                    if b_counts[j] > 0 && mass > 1e-12 {
                        let w_new = (alpha * cnt) / mass;
                        let w_old = 1.0 - w_new;
                        let inv_m = alpha / mass;
                        let bs_row = &b_sums[j * dim..(j + 1) * dim];
                        let c_row = &mut centroids[j * dim..(j + 1) * dim];
                        for d in 0..dim {
                            c_row[d] = (w_old * (c_row[d] as f64) + inv_m * bs_row[d]) as f32;
                        }
                        c_sq_norms[j] = dot_f32(c_row, c_row);
                    }
                }
            }
            if step + 1 >= total_steps {
                break;
            }
        }
    }

    let chunk_size = 32_768usize.min(n);
    let mut final_sims = vec![0.0f32; chunk_size * k];
    let mut labels = vec![0i32; n];
    let mut start = 0;
    while start < n {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let x_chunk = &keys[start * dim..end * dim];
        let s_slice = &mut final_sims[0..m * k];
        sgemm_nt_par(x_chunk, &centroids, s_slice, m, k, dim);
        for i in 0..m {
            let row = &s_slice[i * k..(i + 1) * k];
            let mut best_j = 0usize;
            let mut best_v = 2.0 * row[0] - c_sq_norms[0] + bias[0];
            for j in 1..k {
                let v = 2.0 * row[j] - c_sq_norms[j] + bias[j];
                if v > best_v {
                    best_v = v;
                    best_j = j;
                }
            }
            labels[start + i] = best_j as i32;
        }
        start = end;
    }

    for j in 0..k {
        l2_normalize_vec_in_place(&mut centroids[j * dim..(j + 1) * dim], 1e-12);
    }
    (labels, centroids)
}

pub struct PartitionParams {
    pub partitioner: PartitionerMode,
    pub balanced: bool,
    pub n_iters: usize,
    pub bias_margin_scale: f32,
    pub emeans_min_n: usize,
    pub emeans_nepochs: f32,
    pub emeans_batch_law: BatchLaw,
    pub emeans_u: f32,
    pub emeans_lower_factor: f32,
    pub emeans_upper_factor: f32,
    pub seed: u64,
}

pub fn partition_vectors(
    keys: &[f32],
    n: usize,
    dim: usize,
    n_clusters: usize,
    params: &PartitionParams,
) -> (Vec<i32>, Vec<f32>, String) {
    let k = n_clusters.min(n);
    if k <= 1 {
        return (vec![0; n], mean_unit_vector(keys, n, dim), "trivial".to_string());
    }
    if k == n {
        return ((0..n as i32).collect(), keys.to_vec(), "trivial".to_string());
    }

    if params.partitioner == PartitionerMode::Lloyd
        || (params.partitioner == PartitionerMode::Auto && !params.balanced)
    {
        let (lbl, c) = fast_spherical_kmeans(keys, n, dim, k, params.n_iters.min(12), params.seed);
        return (lbl, c, "lloyd".to_string());
    }
    if params.partitioner == PartitionerMode::BalancedKmeans {
        let (lbl, c) = balanced_spherical_kmeans(
            keys,
            n,
            dim,
            k,
            params.n_iters,
            params.bias_margin_scale,
            params.seed,
        );
        return (lbl, c, "balanced_kmeans".to_string());
    }

    let min_safe = (k * 4).max(64);
    let use_em =
        n >= min_safe && (params.partitioner != PartitionerMode::Auto || n >= params.emeans_min_n);
    if !use_em {
        if params.balanced {
            let (lbl, c) = balanced_spherical_kmeans(
                keys,
                n,
                dim,
                k,
                params.n_iters,
                params.bias_margin_scale,
                params.seed,
            );
            return (lbl, c, "balanced_kmeans".to_string());
        }
        let (lbl, c) = fast_spherical_kmeans(keys, n, dim, k, params.n_iters.min(12), params.seed);
        return (lbl, c, "lloyd".to_string());
    }

    match params.partitioner {
        PartitionerMode::Auto | PartitionerMode::EmeansSoftband => {
            let (lbl, c) = emeans_balanced(
                keys,
                n,
                dim,
                k,
                params.emeans_nepochs,
                params.emeans_batch_law,
                params.emeans_u,
                params.emeans_lower_factor,
                params.emeans_upper_factor,
                params.seed,
            );
            (lbl, c, "emeans_softband:rust".to_string())
        }
        PartitionerMode::EmeansStrict => {
            let (lbl, c) = emeans_balanced(
                keys,
                n,
                dim,
                k,
                params.emeans_nepochs,
                params.emeans_batch_law,
                params.emeans_u.max(0.02),
                1.0,
                1.0,
                params.seed,
            );
            (lbl, c, "emeans_strict:rust".to_string())
        }
        PartitionerMode::EmeansSpherical => {
            let eff_ep = if params.emeans_nepochs <= 5.0 {
                params.emeans_nepochs
            } else {
                2.5
            };
            let (lbl, c) =
                emeans_spherical(keys, n, dim, k, eff_ep, params.emeans_batch_law, params.seed);
            (lbl, c, "emeans_spherical:rust".to_string())
        }
        PartitionerMode::HybridEmeans => {
            let eff_ep = params.emeans_nepochs.min(2.5);
            let (_, c0) =
                emeans_spherical(keys, n, dim, k, eff_ep, params.emeans_batch_law, params.seed);
            let med_m = estimate_cluster_margin(keys, n, dim, &c0, k, n.min(4096), params.seed);
            let eff_max_bias = (params.bias_margin_scale * med_m).clamp(0.004, 0.06);
            let mut rng = ChaCha8Rng::seed_from_u64(params.seed);
            let (lbl, c) =
                margin_adaptive_dual_refine_inner(keys, n, dim, c0, k, 6, eff_max_bias, &mut rng);
            (lbl, c, "hybrid_emeans:rust".to_string())
        }
        PartitionerMode::BalancedKmeans | PartitionerMode::Lloyd => unreachable!(),
    }
}

pub fn repair_bounded_leaves(
    doc_ids: &[i32],
    keys: &[f32],
    dim: usize,
    lbls: &[i32],
    cents: &[f32],
    k: usize,
    max_leaf_docs: usize,
    min_fill: f32,
) -> Vec<Vec<i32>> {
    let n = doc_ids.len();
    let mut sims = vec![0.0f32; n * k];
    sgemm_nt(keys, cents, &mut sims, n, k, dim);

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
    for (i, &c) in lbls.iter().enumerate() {
        members[c as usize].push(i);
    }

    let min_leaf = ((min_fill * max_leaf_docs as f32).round() as usize).max(2);
    let mut active: Vec<usize> = (0..k).filter(|&c| !members[c].is_empty()).collect();
    active.sort_by_key(|&c| members[c].len());
    let mut active_set: HashSet<usize> = active.iter().copied().collect();
    for c in active {
        if members[c].len() < min_leaf && (active_set.len() - 1) * max_leaf_docs >= n {
            active_set.remove(&c);
            let mut rem: Vec<usize> = active_set.iter().copied().collect();
            rem.sort_unstable();
            let to_move = std::mem::take(&mut members[c]);
            for idx in to_move {
                let row = &sims[idx * k..(idx + 1) * k];
                let mut best_u = rem[0];
                let mut best_v = row[best_u];
                for &u in &rem[1..] {
                    if row[u] > best_v {
                        best_v = row[u];
                        best_u = u;
                    }
                }
                members[best_u].push(idx);
            }
        }
    }

    let mut active_list: Vec<usize> = active_set.into_iter().collect();
    active_list.sort_unstable();

    for _ in 0..(k * 3 + 4) {
        let overfull: Vec<usize> = active_list
            .iter()
            .copied()
            .filter(|&c| members[c].len() > max_leaf_docs)
            .collect();
        if overfull.is_empty() {
            break;
        }
        let has_under = active_list.iter().any(|&u| members[u].len() < max_leaf_docs);
        if !has_under {
            break;
        }
        for c in overfull {
            let excess = members[c].len().saturating_sub(max_leaf_docs);
            if excess == 0 {
                continue;
            }
            let under: Vec<usize> = active_list
                .iter()
                .copied()
                .filter(|&u| members[u].len() < max_leaf_docs)
                .collect();
            if under.is_empty() {
                break;
            }
            let m_list = std::mem::take(&mut members[c]);
            let mut entries: Vec<(f32, usize, usize)> = Vec::with_capacity(m_list.len());
            for &doc_local in &m_list {
                let row = &sims[doc_local * k..(doc_local + 1) * k];
                let s_cur = row[c];
                let mut pref_u = under[0];
                let mut best_alt = row[pref_u];
                for &u in &under[1..] {
                    if row[u] > best_alt {
                        best_alt = row[u];
                        pref_u = u;
                    }
                }
                entries.push((s_cur - best_alt, doc_local, pref_u));
            }
            entries.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
            let mut keep = Vec::new();
            let mut moved = 0usize;
            for (_, doc_local, pref_u) in entries {
                if moved < excess {
                    if members[pref_u].len() < max_leaf_docs {
                        members[pref_u].push(doc_local);
                        moved += 1;
                    } else {
                        let row = &sims[doc_local * k..(doc_local + 1) * k];
                        let mut best_u = None;
                        let mut best_v = f32::NEG_INFINITY;
                        for &u in &active_list {
                            if u != c && members[u].len() < max_leaf_docs && row[u] > best_v {
                                best_v = row[u];
                                best_u = Some(u);
                            }
                        }
                        if let Some(u) = best_u {
                            members[u].push(doc_local);
                            moved += 1;
                        } else {
                            keep.push(doc_local);
                        }
                    }
                } else {
                    keep.push(doc_local);
                }
            }
            members[c] = keep;
        }
    }

    let mut out = Vec::new();
    for &c in &active_list {
        if members[c].is_empty() {
            continue;
        }
        let arr: Vec<i32> = members[c].iter().map(|&i| doc_ids[i]).collect();
        if arr.len() <= max_leaf_docs {
            out.push(arr);
        } else {
            for ch in arr.chunks(max_leaf_docs) {
                out.push(ch.to_vec());
            }
        }
    }
    out
}

pub fn tiered_bounded_leaves(
    doc_ids: &[i32],
    keys: &[f32],
    dim: usize,
    max_leaf_docs: usize,
    target_fill: f32,
    min_fill: f32,
    params: &PartitionParams,
) -> Vec<Vec<i32>> {
    let n = doc_ids.len();
    if n <= max_leaf_docs {
        return vec![doc_ids.to_vec()];
    }
    let eff_target = ((max_leaf_docs as f32) * target_fill.clamp(0.50, 0.94)).max(1.0);
    let mut k = ((n as f32) / eff_target).ceil().max(2.0) as usize;
    while k * max_leaf_docs < n {
        k += 1;
    }
    let leaf_params = PartitionParams {
        partitioner: params.partitioner,
        balanced: true,
        n_iters: 14,
        bias_margin_scale: params.bias_margin_scale,
        emeans_min_n: params.emeans_min_n,
        emeans_nepochs: params.emeans_nepochs,
        emeans_batch_law: params.emeans_batch_law,
        emeans_u: params.emeans_u,
        emeans_lower_factor: params.emeans_lower_factor,
        emeans_upper_factor: params.emeans_upper_factor,
        seed: params.seed,
    };
    let (lbls, cents, _) = partition_vectors(keys, n, dim, k, &leaf_params);
    repair_bounded_leaves(doc_ids, keys, dim, &lbls, &cents, k, max_leaf_docs, min_fill)
}

pub fn split_to_bounded_leaves(
    doc_ids: &[i32],
    keys: &[f32],
    dim: usize,
    max_leaf_docs: usize,
    seed: u64,
) -> Vec<Vec<i32>> {
    let n = doc_ids.len();
    if n <= max_leaf_docs {
        return vec![doc_ids.to_vec()];
    }
    let denom = ((max_leaf_docs as f32 * 0.80) as usize).max(1);
    let target_k = ((n + denom - 1) / denom).max(2).min(n);
    let (lbls, _) = fast_spherical_kmeans(keys, n, dim, target_k, 8, seed);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); target_k];
    for (i, &c) in lbls.iter().enumerate() {
        groups[c as usize].push(i);
    }
    let mut out = Vec::new();
    for (gi, grp) in groups.into_iter().enumerate() {
        if grp.is_empty() {
            continue;
        }
        if grp.len() <= max_leaf_docs {
            out.push(grp.iter().map(|&i| doc_ids[i]).collect());
        } else if grp.len() == n {
            for ch in grp.chunks(max_leaf_docs) {
                out.push(ch.iter().map(|&i| doc_ids[i]).collect());
            }
        } else {
            let sub_ids: Vec<i32> = grp.iter().map(|&i| doc_ids[i]).collect();
            let sub_keys = gather_rows(keys, dim, &grp);
            out.extend(split_to_bounded_leaves(
                &sub_ids,
                &sub_keys,
                dim,
                max_leaf_docs,
                seed + (gi as u64) * 17 + 3,
            ));
        }
    }
    out
}

pub fn assign_with_overlap(
    keys: &[f32],
    n: usize,
    dim: usize,
    centroids: &[f32],
    k: usize,
    labels: &[i32],
    overlap_ratio: f32,
) -> Vec<Vec<i32>> {
    let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); k];
    for i in 0..n {
        buckets[labels[i] as usize].push(i as i32);
    }
    if overlap_ratio >= 1.0 || k <= 1 {
        return buckets;
    }
    let chunk_size = 32_768usize.min(n);
    let mut sims = vec![0.0f32; chunk_size * k];
    let mut start = 0;
    while start < n {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let x_chunk = &keys[start * dim..end * dim];
        let s_slice = &mut sims[0..m * k];
        sgemm_nt(x_chunk, centroids, s_slice, m, k, dim);
        for i in 0..m {
            let row = &s_slice[i * k..(i + 1) * k];
            let mut top1_v = f32::NEG_INFINITY;
            let mut top1_j = 0usize;
            let mut top2_v = f32::NEG_INFINITY;
            let mut top2_j = 0usize;
            for j in 0..k {
                let v = row[j];
                if v > top1_v {
                    top2_v = top1_v;
                    top2_j = top1_j;
                    top1_v = v;
                    top1_j = j;
                } else if v > top2_v {
                    top2_v = v;
                    top2_j = j;
                }
            }
            if top1_v > 0.0 && top2_v >= top1_v * overlap_ratio {
                let prim = labels[start + i] as usize;
                let alt = if top1_j == prim { top2_j } else { top1_j };
                buckets[alt].push((start + i) as i32);
            }
        }
        start = end;
    }
    buckets
}

pub fn assign_root_by_cosine_margin(
    keys: &[f32],
    n: usize,
    dim: usize,
    centroids: &[f32],
    k: usize,
    labels: &[i32],
    target_overlap: f32,
) -> (Vec<Vec<i32>>, f32) {
    let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); k];
    for i in 0..n {
        buckets[labels[i] as usize].push(i as i32);
    }
    if k <= 1 || target_overlap <= 1.0 {
        return (buckets, 0.0);
    }
    let mut margins = vec![0.0f32; n];
    let mut alt_labels = vec![0usize; n];
    let chunk_size = 32_768usize.min(n);
    let mut sims = vec![0.0f32; chunk_size * k];
    let mut start = 0;
    while start < n {
        let end = (start + chunk_size).min(n);
        let m = end - start;
        let x_chunk = &keys[start * dim..end * dim];
        let s_slice = &mut sims[0..m * k];
        sgemm_nt(x_chunk, centroids, s_slice, m, k, dim);
        for i in 0..m {
            let prim = labels[start + i] as usize;
            let row = &s_slice[i * k..(i + 1) * k];
            let s_prim = row[prim];
            let mut best_alt = f32::NEG_INFINITY;
            let mut idx_alt = 0usize;
            for j in 0..k {
                if j == prim {
                    continue;
                }
                if row[j] > best_alt {
                    best_alt = row[j];
                    idx_alt = j;
                }
            }
            margins[start + i] = s_prim - best_alt;
            alt_labels[start + i] = idx_alt;
        }
        start = end;
    }
    let frac = (target_overlap - 1.0).clamp(0.0, 1.0);
    let eff_tau = quantile_linear(&margins, frac);
    for i in 0..n {
        if margins[i] <= eff_tau {
            buckets[alt_labels[i]].push(i as i32);
        }
    }
    (buckets, eff_tau)
}

pub fn add_leaf_margin_overlap_in_branch(
    chunks: Vec<Vec<i32>>,
    all_keys: &[f32],
    dim: usize,
    max_leaf_docs: usize,
    tau_leaf: Option<f32>,
) -> Vec<Vec<i32>> {
    let n_l = chunks.len();
    if n_l <= 1 {
        return chunks;
    }
    let mut cents = vec![0.0f32; n_l * dim];
    let mut leaf_sets: Vec<HashSet<i32>> = Vec::with_capacity(n_l);
    for (li, arr) in chunks.iter().enumerate() {
        let mut s = HashSet::with_capacity(arr.len());
        let dst = &mut cents[li * dim..(li + 1) * dim];
        for &di in arr {
            s.insert(di);
            let row = &all_keys[(di as usize) * dim..(di as usize + 1) * dim];
            for d in 0..dim {
                dst[d] += row[d];
            }
        }
        if !arr.is_empty() {
            let inv = 1.0 / (arr.len() as f32);
            for x in dst.iter_mut() {
                *x *= inv;
            }
            l2_normalize_vec_in_place(dst, 1e-12);
        }
        leaf_sets.push(s);
    }

    let mut cand_triples: Vec<(f32, i32, usize)> = Vec::new();
    let mut all_margins: Vec<f32> = Vec::new();
    for (li, arr) in chunks.iter().enumerate() {
        if arr.is_empty() {
            continue;
        }
        for &di in arr {
            let row = &all_keys[(di as usize) * dim..(di as usize + 1) * dim];
            let s_prim = dot_f32(row, &cents[li * dim..(li + 1) * dim]);
            let mut best_alt = f32::NEG_INFINITY;
            let mut alt_l = 0usize;
            for lj in 0..n_l {
                if lj == li {
                    continue;
                }
                let s = dot_f32(row, &cents[lj * dim..(lj + 1) * dim]);
                if s > best_alt {
                    best_alt = s;
                    alt_l = lj;
                }
            }
            let margin = s_prim - best_alt;
            all_margins.push(margin);
            if !leaf_sets[alt_l].contains(&di) {
                cand_triples.push((margin, di, alt_l));
            }
        }
    }
    if cand_triples.is_empty() {
        return chunks;
    }
    cand_triples.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
    let max_add: usize = chunks
        .iter()
        .map(|a| max_leaf_docs.saturating_sub(a.len()))
        .sum();
    let eff_tau = match tau_leaf {
        Some(t) => t,
        None => {
            let med_m = if all_margins.is_empty() {
                0.05
            } else {
                median_f32(&all_margins)
            };
            (2.0 * med_m).clamp(0.025, 0.14)
        }
    };

    let mut out = chunks;
    let mut added = 0usize;
    for (margin_v, di, alt_l) in cand_triples {
        if added >= max_add || margin_v > eff_tau {
            break;
        }
        if out[alt_l].len() >= max_leaf_docs || leaf_sets[alt_l].contains(&di) {
            continue;
        }
        out[alt_l].push(di);
        leaf_sets[alt_l].insert(di);
        added += 1;
    }
    out
}

pub fn fit_prototypes(keys: &[f32], n: usize, dim: usize, n_protos: usize, seed: u64) -> (Vec<f32>, usize) {
    if n == 0 {
        return (Vec::new(), 0);
    }
    if n_protos <= 1 || n == 1 {
        return (mean_unit_vector(keys, n, dim), 1);
    }
    let p = n_protos.min(n);
    if n <= p {
        let mut out = keys.to_vec();
        for i in 0..n {
            l2_normalize_vec_in_place(&mut out[i * dim..(i + 1) * dim], 1e-12);
        }
        return (out, n);
    }
    let (_, bp) = fast_spherical_kmeans(keys, n, dim, p, 6, seed);
    (bp, p)
}

pub fn gather_doc_keys(all_keys: &[f32], dim: usize, doc_ids: &[i32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(doc_ids.len() * dim);
    for &di in doc_ids {
        let idx = di as usize;
        out.extend_from_slice(&all_keys[idx * dim..(idx + 1) * dim]);
    }
    out
}

pub fn normalize_mean_of_rows(rows: &[f32], n: usize, dim: usize) -> Vec<f32> {
    if n == 0 {
        return vec![0.0f32; dim];
    }
    let mut acc = vec![0.0f32; dim];
    for i in 0..n {
        let r = &rows[i * dim..(i + 1) * dim];
        for d in 0..dim {
            acc[d] += r[d];
        }
    }
    let inv = 1.0 / (n as f32);
    for x in acc.iter_mut() {
        *x *= inv;
    }
    l2_normalize_vec(&acc, 1e-12)
}

pub fn group_indices_by_label(labels: &[i32], k: usize) -> Vec<Vec<usize>> {
    let mut map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (i, &c) in labels.iter().enumerate() {
        map.entry(c as usize).or_default().push(i);
    }
    (0..k).map(|c| map.remove(&c).unwrap_or_default()).collect()
}
