use crate::config::{SparseProtoMode, SparseScalpelMode};
use crate::error::{HtMemError, Result};
use std::cmp::Ordering;
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub indptr: Vec<usize>,
    pub indices: Vec<u32>,
    pub data: Vec<f32>,
}

impl CsrMatrix {
    pub fn empty(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            indptr: vec![0; n_rows + 1],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }

    pub fn from_parts(
        n_rows: usize,
        n_cols: usize,
        indptr: Vec<usize>,
        indices: Vec<u32>,
        data: Vec<f32>,
    ) -> Result<Self> {
        if indptr.len() != n_rows + 1 {
            return Err(HtMemError::InvalidArgument(format!(
                "indptr length {} != n_rows + 1 ({})",
                indptr.len(),
                n_rows + 1
            )));
        }
        if indices.len() != data.len() {
            return Err(HtMemError::InvalidArgument(
                "CSR indices and data length mismatch".to_string(),
            ));
        }
        if *indptr.last().unwrap_or(&0) != data.len() {
            return Err(HtMemError::InvalidArgument(
                "CSR indptr last entry != nnz".to_string(),
            ));
        }
        Ok(Self {
            n_rows,
            n_cols,
            indptr,
            indices,
            data,
        })
    }

    pub fn from_rows(n_cols: usize, rows: &[Vec<(u32, f32)>]) -> Self {
        let n_rows = rows.len();
        let mut indptr = Vec::with_capacity(n_rows + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for row in rows {
            let mut pairs = row.clone();
            pairs.sort_by_key(|&(c, _)| c);
            for (c, v) in pairs {
                indices.push(c);
                data.push(v);
            }
            indptr.push(indices.len());
        }
        Self {
            n_rows,
            n_cols,
            indptr,
            indices,
            data,
        }
    }

    pub fn row_slice(&self, row: usize) -> (&[u32], &[f32]) {
        let s = self.indptr[row];
        let e = self.indptr[row + 1];
        (&self.indices[s..e], &self.data[s..e])
    }

    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    pub fn nbytes(&self) -> usize {
        self.data.len() * std::mem::size_of::<f32>()
            + self.indices.len() * std::mem::size_of::<u32>()
            + self.indptr.len() * std::mem::size_of::<usize>()
    }

    #[inline]
    pub fn row_dot_dense(&self, row: usize, q_buf: &[f32]) -> f32 {
        let (cols, vals) = self.row_slice(row);
        let mut acc = 0.0f32;
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            acc += v * q_buf[c as usize];
        }
        acc
    }

    pub fn dot_dense(&self, q_buf: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.n_rows];
        for r in 0..self.n_rows {
            out[r] = self.row_dot_dense(r, q_buf);
        }
        out
    }

    pub fn dot_dense_into(&self, q_buf: &[f32], out: &mut [f32]) {
        for r in 0..self.n_rows {
            out[r] = self.row_dot_dense(r, q_buf);
        }
    }

    pub fn select_rows(&self, row_ids: &[usize]) -> Self {
        let mut indptr = Vec::with_capacity(row_ids.len() + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for &r in row_ids {
            let (cols, vals) = self.row_slice(r);
            indices.extend_from_slice(cols);
            data.extend_from_slice(vals);
            indptr.push(indices.len());
        }
        Self {
            n_rows: row_ids.len(),
            n_cols: self.n_cols,
            indptr,
            indices,
            data,
        }
    }

    pub fn vstack(&self, other: &Self) -> Result<Self> {
        if self.n_cols != other.n_cols {
            return Err(HtMemError::InvalidArgument(format!(
                "CSR column mismatch: {} vs {}",
                self.n_cols, other.n_cols
            )));
        }
        let n_rows = self.n_rows + other.n_rows;
        let mut indptr = Vec::with_capacity(n_rows + 1);
        indptr.extend_from_slice(&self.indptr);
        let offset = self.indices.len();
        for &p in &other.indptr[1..] {
            indptr.push(offset + p);
        }
        let mut indices = Vec::with_capacity(self.indices.len() + other.indices.len());
        indices.extend_from_slice(&self.indices);
        indices.extend_from_slice(&other.indices);
        let mut data = Vec::with_capacity(self.data.len() + other.data.len());
        data.extend_from_slice(&self.data);
        data.extend_from_slice(&other.data);
        Ok(Self {
            n_rows,
            n_cols: self.n_cols,
            indptr,
            indices,
            data,
        })
    }

    pub fn l2_normalize_rows(&self, eps: f32) -> Self {
        let mut out = self.clone();
        for r in 0..out.n_rows {
            let s = out.indptr[r];
            let e = out.indptr[r + 1];
            let sq: f32 = out.data[s..e].iter().map(|&v| v * v).sum();
            let nrm = sq.sqrt();
            if nrm > eps {
                let inv = 1.0 / nrm;
                for v in &mut out.data[s..e] {
                    *v *= inv;
                }
            } else {
                for v in &mut out.data[s..e] {
                    *v = 0.0;
                }
            }
        }
        out
    }

    pub fn prune_topk(&self, top_k: usize) -> Self {
        if top_k == 0 || self.n_cols <= top_k {
            return self.clone();
        }
        let mut indptr = Vec::with_capacity(self.n_rows + 1);
        indptr.push(0);
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..self.n_rows {
            let (cols, vals) = self.row_slice(r);
            if cols.len() <= top_k {
                let mut pairs: Vec<(u32, f32)> =
                    cols.iter().copied().zip(vals.iter().copied()).collect();
                pairs.sort_by_key(|&(c, _)| c);
                for (c, v) in pairs {
                    indices.push(c);
                    data.push(v);
                }
            } else {
                let mut pairs: Vec<(u32, f32)> =
                    cols.iter().copied().zip(vals.iter().copied()).collect();
                pairs.select_nth_unstable_by(top_k - 1, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
                });
                pairs.truncate(top_k);
                pairs.sort_by_key(|&(c, _)| c);
                for (c, v) in pairs {
                    indices.push(c);
                    data.push(v);
                }
            }
            indptr.push(indices.len());
        }
        Self {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            indptr,
            indices,
            data,
        }
    }
}

fn csr_group_mean(mat: &CsrMatrix, groups: &[Vec<i32>], top_k: usize) -> CsrMatrix {
    let mut indptr = Vec::with_capacity(groups.len() + 1);
    indptr.push(0);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    let mut acc: HashMap<u32, f32> = HashMap::new();

    for group in groups {
        if group.is_empty() {
            indptr.push(indices.len());
            continue;
        }
        acc.clear();
        let inv = 1.0 / (group.len() as f32);
        for &di in group {
            let (cols, vals) = mat.row_slice(di as usize);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                *acc.entry(c).or_insert(0.0) += v * inv;
            }
        }
        let mut pairs: Vec<(u32, f32)> = acc.drain().collect();
        if top_k > 0 && pairs.len() > top_k {
            pairs.select_nth_unstable_by(top_k - 1, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
            });
            pairs.truncate(top_k);
        }
        pairs.sort_by_key(|&(c, _)| c);
        let nrm = pairs.iter().map(|&(_, v)| v * v).sum::<f32>().sqrt();
        if nrm > 1e-12 {
            let inv_n = 1.0 / nrm;
            for (c, v) in pairs {
                indices.push(c);
                data.push(v * inv_n);
            }
        } else {
            for (c, _) in pairs {
                indices.push(c);
                data.push(0.0);
            }
        }
        indptr.push(indices.len());
    }
    CsrMatrix {
        n_rows: groups.len(),
        n_cols: mat.n_cols,
        indptr,
        indices,
        data,
    }
}

fn csr_group_max(mat: &CsrMatrix, groups: &[Vec<i32>], top_k: usize) -> CsrMatrix {
    let mut indptr = Vec::with_capacity(groups.len() + 1);
    indptr.push(0);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    let mut acc: HashMap<u32, f32> = HashMap::new();

    for group in groups {
        if group.is_empty() {
            indptr.push(indices.len());
            continue;
        }
        acc.clear();
        for &di in group {
            let (cols, vals) = mat.row_slice(di as usize);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                acc.entry(c)
                    .and_modify(|cur| {
                        if v > *cur {
                            *cur = v;
                        }
                    })
                    .or_insert(v);
            }
        }
        let mut pairs: Vec<(u32, f32)> = acc.drain().collect();
        if top_k > 0 && pairs.len() > top_k {
            pairs.select_nth_unstable_by(top_k - 1, |a, b| {
                b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
            });
            pairs.truncate(top_k);
        }
        pairs.sort_by_key(|&(c, _)| c);
        let nrm = pairs.iter().map(|&(_, v)| v * v).sum::<f32>().sqrt();
        if nrm > 1e-12 {
            let inv_n = 1.0 / nrm;
            for (c, v) in pairs {
                indices.push(c);
                data.push(v * inv_n);
            }
        } else {
            for (c, v) in pairs {
                indices.push(c);
                data.push(v);
            }
        }
        indptr.push(indices.len());
    }
    CsrMatrix {
        n_rows: groups.len(),
        n_cols: mat.n_cols,
        indptr,
        indices,
        data,
    }
}

pub fn build_sparse_group_prototypes(
    mat: &CsrMatrix,
    groups: &[Vec<i32>],
    top_k: usize,
    mode: SparseProtoMode,
) -> CsrMatrix {
    match mode {
        SparseProtoMode::Mean => csr_group_mean(mat, groups, top_k),
        SparseProtoMode::Max => csr_group_max(mat, groups, top_k),
        SparseProtoMode::Blend => {
            let p_mean = csr_group_mean(mat, groups, top_k);
            let p_max = csr_group_max(mat, groups, top_k);
            let mut indptr = Vec::with_capacity(groups.len() + 1);
            indptr.push(0);
            let mut indices = Vec::new();
            let mut data = Vec::new();
            let mut acc: HashMap<u32, f32> = HashMap::new();
            for r in 0..groups.len() {
                acc.clear();
                let (mc, mv) = p_mean.row_slice(r);
                for (&c, &v) in mc.iter().zip(mv.iter()) {
                    *acc.entry(c).or_insert(0.0) += 0.55 * v;
                }
                let (xc, xv) = p_max.row_slice(r);
                for (&c, &v) in xc.iter().zip(xv.iter()) {
                    *acc.entry(c).or_insert(0.0) += 0.45 * v;
                }
                let mut pairs: Vec<(u32, f32)> = acc.drain().collect();
                if top_k > 0 && pairs.len() > top_k {
                    pairs.select_nth_unstable_by(top_k - 1, |a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
                    });
                    pairs.truncate(top_k);
                }
                pairs.sort_by_key(|&(c, _)| c);
                let nrm = pairs.iter().map(|&(_, v)| v * v).sum::<f32>().sqrt();
                let inv_n = if nrm > 1e-12 { 1.0 / nrm } else { 0.0 };
                for (c, v) in pairs {
                    indices.push(c);
                    data.push(v * inv_n);
                }
                indptr.push(indices.len());
            }
            CsrMatrix {
                n_rows: groups.len(),
                n_cols: mat.n_cols,
                indptr,
                indices,
                data,
            }
        }
    }
}

pub fn build_leaf_sparse_csr(
    doc_sparse: &CsrMatrix,
    doc_ids: &[i32],
    scalpel_mode: SparseScalpelMode,
    local_idf_gamma: f32,
) -> CsrMatrix {
    let cnt = doc_ids.len();
    let v_dim = doc_sparse.n_cols;
    if cnt == 0 {
        return CsrMatrix::empty(0, v_dim);
    }

    let mut out_indptr = Vec::with_capacity(cnt + 1);
    out_indptr.push(0);
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for &di in doc_ids {
        let (rc, rv) = doc_sparse.row_slice(di as usize);
        cols.extend_from_slice(rc);
        vals.extend_from_slice(rv);
        out_indptr.push(cols.len());
    }
    if cols.is_empty() || scalpel_mode == SparseScalpelMode::None || local_idf_gamma <= 0.0 || cnt <= 1 {
        return CsrMatrix {
            n_rows: cnt,
            n_cols: v_dim,
            indptr: out_indptr,
            indices: cols,
            data: vals,
        };
    }

    let cnt_f = cnt as f32;
    match scalpel_mode {
        SparseScalpelMode::None => unreachable!(),
        SparseScalpelMode::Residual => {
            let mut sums: HashMap<u32, f32> = HashMap::new();
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                *sums.entry(c).or_insert(0.0) += v;
            }
            let mut new_indptr = Vec::with_capacity(cnt + 1);
            new_indptr.push(0);
            let mut new_cols = Vec::with_capacity(cols.len());
            let mut new_vals = Vec::with_capacity(vals.len());
            for r in 0..cnt {
                let s = out_indptr[r];
                let e = out_indptr[r + 1];
                for i in s..e {
                    let c = cols[i];
                    let mean_v = sums[&c] / cnt_f;
                    let nv = vals[i] - local_idf_gamma * mean_v;
                    if nv > 1e-6 {
                        new_cols.push(c);
                        new_vals.push(nv);
                    }
                }
                new_indptr.push(new_cols.len());
            }
            CsrMatrix {
                n_rows: cnt,
                n_cols: v_dim,
                indptr: new_indptr,
                indices: new_cols,
                data: new_vals,
            }
        }
        SparseScalpelMode::LocalIdf => {
            let mut df: HashMap<u32, usize> = HashMap::new();
            for &c in &cols {
                *df.entry(c).or_insert(0) += 1;
            }
            let max_idf = (1.0 + cnt_f / 2.0).ln().max(1e-6);
            for i in 0..vals.len() {
                let d_cnt = df[&cols[i]] as f32;
                let raw_idf = (1.0 + cnt_f / (1.0 + d_cnt)).ln();
                let mult = (raw_idf / max_idf).clamp(1e-4, 2.0).powf(local_idf_gamma);
                vals[i] *= mult;
            }
            CsrMatrix {
                n_rows: cnt,
                n_cols: v_dim,
                indptr: out_indptr,
                indices: cols,
                data: vals,
            }
        }
        SparseScalpelMode::LocalIdfLift => {
            let mut df: HashMap<u32, usize> = HashMap::new();
            for &c in &cols {
                *df.entry(c).or_insert(0) += 1;
            }
            let denom = cnt_f.max(2.0).ln();
            for i in 0..vals.len() {
                let d_cnt = (df[&cols[i]] as f32).max(1.0);
                let rarity = (cnt_f / d_cnt).max(1.0).ln() / denom;
                let mult = 1.0 + local_idf_gamma * rarity;
                vals[i] *= mult;
            }
            CsrMatrix {
                n_rows: cnt,
                n_cols: v_dim,
                indptr: out_indptr,
                indices: cols,
                data: vals,
            }
        }
    }
}

pub fn compute_sparse_query_stats(q_csr: &CsrMatrix) -> Vec<[f32; 5]> {
    let mut out = vec![[0.0f32; 5]; q_csr.n_rows];
    for qi in 0..q_csr.n_rows {
        let (_, vals) = q_csr.row_slice(qi);
        let nnz = vals.len();
        if nnz == 0 {
            continue;
        }
        let mut v_sum = 0.0f64;
        let mut max_w = 0.0f32;
        let mut sq_sum = 0.0f64;
        for &v in vals {
            let vp = v.max(0.0);
            v_sum += vp as f64;
            if vp > max_w {
                max_w = vp;
            }
            sq_sum += (vp as f64) * (vp as f64);
        }
        if v_sum <= 1e-12 {
            continue;
        }
        let l2 = sq_sum.sqrt() as f32;
        let mut ent = 0.0f64;
        for &v in vals {
            let vp = v.max(0.0) as f64;
            let p = vp / v_sum;
            ent -= p * p.max(1e-12).ln();
        }
        let ent_norm = (ent / (nnz.max(2) as f64).ln()) as f32;
        out[qi][0] = (nnz as f32).ln_1p() / 5.0;
        out[qi][1] = max_w / 3.0;
        out[qi][2] = l2.ln_1p() / 3.0;
        out[qi][3] = ent_norm;
        out[qi][4] = max_w / (v_sum as f32);
    }
    out
}
