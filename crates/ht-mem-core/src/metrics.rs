use crate::error::{HtMemError, Result};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Default)]
pub struct RetrievalMetrics {
    pub mrr_at_10: f64,
    pub all_gold_at_10: f64,
    pub ndcg: HashMap<usize, f64>,
    pub recall: HashMap<usize, f64>,
}

pub fn evaluate_rankings(
    rankings: &HashMap<String, Vec<String>>,
    qrels: &HashMap<String, HashMap<String, i32>>,
    ks: &[usize],
) -> RetrievalMetrics {
    let mut ndcg_lists: HashMap<usize, Vec<f64>> = ks.iter().map(|&k| (k, Vec::new())).collect();
    let mut recall_lists: HashMap<usize, Vec<f64>> = ks.iter().map(|&k| (k, Vec::new())).collect();
    let mut mrr10 = Vec::new();
    let mut all_gold = Vec::new();

    for (qid, rel_map) in qrels {
        let pos_rel: HashMap<&str, i32> = rel_map
            .iter()
            .filter(|(_, &r)| r > 0)
            .map(|(d, &r)| (d.as_str(), r))
            .collect();
        if pos_rel.is_empty() {
            continue;
        }
        let ranked = rankings.get(qid).map(|v| v.as_slice()).unwrap_or(&[]);
        let mut ideal_rels: Vec<i32> = pos_rel.values().copied().collect();
        ideal_rels.sort_unstable_by(|a, b| b.cmp(a));

        let mut rr = 0.0;
        for (idx, doc_id) in ranked.iter().take(10).enumerate() {
            if pos_rel.contains_key(doc_id.as_str()) {
                rr = 1.0 / (idx as f64 + 1.0);
                break;
            }
        }
        mrr10.push(rr);

        let top10: HashSet<&str> = ranked.iter().take(10).map(|s| s.as_str()).collect();
        let all_hit = pos_rel.keys().all(|k| top10.contains(k));
        all_gold.push(if all_hit { 1.0 } else { 0.0 });

        for &k in ks {
            let mut dcg = 0.0;
            let mut hits = 0usize;
            for (idx, doc_id) in ranked.iter().take(k).enumerate() {
                if let Some(&rel) = pos_rel.get(doc_id.as_str()) {
                    dcg += (2.0f64.powi(rel) - 1.0) / (idx as f64 + 2.0).log2();
                    hits += 1;
                }
            }
            let idcg: f64 = ideal_rels
                .iter()
                .take(k)
                .enumerate()
                .map(|(idx, &r)| (2.0f64.powi(r) - 1.0) / (idx as f64 + 2.0).log2())
                .sum();
            ndcg_lists
                .get_mut(&k)
                .unwrap()
                .push(if idcg > 0.0 { dcg / idcg } else { 0.0 });
            recall_lists
                .get_mut(&k)
                .unwrap()
                .push(hits as f64 / pos_rel.len() as f64);
        }
    }

    let mean = |xs: &[f64]| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        }
    };

    let mut out = RetrievalMetrics {
        mrr_at_10: mean(&mrr10),
        all_gold_at_10: mean(&all_gold),
        ndcg: HashMap::new(),
        recall: HashMap::new(),
    };
    for &k in ks {
        out.ndcg.insert(k, mean(&ndcg_lists[&k]));
        out.recall.insert(k, mean(&recall_lists[&k]));
    }
    out
}

pub fn assert_zero_leakage<S: AsRef<str>>(
    train_qids: &[S],
    train_texts: &[S],
    test_qids: &[S],
    test_texts: &[S],
    val_qids: Option<&[S]>,
    val_texts: Option<&[S]>,
) -> Result<()> {
    let te_ids: HashSet<&str> = test_qids.iter().map(|s| s.as_ref()).collect();
    let te_norm: HashSet<String> = test_texts.iter().map(|s| s.as_ref().trim().to_lowercase()).collect();
    let tr_ids: HashSet<&str> = train_qids.iter().map(|s| s.as_ref()).collect();
    let tr_norm: HashSet<String> = train_texts.iter().map(|s| s.as_ref().trim().to_lowercase()).collect();

    let id_ov = tr_ids.intersection(&te_ids).count();
    if id_ov > 0 {
        return Err(HtMemError::Leakage(format!(
            "query ID leakage between train and test: {id_ov}"
        )));
    }
    let tx_ov = tr_norm.intersection(&te_norm).count();
    if tx_ov > 0 {
        return Err(HtMemError::Leakage(format!(
            "query text leakage between train and test: {tx_ov}"
        )));
    }
    if let (Some(vq), Some(vt)) = (val_qids, val_texts) {
        let va_ids: HashSet<&str> = vq.iter().map(|s| s.as_ref()).collect();
        let va_norm: HashSet<String> = vt.iter().map(|s| s.as_ref().trim().to_lowercase()).collect();
        let v_te_id = va_ids.intersection(&te_ids).count();
        if v_te_id > 0 {
            return Err(HtMemError::Leakage(format!(
                "query ID leakage between val and test: {v_te_id}"
            )));
        }
        let v_te_tx = va_norm.intersection(&te_norm).count();
        if v_te_tx > 0 {
            return Err(HtMemError::Leakage(format!(
                "query text leakage between val and test: {v_te_tx}"
            )));
        }
        let tr_va_id = tr_ids.intersection(&va_ids).count();
        if tr_va_id > 0 {
            return Err(HtMemError::Leakage(format!(
                "query ID overlap between train and val: {tr_va_id}"
            )));
        }
    }
    Ok(())
}
