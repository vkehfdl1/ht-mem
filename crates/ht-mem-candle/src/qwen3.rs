use crate::bert::{CandleDeviceKind, PoolingMode};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{embedding, linear_no_bias, ops::{silu, softmax_last_dim}, Embedding, Linear, VarBuilder};
use ht_mem::math::l2_normalize_vec_in_place;
use ht_mem::{DenseQueryEncoder, EncodedQuery, HtMemBundle, HtMemError, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

fn default_rms_norm_eps() -> f64 {
    1e-6
}

fn default_rope_theta() -> f64 {
    1_000_000.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
}

impl Qwen3Config {
    pub fn resolved_head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    pub fn resolved_pad_token_id(&self) -> u32 {
        self.pad_token_id.unwrap_or(151643)
    }
}

struct RmsNormLayer {
    weight: Tensor,
    eps: f64,
}

impl RmsNormLayer {
    fn load(size: usize, eps: f64, vb: VarBuilder) -> candle_core::Result<Self> {
        let weight = vb.get(size, "weight")?;
        Ok(Self { weight, eps })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let x_dtype = x.dtype();
        let x_f = x.to_dtype(DType::F32)?;
        let mean_sq = x_f.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
        let denom = (mean_sq + self.eps)?.sqrt()?;
        let normed = x_f.broadcast_div(&denom)?;
        let w = self.weight.to_dtype(DType::F32)?;
        normed.broadcast_mul(&w)?.to_dtype(x_dtype)
    }
}

struct Qwen3Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNormLayer,
    k_norm: RmsNormLayer,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl Qwen3Attention {
    fn load(vb: VarBuilder, cfg: &Qwen3Config) -> candle_core::Result<Self> {
        let head_dim = cfg.resolved_head_dim();
        let q_out = cfg.num_attention_heads * head_dim;
        let kv_out = cfg.num_key_value_heads * head_dim;
        let q_proj = linear_no_bias(cfg.hidden_size, q_out, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(cfg.hidden_size, kv_out, vb.pp("k_proj"))?;
        let v_proj = linear_no_bias(cfg.hidden_size, kv_out, vb.pp("v_proj"))?;
        let o_proj = linear_no_bias(q_out, cfg.hidden_size, vb.pp("o_proj"))?;
        let q_norm = RmsNormLayer::load(head_dim, cfg.rms_norm_eps, vb.pp("q_norm"))?;
        let k_norm = RmsNormLayer::load(head_dim, cfg.rms_norm_eps, vb.pp("k_norm"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_norm,
            k_norm,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> candle_core::Result<Tensor> {
        let d = x.dim(candle_core::D::Minus1)?;
        let half = d / 2;
        let x1 = x.narrow(candle_core::D::Minus1, 0, half)?;
        let x2 = x.narrow(candle_core::D::Minus1, half, half)?;
        let neg_x2 = x2.neg()?;
        let rotated = Tensor::cat(&[&neg_x2, &x1], candle_core::D::Minus1)?;
        x.broadcast_mul(cos)?.add(&rotated.broadcast_mul(sin)?)
    }

    fn repeat_kv(&self, x: Tensor) -> candle_core::Result<Tensor> {
        let n_rep = self.num_heads / self.num_kv_heads;
        if n_rep == 1 {
            return Ok(x);
        }
        let (b, kv_h, s, hd) = x.dims4()?;
        x.unsqueeze(2)?
            .expand((b, kv_h, n_rep, s, hd))?
            .reshape((b, kv_h * n_rep, s, hd))
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let q = self
            .q_proj
            .forward(x)?
            .reshape((b, s, self.num_heads, self.head_dim))?;
        let q = self.q_norm.forward(&q)?.transpose(1, 2)?.contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?;
        let k = self.k_norm.forward(&k)?.transpose(1, 2)?.contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape((b, s, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let q = Self::apply_rope(&q, cos, sin)?;
        let k = Self::apply_rope(&k, cos, sin)?;
        let k = self.repeat_kv(k)?.contiguous()?;
        let v = self.repeat_kv(v)?.contiguous()?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?)? * self.scale)?;
        scores = scores.broadcast_add(causal_mask)?;
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&ctx)
    }
}

struct Qwen3Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Qwen3Mlp {
    fn load(vb: VarBuilder, cfg: &Qwen3Config) -> candle_core::Result<Self> {
        let gate_proj = linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("gate_proj"))?;
        let up_proj = linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("up_proj"))?;
        let down_proj = linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("down_proj"))?;
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let g = silu(&self.gate_proj.forward(x)?)?;
        let u = self.up_proj.forward(x)?;
        self.down_proj.forward(&g.mul(&u)?)
    }
}

struct Qwen3DecoderLayer {
    input_layernorm: RmsNormLayer,
    self_attn: Qwen3Attention,
    post_attention_layernorm: RmsNormLayer,
    mlp: Qwen3Mlp,
}

impl Qwen3DecoderLayer {
    fn load(vb: VarBuilder, cfg: &Qwen3Config) -> candle_core::Result<Self> {
        let input_layernorm =
            RmsNormLayer::load(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?;
        let self_attn = Qwen3Attention::load(vb.pp("self_attn"), cfg)?;
        let post_attention_layernorm = RmsNormLayer::load(
            cfg.hidden_size,
            cfg.rms_norm_eps,
            vb.pp("post_attention_layernorm"),
        )?;
        let mlp = Qwen3Mlp::load(vb.pp("mlp"), cfg)?;
        Ok(Self {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            mlp,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        causal_mask: &Tensor,
    ) -> candle_core::Result<Tensor> {
        let h = self.input_layernorm.forward(x)?;
        let attn_out = self.self_attn.forward(&h, cos, sin, causal_mask)?;
        let x = x.add(&attn_out)?;
        let h2 = self.post_attention_layernorm.forward(&x)?;
        let mlp_out = self.mlp.forward(&h2)?;
        x.add(&mlp_out)
    }
}

struct Qwen3Backbone {
    embed_tokens: Embedding,
    layers: Vec<Qwen3DecoderLayer>,
    norm: RmsNormLayer,
    head_dim: usize,
    rope_theta: f64,
}

impl Qwen3Backbone {
    fn load(vb: VarBuilder, cfg: &Qwen3Config) -> candle_core::Result<Self> {
        let root = if vb.contains_tensor("embed_tokens.weight") {
            vb
        } else {
            vb.pp("model")
        };
        let embed_tokens = embedding(cfg.vocab_size, cfg.hidden_size, root.pp("embed_tokens"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let layers_vb = root.pp("layers");
        for i in 0..cfg.num_hidden_layers {
            layers.push(Qwen3DecoderLayer::load(layers_vb.pp(i), cfg)?);
        }
        let norm = RmsNormLayer::load(cfg.hidden_size, cfg.rms_norm_eps, root.pp("norm"))?;
        Ok(Self {
            embed_tokens,
            layers,
            norm,
            head_dim: cfg.resolved_head_dim(),
            rope_theta: cfg.rope_theta,
        })
    }

    fn build_rope(&self, seq_len: usize, device: &Device) -> candle_core::Result<(Tensor, Tensor)> {
        let half = self.head_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                let exp = (2 * i) as f64 / (self.head_dim as f64);
                (1.0 / self.rope_theta.powf(exp)) as f32
            })
            .collect();
        let mut cos_v = Vec::with_capacity(seq_len * self.head_dim);
        let mut sin_v = Vec::with_capacity(seq_len * self.head_dim);
        for pos in 0..seq_len {
            let p = pos as f32;
            for &f in &inv_freq {
                cos_v.push((p * f).cos());
                sin_v.push((p * f).sin());
            }
            for &f in &inv_freq {
                cos_v.push((p * f).cos());
                sin_v.push((p * f).sin());
            }
        }
        let cos = Tensor::from_vec(cos_v, (1, 1, seq_len, self.head_dim), device)?;
        let sin = Tensor::from_vec(sin_v, (1, 1, seq_len, self.head_dim), device)?;
        Ok((cos, sin))
    }

    fn build_causal_mask(
        actual_lens: &[usize],
        max_len: usize,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let bsz = actual_lens.len();
        let mut data = vec![0.0f32; bsz * max_len * max_len];
        for (bi, &alen) in actual_lens.iter().enumerate() {
            let base = bi * max_len * max_len;
            for r in 0..max_len {
                for c in 0..max_len {
                    if c > r || c >= alen {
                        data[base + r * max_len + c] = -1e9f32;
                    }
                }
            }
        }
        Tensor::from_vec(data, (bsz, 1, max_len, max_len), device)
    }

    fn forward(&self, input_ids: &Tensor, actual_lens: &[usize]) -> candle_core::Result<Tensor> {
        let (_, seq_len) = input_ids.dims2()?;
        let device = input_ids.device();
        let (cos, sin) = self.build_rope(seq_len, device)?;
        let mask = Self::build_causal_mask(actual_lens, seq_len, device)?;
        let mut h = self.embed_tokens.forward(input_ids)?;
        for layer in &self.layers {
            h = layer.forward(&h, &cos, &sin, &mask)?;
        }
        self.norm.forward(&h)
    }
}

fn map_candle_err(e: candle_core::Error) -> HtMemError {
    HtMemError::InvalidState(format!("candle error: {e}"))
}

pub struct CandleQwen3Encoder {
    model: Qwen3Backbone,
    tokenizer: Tokenizer,
    config: Qwen3Config,
    device: Device,
    query_prefix: String,
    pooling: PoolingMode,
    normalize_tokens: bool,
}

impl CandleQwen3Encoder {
    pub fn from_dir<P: AsRef<Path>>(
        encoder_dir: P,
        query_prefix: String,
        max_query_len: usize,
        pooling: PoolingMode,
        normalize_tokens: bool,
        device_kind: CandleDeviceKind,
    ) -> Result<Self> {
        let dir = encoder_dir.as_ref();
        let cfg_raw = fs::read_to_string(dir.join("config.json"))?;
        let config: Qwen3Config = serde_json::from_str(&cfg_raw)
            .map_err(|e| HtMemError::Format(format!("invalid qwen3 config.json: {e}")))?;

        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| HtMemError::Format(format!("failed to load tokenizer.json: {e}")))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: max_query_len.max(8),
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| HtMemError::Format(format!("failed to set truncation: {e}")))?;
        tokenizer.with_padding(None);

        let device = device_kind.resolve()?;
        let weights_path = dir.join("model.safetensors");
        // SAFETY: read-only memory-mapped safetensors archive owned by bundle
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)
                .map_err(map_candle_err)?
        };
        let model = Qwen3Backbone::load(vb, &config).map_err(map_candle_err)?;

        Ok(Self {
            model,
            tokenizer,
            config,
            device,
            query_prefix,
            pooling,
            normalize_tokens,
        })
    }

    pub fn from_bundle(bundle: &HtMemBundle, device_kind: CandleDeviceKind) -> Result<Self> {
        let meta = bundle.manifest.dense_encoder.as_ref().ok_or_else(|| {
            HtMemError::InvalidState(
                "bundle manifest has no dense_encoder metadata for local Candle inference"
                    .to_string(),
            )
        })?;
        let enc_dir = bundle.dense_encoder_dir().ok_or_else(|| {
            HtMemError::InvalidState(
                "bundle has no root_dir; load bundle from disk before creating CandleQwen3Encoder"
                    .to_string(),
            )
        })?;
        let pooling = PoolingMode::from_name(&meta.pooling)?;
        Self::from_dir(
            enc_dir,
            meta.query_prefix.clone(),
            meta.max_query_len,
            pooling,
            meta.normalize_tokens,
            device_kind,
        )
    }

    pub fn device_label(&self) -> &'static str {
        if self.device.is_metal() {
            "metal"
        } else if self.device.is_cuda() {
            "cuda"
        } else {
            "cpu"
        }
    }

    fn encode_batch_inner(&self, queries: &[&str]) -> Result<Vec<EncodedQuery>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let bsz = queries.len();
        let mut encodings = Vec::with_capacity(bsz);
        let mut max_len = 0usize;
        for q in queries {
            let text = if self.query_prefix.is_empty() {
                (*q).to_string()
            } else {
                format!("{}{}", self.query_prefix, q)
            };
            let enc = self
                .tokenizer
                .encode(text, true)
                .map_err(|e| HtMemError::InvalidState(format!("tokenizer error: {e}")))?;
            let len = enc.len();
            if len == 0 {
                return Err(HtMemError::InvalidArgument(
                    "tokenizer produced empty token sequence".to_string(),
                ));
            }
            max_len = max_len.max(len);
            encodings.push(enc);
        }

        let mut ids_flat = vec![self.config.resolved_pad_token_id(); bsz * max_len];
        let mut actual_lens = Vec::with_capacity(bsz);
        for (bi, enc) in encodings.iter().enumerate() {
            let ids = enc.get_ids();
            let len = ids.len();
            actual_lens.push(len);
            let row = bi * max_len;
            ids_flat[row..row + len].copy_from_slice(ids);
        }

        let ids_t = Tensor::from_vec(ids_flat, (bsz, max_len), &self.device).map_err(map_candle_err)?;
        let hidden = self
            .model
            .forward(&ids_t, &actual_lens)
            .map_err(map_candle_err)?;
        let h_cpu = hidden
            .to_device(&Device::Cpu)
            .and_then(|t| t.contiguous())
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(map_candle_err)?;

        let dim = self.config.hidden_size;
        let mut out = Vec::with_capacity(bsz);
        for bi in 0..bsz {
            let len = actual_lens[bi];
            let base = bi * max_len * dim;
            let mut h_tok = h_cpu[base..base + len * dim].to_vec();

            let mut cls_norm = vec![0.0f32; dim];
            match self.pooling {
                PoolingMode::Cls => {
                    cls_norm.copy_from_slice(&h_tok[0..dim]);
                }
                PoolingMode::Mean => {
                    let inv = 1.0 / (len as f32);
                    for t in 0..len {
                        let tok = &h_tok[t * dim..(t + 1) * dim];
                        for d in 0..dim {
                            cls_norm[d] += tok[d] * inv;
                        }
                    }
                }
                PoolingMode::LastToken => {
                    let last = (len - 1) * dim;
                    cls_norm.copy_from_slice(&h_tok[last..last + dim]);
                }
            }
            l2_normalize_vec_in_place(&mut cls_norm, 1e-12);

            if self.normalize_tokens {
                for t in 0..len {
                    l2_normalize_vec_in_place(&mut h_tok[t * dim..(t + 1) * dim], 1e-12);
                }
            }

            out.push(EncodedQuery::with_tokens(
                cls_norm,
                h_tok,
                len,
                vec![true; len],
            ));
        }
        Ok(out)
    }
}

impl DenseQueryEncoder for CandleQwen3Encoder {
    fn dim(&self) -> usize {
        self.config.hidden_size
    }

    fn encode_query(&self, query: &str) -> Result<EncodedQuery> {
        let mut batch = self.encode_batch_inner(&[query])?;
        Ok(batch.remove(0))
    }

    fn encode_queries(&self, queries: &[&str]) -> Result<Vec<EncodedQuery>> {
        if self.device.is_cpu() && rayon::current_num_threads() > 1 && queries.len() > 1 {
            let chunk_sz = (queries.len() / (rayon::current_num_threads() * 2)).clamp(1, 4);
            let chunks: Vec<&[&str]> = queries.chunks(chunk_sz).collect();
            let parts: Vec<Vec<EncodedQuery>> = chunks
                .into_par_iter()
                .map(|c| self.encode_batch_inner(c))
                .collect::<Result<Vec<_>>>()?;
            let mut out = Vec::with_capacity(queries.len());
            for p in parts {
                out.extend(p);
            }
            return Ok(out);
        }
        self.encode_batch_inner(queries)
    }
}
