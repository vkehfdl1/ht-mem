use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{embedding, layer_norm, linear, ops::softmax_last_dim, Embedding, LayerNorm, Linear, VarBuilder};
use ht_mem::math::l2_normalize_vec_in_place;
use ht_mem::{DenseQueryEncoder, EncodedQuery, HtMemBundle, HtMemError, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use tokenizers::{Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandleDeviceKind {
    Auto,
    Cpu,
    Metal,
    Cuda,
}

impl CandleDeviceKind {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "metal" | "mps" => Ok(Self::Metal),
            "cuda" => Ok(Self::Cuda),
            other => Err(HtMemError::InvalidArgument(format!(
                "unknown device {other} (expected auto, cpu, metal, cuda)"
            ))),
        }
    }

    pub fn resolve(self) -> Result<Device> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Metal => Device::new_metal(0)
                .map_err(|e| HtMemError::InvalidState(format!("metal device unavailable: {e}"))),
            Self::Cuda => Device::new_cuda(0)
                .map_err(|e| HtMemError::InvalidState(format!("cuda device unavailable: {e}"))),
            Self::Auto => {
                if let Ok(d) = Device::new_metal(0) {
                    return Ok(d);
                }
                if let Ok(d) = Device::new_cuda(0) {
                    return Ok(d);
                }
                Ok(Device::Cpu)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingMode {
    Cls,
    Mean,
    LastToken,
}

impl PoolingMode {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cls" => Ok(Self::Cls),
            "mean" => Ok(Self::Mean),
            "last_token" | "last" => Ok(Self::LastToken),
            other => Err(HtMemError::InvalidArgument(format!(
                "unsupported pooling mode {other}"
            ))),
        }
    }
}

fn default_type_vocab_size() -> usize {
    2
}

fn default_layer_norm_eps() -> f64 {
    1e-12
}

fn default_hidden_act() -> String {
    "gelu".to_string()
}

fn default_model_type() -> String {
    "bert".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct BertConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    #[serde(default = "default_type_vocab_size")]
    pub type_vocab_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f64,
    #[serde(default)]
    pub pad_token_id: u32,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_model_type")]
    pub model_type: String,
}

struct BertEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: LayerNorm,
}

impl BertEmbeddings {
    fn load(vb: VarBuilder, cfg: &BertConfig) -> candle_core::Result<Self> {
        let word_embeddings = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("word_embeddings"))?;
        let position_embeddings = embedding(
            cfg.max_position_embeddings,
            cfg.hidden_size,
            vb.pp("position_embeddings"),
        )?;
        let token_type_embeddings = embedding(
            cfg.type_vocab_size,
            cfg.hidden_size,
            vb.pp("token_type_embeddings"),
        )?;
        let layer_norm = layer_norm(cfg.hidden_size, cfg.layer_norm_eps, vb.pp("LayerNorm"))?;
        Ok(Self {
            word_embeddings,
            position_embeddings,
            token_type_embeddings,
            layer_norm,
        })
    }

    fn forward(&self, input_ids: &Tensor, token_type_ids: &Tensor) -> candle_core::Result<Tensor> {
        let (_, seq_len) = input_ids.dims2()?;
        let pos_ids = Tensor::arange(0u32, seq_len as u32, input_ids.device())?.unsqueeze(0)?;
        let word = self.word_embeddings.forward(input_ids)?;
        let pos = self.position_embeddings.forward(&pos_ids)?;
        let tt = self.token_type_embeddings.forward(token_type_ids)?;
        let sum = word.broadcast_add(&pos)?.add(&tt)?;
        self.layer_norm.forward(&sum)
    }
}

struct BertSelfAttention {
    qkv: Linear,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl BertSelfAttention {
    fn load(vb: VarBuilder, cfg: &BertConfig) -> candle_core::Result<Self> {
        let head_dim = cfg.hidden_size / cfg.num_attention_heads;
        let query = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("query"))?;
        let key = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("key"))?;
        let value = linear(cfg.hidden_size, cfg.hidden_size, vb.pp("value"))?;
        let qkv_w = Tensor::cat(&[query.weight(), key.weight(), value.weight()], 0)?.contiguous()?;
        let qkv_b = match (query.bias(), key.bias(), value.bias()) {
            (Some(qb), Some(kb), Some(vb_t)) => Some(Tensor::cat(&[qb, kb, vb_t], 0)?.contiguous()?),
            _ => None,
        };
        let qkv = Linear::new(qkv_w, qkv_b);
        Ok(Self {
            qkv,
            hidden_size: cfg.hidden_size,
            num_heads: cfg.num_attention_heads,
            head_dim,
            scale: 1.0 / (head_dim as f64).sqrt(),
        })
    }

    fn forward(&self, hidden: &Tensor, attn_bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let (b, s, h) = hidden.dims3()?;
        let qkv_out = self.qkv.forward(hidden)?;
        let q = qkv_out
            .narrow(2, 0, self.hidden_size)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = qkv_out
            .narrow(2, self.hidden_size, self.hidden_size)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = qkv_out
            .narrow(2, 2 * self.hidden_size, self.hidden_size)?
            .reshape((b, s, self.num_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?;

        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * self.scale)?;
        if let Some(bias) = attn_bias {
            scores = scores.broadcast_add(bias)?;
        }
        let probs = softmax_last_dim(&scores)?;
        probs
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, s, h))
    }
}

struct BertAttention {
    self_attn: BertSelfAttention,
    out_dense: Linear,
    out_ln: LayerNorm,
}

impl BertAttention {
    fn load(vb: VarBuilder, cfg: &BertConfig) -> candle_core::Result<Self> {
        let self_attn = BertSelfAttention::load(vb.pp("self"), cfg)?;
        let out_vb = vb.pp("output");
        let out_dense = linear(cfg.hidden_size, cfg.hidden_size, out_vb.pp("dense"))?;
        let out_ln = layer_norm(cfg.hidden_size, cfg.layer_norm_eps, out_vb.pp("LayerNorm"))?;
        Ok(Self {
            self_attn,
            out_dense,
            out_ln,
        })
    }

    fn forward(&self, hidden: &Tensor, attn_bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let ctx = self.self_attn.forward(hidden, attn_bias)?;
        let projected = self.out_dense.forward(&ctx)?;
        self.out_ln.forward(&(projected + hidden)?)
    }
}

struct BertLayer {
    attention: BertAttention,
    intermediate: Linear,
    out_dense: Linear,
    out_ln: LayerNorm,
    use_gelu_approx: bool,
}

impl BertLayer {
    fn load(vb: VarBuilder, cfg: &BertConfig) -> candle_core::Result<Self> {
        let attention = BertAttention::load(vb.pp("attention"), cfg)?;
        let intermediate = linear(
            cfg.hidden_size,
            cfg.intermediate_size,
            vb.pp("intermediate").pp("dense"),
        )?;
        let out_vb = vb.pp("output");
        let out_dense = linear(cfg.intermediate_size, cfg.hidden_size, out_vb.pp("dense"))?;
        let out_ln = layer_norm(cfg.hidden_size, cfg.layer_norm_eps, out_vb.pp("LayerNorm"))?;
        let act = cfg.hidden_act.to_ascii_lowercase();
        let use_gelu_approx = act == "gelu_new" || act == "gelu_fast" || act == "gelu_pytorch_tanh";
        Ok(Self {
            attention,
            intermediate,
            out_dense,
            out_ln,
            use_gelu_approx,
        })
    }

    fn forward(&self, hidden: &Tensor, attn_bias: Option<&Tensor>) -> candle_core::Result<Tensor> {
        let attn_out = self.attention.forward(hidden, attn_bias)?;
        let mut inter = self.intermediate.forward(&attn_out)?;
        inter = if self.use_gelu_approx {
            inter.gelu()?
        } else {
            inter.gelu_erf()?
        };
        let ffn_out = self.out_dense.forward(&inter)?;
        self.out_ln.forward(&(ffn_out + attn_out)?)
    }
}

struct BertBackbone {
    embeddings: BertEmbeddings,
    layers: Vec<BertLayer>,
}

impl BertBackbone {
    fn load(vb: VarBuilder, cfg: &BertConfig) -> candle_core::Result<Self> {
        let root_vb = if vb.contains_tensor("embeddings.word_embeddings.weight") {
            vb
        } else {
            vb.pp("bert")
        };
        let embeddings = BertEmbeddings::load(root_vb.pp("embeddings"), cfg)?;
        let enc_vb = root_vb.pp("encoder").pp("layer");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(BertLayer::load(enc_vb.pp(i), cfg)?);
        }
        Ok(Self { embeddings, layers })
    }

    fn forward(
        &self,
        input_ids: &Tensor,
        token_type_ids: &Tensor,
        attn_bias: Option<&Tensor>,
    ) -> candle_core::Result<Tensor> {
        let mut h = self.embeddings.forward(input_ids, token_type_ids)?;
        for layer in &self.layers {
            h = layer.forward(&h, attn_bias)?;
        }
        Ok(h)
    }
}

pub struct CandleBertEncoder {
    model: BertBackbone,
    config: BertConfig,
    tokenizer: Tokenizer,
    device: Device,
    query_prefix: String,
    max_query_len: usize,
    pooling: PoolingMode,
    normalize_tokens: bool,
}

fn map_candle_err(err: candle_core::Error) -> HtMemError {
    HtMemError::InvalidState(format!("candle error: {err}"))
}

impl CandleBertEncoder {
    pub fn from_dir<P: AsRef<Path>>(
        dir: P,
        query_prefix: String,
        max_query_len: usize,
        pooling: PoolingMode,
        normalize_tokens: bool,
        device_kind: CandleDeviceKind,
    ) -> Result<Self> {
        let root = dir.as_ref();
        let cfg_raw = fs::read_to_string(root.join("config.json"))?;
        let config: BertConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| HtMemError::Format(format!("invalid encoder config.json: {e}")))?;
        if config.hidden_size == 0 || config.num_attention_heads == 0 {
            return Err(HtMemError::Format("invalid bert config dimensions".to_string()));
        }
        if config.hidden_size % config.num_attention_heads != 0 {
            return Err(HtMemError::Format(format!(
                "hidden_size {} not divisible by num_attention_heads {}",
                config.hidden_size, config.num_attention_heads
            )));
        }

        let eff_max_len = max_query_len.max(2).min(config.max_position_embeddings);
        let mut tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| HtMemError::Format(format!("failed to load tokenizer.json: {e}")))?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: eff_max_len,
                strategy: TruncationStrategy::LongestFirst,
                stride: 0,
                direction: TruncationDirection::Right,
            }))
            .map_err(|e| HtMemError::Format(format!("failed to set truncation: {e}")))?;

        let device = device_kind.resolve()?;
        let weights_bytes = fs::read(root.join("model.safetensors"))?;
        let vb = VarBuilder::from_buffered_safetensors(weights_bytes, DType::F32, &device)
            .map_err(map_candle_err)?;
        let model = BertBackbone::load(vb, &config).map_err(map_candle_err)?;

        Ok(Self {
            model,
            config,
            tokenizer,
            device,
            query_prefix,
            max_query_len: eff_max_len,
            pooling,
            normalize_tokens,
        })
    }

    pub fn from_bundle(bundle: &HtMemBundle, device_kind: CandleDeviceKind) -> Result<Self> {
        let enc_meta = bundle.manifest.dense_encoder.as_ref().ok_or_else(|| {
            HtMemError::InvalidState("bundle manifest has no dense_encoder section".to_string())
        })?;
        let arch = enc_meta.architecture.to_ascii_lowercase();
        if arch != "bert" {
            return Err(HtMemError::InvalidArgument(format!(
                "CandleBertEncoder supports bert architecture, got {arch}"
            )));
        }
        let enc_dir = bundle.dense_encoder_dir().ok_or_else(|| {
            HtMemError::InvalidState("bundle has no root_dir for dense_encoder".to_string())
        })?;
        let pooling = PoolingMode::from_name(&enc_meta.pooling)?;
        Self::from_dir(
            enc_dir,
            enc_meta.query_prefix.clone(),
            enc_meta.max_query_len,
            pooling,
            enc_meta.normalize_tokens,
            device_kind,
        )
    }

    pub fn config(&self) -> &BertConfig {
        &self.config
    }

    pub fn device_label(&self) -> &'static str {
        match self.device {
            Device::Cpu => "cpu",
            Device::Metal(_) => "metal",
            Device::Cuda(_) => "cuda",
        }
    }

    pub fn max_query_len(&self) -> usize {
        self.max_query_len
    }

    fn encode_batch_inner(&self, queries: &[&str]) -> Result<Vec<EncodedQuery>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let bsz = queries.len();
        let mut encodings = Vec::with_capacity(bsz);
        let mut max_len = 0usize;
        let mut min_len = usize::MAX;
        for &q in queries {
            let text = if self.query_prefix.is_empty() {
                q.to_string()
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
            min_len = min_len.min(len);
            encodings.push(enc);
        }

        let mut ids_flat = vec![self.config.pad_token_id; bsz * max_len];
        let mut tt_flat = vec![0u32; bsz * max_len];
        let mut actual_lens = Vec::with_capacity(bsz);
        let has_pad = min_len < max_len;
        let mut bias_flat = if has_pad {
            vec![-1e9f32; bsz * max_len]
        } else {
            Vec::new()
        };

        for (bi, enc) in encodings.iter().enumerate() {
            let ids = enc.get_ids();
            let tts = enc.get_type_ids();
            let len = ids.len();
            actual_lens.push(len);
            let row = bi * max_len;
            ids_flat[row..row + len].copy_from_slice(ids);
            if tts.len() == len {
                tt_flat[row..row + len].copy_from_slice(tts);
            }
            if has_pad {
                for t in 0..len {
                    bias_flat[row + t] = 0.0;
                }
            }
        }

        let ids_t = Tensor::from_vec(ids_flat, (bsz, max_len), &self.device).map_err(map_candle_err)?;
        let tt_t = Tensor::from_vec(tt_flat, (bsz, max_len), &self.device).map_err(map_candle_err)?;
        let bias_t = if has_pad {
            Some(
                Tensor::from_vec(bias_flat, (bsz, 1, 1, max_len), &self.device)
                    .map_err(map_candle_err)?,
            )
        } else {
            None
        };

        let hidden = self
            .model
            .forward(&ids_t, &tt_t, bias_t.as_ref())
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

impl DenseQueryEncoder for CandleBertEncoder {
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
