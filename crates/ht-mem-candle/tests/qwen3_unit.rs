use ht_mem_candle::{PoolingMode, Qwen3Config};

#[test]
fn test_qwen3_config_and_last_token_pooling() {
    let raw = r#"{
        "vocab_size": 151669,
        "hidden_size": 1024,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "intermediate_size": 3072,
        "head_dim": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "pad_token_id": null
    }"#;
    let cfg: Qwen3Config = serde_json::from_str(raw).unwrap();
    assert_eq!(cfg.hidden_size, 1024);
    assert_eq!(cfg.resolved_head_dim(), 128);
    assert_eq!(cfg.resolved_pad_token_id(), 151643);
    assert_eq!(PoolingMode::from_name("last_token").unwrap(), PoolingMode::LastToken);
}
