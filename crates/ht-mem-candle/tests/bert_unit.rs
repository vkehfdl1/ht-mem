use ht_mem_candle::{BertConfig, CandleDeviceKind, PoolingMode};

#[test]
fn test_candle_config_and_device_parsing() {
    assert_eq!(CandleDeviceKind::from_name("auto").unwrap(), CandleDeviceKind::Auto);
    assert_eq!(CandleDeviceKind::from_name("cpu").unwrap(), CandleDeviceKind::Cpu);
    assert_eq!(CandleDeviceKind::from_name("metal").unwrap(), CandleDeviceKind::Metal);
    assert_eq!(CandleDeviceKind::from_name("mps").unwrap(), CandleDeviceKind::Metal);
    assert_eq!(CandleDeviceKind::from_name("cuda").unwrap(), CandleDeviceKind::Cuda);
    assert!(CandleDeviceKind::from_name("unknown").is_err());

    assert_eq!(PoolingMode::from_name("cls").unwrap(), PoolingMode::Cls);
    assert_eq!(PoolingMode::from_name("mean").unwrap(), PoolingMode::Mean);
    assert!(PoolingMode::from_name("other").is_err());

    let cfg: BertConfig = serde_json::from_str(
        r#"{
            "vocab_size": 30522,
            "hidden_size": 384,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "intermediate_size": 1536,
            "max_position_embeddings": 512
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.hidden_size, 384);
    assert_eq!(cfg.type_vocab_size, 2);
    assert_eq!(cfg.hidden_act, "gelu");
    assert!((cfg.layer_norm_eps - 1e-12).abs() < 1e-18);
}
