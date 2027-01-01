//! Regression for the LFM3 RoPE label compatibility fix from upstream #53.
//! Config shape and values: https://huggingface.co/LiquidAI/LFM3-1.7B/raw/main/config.json
//! No weights or GPU are used; exercise the public Config::from_file entry point.

use std::io::Write;

use amafloat_engine::llama::{Config, Family, LayerKind};
use serde_json::{Value, json};

fn fixture() -> Value {
    json!({
        "model_type": "lfm3",
        "use_sandwich_norm": true,
        "conv_bias": false,
        "conv_L_cache": 7,
        "hidden_size": 2048,
        "intermediate_size": 7680,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "norm_eps": 1e-5,
        "vocab_size": 128000,
        "tie_word_embeddings": true,
        "sliding_window": 256,
        "layer_types": [
            "conv", "conv", "full_attention", "conv", "sliding_attention",
            "conv", "full_attention", "conv", "sliding_attention",
            "conv", "full_attention", "conv", "sliding_attention",
            "conv", "full_attention", "conv", "sliding_attention",
            "conv", "full_attention", "conv", "sliding_attention",
            "conv", "full_attention", "conv"
        ],
        "rope_parameters": {
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.5
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10000.0
            }
        }
    })
}

fn parse(v: &Value) -> anyhow::Result<Config> {
    let mut file = tempfile::NamedTempFile::new()?;
    serde_json::to_writer(file.as_file_mut(), v)?;
    file.as_file_mut().flush()?;
    Config::from_file(file.path())
}

#[test]
fn lfm3_proportional_full_attention_matches_default_control() {
    let config = fixture();
    let got = parse(&config).unwrap();
    let mut control = config.clone();
    control["rope_parameters"]["full_attention"]["rope_type"] = json!("default");
    let expected = parse(&control).unwrap();
    assert_eq!(got.family, Family::Lfm3);
    assert_eq!(got.head_dim, 128);
    assert_eq!(got.layers.len(), 24);
    assert_eq!(got.layers[2], LayerKind::Attn { window: 0, rope: 0 });
    assert_eq!(got.layers[4], LayerKind::Attn { window: 256, rope: 1 });
    assert_eq!(got.layers, expected.layers);
    assert_eq!(got.ropes, expected.ropes);
    assert_eq!(got.ropes.len(), 2);
    assert_eq!(got.inv_freq, got.ropes[0]);

    // Separately pin the two frequency tables: the full-attention partial
    // rotary tail is zero; sliding attention rotates all 64 pairs.
    for (rope, theta, active) in [(0, 1e6_f64, 32), (1, 1e4_f64, 64)] {
        let table = &got.ropes[rope];
        assert_eq!(table.len(), 64);
        for (i, &frequency) in table.iter().enumerate() {
            if i < active {
                let want = theta.powf(-2.0 * i as f64 / 128.0);
                assert!((frequency as f64 / want - 1.0).abs() < 1e-6, "rope {rope} pair {i}: {frequency} != {want}");
            } else {
                assert_eq!(frequency, 0.0, "rope {rope} pair {i}");
            }
        }
    }

    // The same parser closure serves either attention type.
    let mut both_proportional = config;
    both_proportional["rope_parameters"]["sliding_attention"]["rope_type"] = json!("proportional");
    assert_eq!(parse(&both_proportional).unwrap().ropes, got.ropes);
}

#[test]
fn lfm3_other_rope_labels_still_reject() {
    for attention in ["full_attention", "sliding_attention"] {
        let mut config = fixture();
        config["rope_parameters"][attention]["rope_type"] = json!("linear");
        let err = parse(&config).unwrap_err();
        assert!(err.to_string().contains(&format!("LFM3 {attention}: RoPE linear")), "unexpected error: {err}");
    }
}

#[test]
fn lfm3_proportional_factor_is_unscaled_only() {
    for attention in ["full_attention", "sliding_attention"] {
        let mut config = fixture();
        config["rope_parameters"][attention]["rope_type"] = json!("proportional");
        let unscaled = parse(&config).unwrap();
        for unit in [json!(1), json!(1.0), json!(1e0)] {
            config["rope_parameters"][attention]["factor"] = unit;
            assert_eq!(parse(&config).unwrap().ropes, unscaled.ropes, "{attention}");
        }

        // The reference implementation divides inverse frequencies by factor.
        // Reject instead of silently generating the unscaled table.
        for invalid in [json!(2), json!(0), json!(-1), json!(0.5), json!(1.0000001), json!(null), json!("1"), json!(true), json!([]), json!({})] {
            config["rope_parameters"][attention]["factor"] = invalid;
            let err = parse(&config).unwrap_err();
            assert!(err.to_string().contains(&format!("LFM3 {attention}: proportional RoPE requires factor 1")), "{attention}: unexpected error {err}");
        }
    }
}

#[test]
fn lfm3_default_factor_handling_is_unchanged() {
    for attention in ["full_attention", "sliding_attention"] {
        let mut config = fixture();
        config["rope_parameters"][attention]["rope_type"] = json!("default");
        let unscaled = parse(&config).unwrap();
        for factor in [json!(2), json!(null), json!("1")] {
            config["rope_parameters"][attention]["factor"] = factor;
            assert_eq!(parse(&config).unwrap().ropes, unscaled.ropes, "{attention}");
        }
    }
}
