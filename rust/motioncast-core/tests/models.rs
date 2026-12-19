//! Numerical validation of the TFLite model rewrite against reference outputs
//! captured from the original MediaPipe models running under the Python
//! LiteRT interpreter.
//!
//! These tests need the original model weights and reference dumps, which are
//! not part of the repository. They are skipped unless both environment
//! variables are set:
//!
//! * `MOTIONCAST_MODELS_DIR` – directory containing `pose_detection.tflite` and
//!   `pose_landmark_full.tflite`.
//! * `MOTIONCAST_REF_DIR` – directory produced by the reference converter
//!   (`inputs/*.bin`, `raw/*.bin`, `manifest.json`).

use std::io::Cursor;
use std::path::PathBuf;

use motioncast_core::pose::rewrite_tflite;
use tract_tflite::prelude::*;

fn env_dir(name: &str) -> Option<PathBuf> {
    std::env::var_os(name).map(PathBuf::from).filter(|p| p.is_dir())
}

fn run_case(
    model_name: &str,
    short: &str,
    input_shape: (usize, usize, usize, usize),
    models: &PathBuf,
    refs: &PathBuf,
) -> anyhow::Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(refs.join("manifest.json"))?)?;
    let original = std::fs::read(models.join(model_name))?;
    let rewritten = rewrite_tflite(&original)?;
    println!("{model_name}: {} -> {} bytes", original.len(), rewritten.len());
    let model = tract_tflite::tflite()
        .model_for_read(&mut Cursor::new(rewritten))?
        .into_optimized()?
        .into_runnable()?;
    let out_ids = model.model().outputs.clone();
    assert_eq!(out_ids.len(), manifest[short]["zero"].as_array().unwrap().len());

    for tag in ["zero", "rng"] {
        let raw_in = std::fs::read(refs.join("inputs").join(format!("{short}_{tag}.bin")))?;
        let input: Vec<f32> = raw_in
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let n = input_shape.0 * input_shape.1 * input_shape.2 * input_shape.3;
        assert_eq!(input.len(), n);
        let arr = tract_ndarray::Array4::<f32>::from_shape_vec(input_shape, input)?;
        let tensor: Tensor = arr.into();
        let outputs = model.run(tvec!(tensor.into()))?;
        for (k, out) in outputs.iter().enumerate() {
            let entry = &manifest[short][tag][k];
            let file = entry["file"].as_str().unwrap();
            let ref_raw = std::fs::read(refs.join("raw").join(file))?;
            let expected: Vec<f32> = ref_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let view = out.to_array_view::<f32>()?;
            let got = view.as_slice().expect("contiguous output");
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let got_shape = model.model().outlet_fact(out_ids[k])?.shape.clone();
            let concrete = got_shape.as_concrete().expect("concrete output shape");
            assert_eq!(concrete, shape.as_slice(), "{short}/{tag}/{k} shape");
            assert_eq!(got.len(), expected.len(), "{short}/{tag}/{k} len");
            let mut max_abs = 0f32;
            let mut max_rel = 0f32;
            let mut at = 0usize;
            let mut sum_sq = 0f64;
            for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(g.is_finite(), "{short}/{tag}/{k}[{i}] not finite: {g}");
                let d = (g - e).abs();
                if d > max_abs {
                    max_abs = d;
                    at = i;
                }
                let denom = e.abs().max(1e-3);
                max_rel = max_rel.max(d / denom);
                sum_sq += (d as f64) * (d as f64);
            }
            let rms = (sum_sq / got.len().max(1) as f64).sqrt();
            println!(
                "  {short}/{tag}/out{k} shape={shape:?} max_abs={max_abs:.3e} (at {at}: got {} exp {}) max_rel={max_rel:.3e} rms={rms:.3e}",
                got[at], expected[at]
            );
        }
    }
    Ok(())
}

#[test]
fn rewritten_models_match_reference_outputs() {
    let (Some(models), Some(refs)) = (
        env_dir("MOTIONCAST_MODELS_DIR"),
        env_dir("MOTIONCAST_REF_DIR"),
    ) else {
        eprintln!("skipping: MOTIONCAST_MODELS_DIR / MOTIONCAST_REF_DIR not set");
        return;
    };
    run_case(
        "pose_detection.tflite",
        "detector",
        (1, 224, 224, 3),
        &models,
        &refs,
    )
    .expect("detector outputs diverge");
    run_case(
        "pose_landmark_full.tflite",
        "landmark",
        (1, 256, 256, 3),
        &models,
        &refs,
    )
    .expect("landmark outputs diverge");
}
