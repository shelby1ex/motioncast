//! MediaPipe pose detector and landmark inference in pure Rust.
//!
//! The original MediaPipe `.tflite` models use a handful of TFLite operators
//! that `tract` cannot load (`DEQUANTIZE`, `DENSIFY`, `RESIZE_BILINEAR` and
//! `DEPTH_TO_SPACE`). [`rewrite_tflite`] rewrites the model graph into
//! equivalent operations that `tract` supports:
//!
//! * `DEQUANTIZE` (float16 constants -> float32) and `DENSIFY` (sparse float16
//!   weights -> dense float16) are folded into float32 constants; consumers
//!   are rewired to the rewritten constant tensor.
//! * `RESIZE_BILINEAR` (half-pixel centers, bilinear, NHWC) becomes a chain of
//!   two matrix multiplies between two constrained transposes, using the exact
//!   TensorFlow bilinear interpolation weights.
//! * `DEPTH_TO_SPACE` (block size 2) becomes reshape, transpose, reshape.
//!
//! The resulting model is byte-for-byte new (a fresh FlatBuffer), loaded by
//! `tract-tflite`, and executed with the original preprocessing and
//! postprocessing from `scripts/detect.py` and `scripts/capture.py`.

use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use flatbuffers::FlatBufferBuilder;
use image::RgbImage;
use tract_tflite::prelude::*;
use tract_tflite::tflite as fb;

/// Zip entry (inside the MediaPipe wheel) holding the pose detector model.
pub const DETECTOR_ENTRY: &str = "mediapipe/modules/pose_detection/pose_detection.tflite";
/// Zip entry (inside the MediaPipe wheel) holding the full pose landmark model.
pub const LANDMARK_ENTRY: &str = "mediapipe/modules/pose_landmark/pose_landmark_full.tflite";

// TFLite builtin operator codes used by the models / rewrite.
const OP_DEPTH_TO_SPACE: i32 = 5;
const OP_DEQUANTIZE: i32 = 6;
const OP_RESHAPE: i32 = 22;
const OP_RESIZE_BILINEAR: i32 = 23;
const OP_TRANSPOSE: i32 = 39;
const OP_DENSIFY: i32 = 124;
const OP_BATCH_MATMUL: i32 = 126;

const BUILTIN_OPTIONS_NONE: u8 = 0;
const BUILTIN_OPTIONS_CONV_2D: u8 = 1;
const BUILTIN_OPTIONS_DEPTHWISE_CONV_2D: u8 = 2;
const BUILTIN_OPTIONS_POOL_2D: u8 = 5;
const BUILTIN_OPTIONS_CONCATENATION: u8 = 10;
const BUILTIN_OPTIONS_ADD: u8 = 11;
const BUILTIN_OPTIONS_RESIZE_BILINEAR: u8 = 15;
const BUILTIN_OPTIONS_PAD: u8 = 22;
const BUILTIN_OPTIONS_TRANSPOSE: u8 = 26;
const BUILTIN_OPTIONS_DEPTH_TO_SPACE: u8 = 94;
const BUILTIN_OPTIONS_BATCH_MATMUL: u8 = 101;

/// Read a `.tflite` file or the named entry from a `.whl` (zip) archive.
pub fn read_model_bytes(path: &Path, zip_entry: &str) -> Result<Vec<u8>> {
    let data = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if data.starts_with(b"PK") {
        let mut archive = zip::ZipArchive::new(Cursor::new(data))
            .with_context(|| format!("opening wheel {}", path.display()))?;
        let mut entry = archive
            .by_name(zip_entry)
            .with_context(|| format!("looking for {zip_entry} in {}", path.display()))?;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut entry, &mut bytes)?;
        Ok(bytes)
    } else {
        Ok(data)
    }
}

// ---------------------------------------------------------------------------
// Model rewrite
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct CodePlan {
    deprecated: i8,
    custom_code: Option<String>,
    version: i32,
    builtin_code: i32,
}

struct TensorPlan {
    shape: Vec<i32>,
    type_: i8,
    data: Option<Vec<u8>>,
    name: String,
    /// Dense float values decoded from the TFLite sparsity metadata (for
    /// tensors consumed by DENSIFY).
    sparse: Option<Vec<f32>>,
}

#[derive(Clone)]
enum OptPlan {
    None,
    Conv2D {
        padding: i8,
        stride_w: i32,
        stride_h: i32,
        fused: i8,
        dilation_w: i32,
        dilation_h: i32,
    },
    DepthwiseConv2D {
        padding: i8,
        stride_w: i32,
        stride_h: i32,
        depth_multiplier: i32,
        fused: i8,
        dilation_w: i32,
        dilation_h: i32,
    },
    Pool2D {
        padding: i8,
        stride_w: i32,
        stride_h: i32,
        filter_w: i32,
        filter_h: i32,
        fused: i8,
    },
    Concatenation {
        axis: i32,
        fused: i8,
    },
    Add {
        fused: i8,
        pot_scale_int16: bool,
    },
    Pad,
    Transpose,
    BatchMatMul,
    /// Only read from the original graph; replaced by a resize chain.
    ResizeBilinear,
    /// Only read from the original graph; replaced by a depth-to-space chain.
    DepthToSpace {
        block_size: i32,
    },
}

struct OpPlan {
    opcode_index: u32,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    options: OptPlan,
}

struct RawOp {
    opcode_index: u32,
    code: i32,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
    options: OptPlan,
}

fn f16_to_f32(h: u16) -> f32 {
    let s = (h >> 15) & 1;
    let e = (h >> 10) & 0x1f;
    let m = h & 0x3ff;
    let v: f32 = if e == 0 {
        if m == 0 {
            0.0
        } else {
            (m as f32) * 2f32.powi(-24)
        }
    } else if e == 31 {
        if m == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1024 + m) as f32 * 2f32.powi(e as i32 - 25)
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

fn f32_data(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_data(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn shape_elems(shape: &[i32]) -> Result<usize> {
    let mut n: usize = 1;
    for &d in shape {
        if d < 0 {
            bail!("negative dimension {d} in shape {shape:?}");
        }
        n = n
            .checked_mul(d as usize)
            .context("shape element count overflow")?;
    }
    Ok(n)
}

fn sparse_dim_vector(d: &fb::DimensionMetadata<'_>, segments: bool) -> Result<Vec<usize>> {
    let typ = if segments {
        d.array_segments_type().0
    } else {
        d.array_indices_type().0
    };
    let raw: Vec<i64> = match typ {
        1 => {
            let v = if segments {
                d.array_segments_as_int_32_vector()
            } else {
                d.array_indices_as_int_32_vector()
            }
            .context("sparse vector is missing")?;
            v.values()
                .context("sparse vector has no values")?
                .iter()
                .map(|x| x as i64)
                .collect()
        }
        2 => {
            let v = if segments {
                d.array_segments_as_uint_16_vector()
            } else {
                d.array_indices_as_uint_16_vector()
            }
            .context("sparse vector is missing")?;
            v.values()
                .context("sparse vector has no values")?
                .iter()
                .map(|x| x as i64)
                .collect()
        }
        3 => {
            let v = if segments {
                d.array_segments_as_uint_8_vector()
            } else {
                d.array_indices_as_uint_8_vector()
            }
            .context("sparse vector is missing")?;
            v.values()
                .context("sparse vector has no values")?
                .iter()
                .map(|x| x as i64)
                .collect()
        }
        other => bail!("unsupported sparse index vector type {other}"),
    };
    let mut out = Vec::with_capacity(raw.len());
    for v in raw {
        if v < 0 {
            bail!("negative entry in sparse index metadata");
        }
        out.push(v as usize);
    }
    Ok(out)
}

fn decode_sparse_f16(t: &fb::Tensor<'_>, shape: &[i32], data: &[u8]) -> Result<Vec<f32>> {
    let sp = t
        .sparsity()
        .context("sparse tensor has no sparsity parameters")?;
    let order: Vec<i32> = sp
        .traversal_order()
        .map(|v| v.iter().collect())
        .unwrap_or_default();
    if order != [0, 1, 2, 3] {
        bail!("unsupported sparse traversal order {order:?}");
    }
    let block_map_len = sp.block_map().map(|v| v.len()).unwrap_or(0);
    if block_map_len != 0 {
        bail!("unsupported sparse block map");
    }
    let dm = sp
        .dim_metadata()
        .context("sparse tensor is missing dim_metadata")?;
    if dm.len() != 4 {
        bail!("expected 4 sparse dim metadata entries, got {}", dm.len());
    }
    if shape.len() != 4 || shape[1] != 1 || shape[2] != 1 {
        bail!("unsupported sparse tensor shape {shape:?}");
    }
    let rows = shape[0] as usize;
    let cols = shape[3] as usize;
    let m0 = dm.get(0);
    let m1 = dm.get(1);
    let m2 = dm.get(2);
    let m3 = dm.get(3);
    // DimensionType: 0 = DENSE, 1 = SPARSE_CSR.
    if m0.format().0 != 0 || m0.dense_size() != rows as i32 {
        bail!("unexpected sparse metadata for dimension 0");
    }
    if m1.format().0 != 0 || m1.dense_size() != 1 {
        bail!("unexpected sparse metadata for dimension 1");
    }
    if m2.format().0 != 0 || m2.dense_size() != 1 {
        bail!("unexpected sparse metadata for dimension 2");
    }
    if m3.format().0 != 1 || m3.dense_size() != 0 {
        bail!("unexpected sparse metadata for dimension 3");
    }
    let segs = sparse_dim_vector(&m3, true)?;
    let idxs = sparse_dim_vector(&m3, false)?;
    if segs.len() != rows + 1 || segs[0] != 0 || *segs.last().unwrap() != idxs.len() {
        bail!("invalid sparse CSR segments");
    }
    if segs.windows(2).any(|w| w[0] > w[1]) {
        bail!("sparse CSR segments are not monotonic");
    }
    if data.len() != idxs.len() * 2 {
        bail!(
            "sparse value buffer has {} bytes, expected {}",
            data.len(),
            idxs.len() * 2
        );
    }
    let mut dense = vec![0f32; rows * cols];
    for r in 0..rows {
        for k in segs[r]..segs[r + 1] {
            let c = idxs[k];
            if c >= cols {
                bail!("sparse column index {c} out of range (cols={cols})");
            }
            let h = u16::from_le_bytes([data[k * 2], data[k * 2 + 1]]);
            dense[r * cols + c] = f16_to_f32(h);
        }
    }
    Ok(dense)
}

fn convert_f16_to_f32(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() % 2 != 0 {
        bail!("float16 tensor has odd byte length {}", data.len());
    }
    let n = data.len() / 2;
    let mut out = Vec::with_capacity(n * 4);
    for i in 0..n {
        let h = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
        out.extend_from_slice(&f16_to_f32(h).to_le_bytes());
    }
    Ok(out)
}

fn read_options(op: &fb::Operator<'_>) -> Result<OptPlan> {
    let tag = op.builtin_options_type().0;
    Ok(match tag {
        BUILTIN_OPTIONS_NONE => OptPlan::None,
        BUILTIN_OPTIONS_CONV_2D => {
            let o = op
                .builtin_options_as_conv_2_doptions()
                .context("Conv2D operator without Conv2DOptions")?;
            OptPlan::Conv2D {
                padding: o.padding().0,
                stride_w: o.stride_w(),
                stride_h: o.stride_h(),
                fused: o.fused_activation_function().0,
                dilation_w: o.dilation_w_factor(),
                dilation_h: o.dilation_h_factor(),
            }
        }
        BUILTIN_OPTIONS_DEPTHWISE_CONV_2D => {
            let o = op
                .builtin_options_as_depthwise_conv_2_doptions()
                .context("DepthwiseConv2D operator without options")?;
            OptPlan::DepthwiseConv2D {
                padding: o.padding().0,
                stride_w: o.stride_w(),
                stride_h: o.stride_h(),
                depth_multiplier: o.depth_multiplier(),
                fused: o.fused_activation_function().0,
                dilation_w: o.dilation_w_factor(),
                dilation_h: o.dilation_h_factor(),
            }
        }
        BUILTIN_OPTIONS_POOL_2D => {
            let o = op
                .builtin_options_as_pool_2_doptions()
                .context("MaxPool2D operator without Pool2DOptions")?;
            OptPlan::Pool2D {
                padding: o.padding().0,
                stride_w: o.stride_w(),
                stride_h: o.stride_h(),
                filter_w: o.filter_width(),
                filter_h: o.filter_height(),
                fused: o.fused_activation_function().0,
            }
        }
        BUILTIN_OPTIONS_CONCATENATION => {
            let o = op
                .builtin_options_as_concatenation_options()
                .context("CONCATENATION operator without options")?;
            OptPlan::Concatenation {
                axis: o.axis(),
                fused: o.fused_activation_function().0,
            }
        }
        BUILTIN_OPTIONS_ADD => {
            let o = op
                .builtin_options_as_add_options()
                .context("ADD operator without AddOptions")?;
            OptPlan::Add {
                fused: o.fused_activation_function().0,
                pot_scale_int16: o.pot_scale_int16(),
            }
        }
        BUILTIN_OPTIONS_PAD => {
            op.builtin_options_as_pad_options()
                .context("PAD operator without PadOptions")?;
            OptPlan::Pad
        }
        BUILTIN_OPTIONS_RESIZE_BILINEAR => {
            let o = op
                .builtin_options_as_resize_bilinear_options()
                .context("RESIZE_BILINEAR operator without options")?;
            if !o.half_pixel_centers() || o.align_corners() {
                bail!("only half-pixel-center, non-align-corners RESIZE_BILINEAR is supported");
            }
            OptPlan::ResizeBilinear
        }
        BUILTIN_OPTIONS_DEPTH_TO_SPACE => {
            let o = op
                .builtin_options_as_depth_to_space_options()
                .context("DEPTH_TO_SPACE operator without options")?;
            OptPlan::DepthToSpace {
                block_size: o.block_size(),
            }
        }
        other => bail!("unsupported TFLite builtin options type {other}"),
    })
}

fn ensure_code(codes: &mut Vec<CodePlan>, resolved: &mut Vec<i32>, code: i32) -> u32 {
    if let Some(pos) = resolved.iter().position(|&c| c == code) {
        return pos as u32;
    }
    let deprecated = if code > 127 { 127 } else { code as i8 };
    codes.push(CodePlan {
        deprecated,
        custom_code: None,
        version: 1,
        builtin_code: code,
    });
    resolved.push(code);
    (codes.len() - 1) as u32
}

fn resolve_alias(alias: &HashMap<i32, i32>, mut t: i32) -> i32 {
    let mut steps = 0usize;
    while let Some(&next) = alias.get(&t) {
        if next == t {
            break;
        }
        t = next;
        steps += 1;
        if steps > 100_000 {
            break;
        }
    }
    t
}

/// Bilinear resize weight matrix `Yt` for one spatial dimension.
///
/// Returns a row-major `[in_size, out_size]` matrix where
/// `Yt[i, o]` is the weight of input row `i` in output row `o`, matching
/// TensorFlow's `ComputeInterpolationValues` with `half_pixel_centers=true`
/// and `align_corners=false`.
fn bilinear_matrix_transposed(in_size: usize, out_size: usize) -> Result<Vec<f32>> {
    if in_size == 0 || out_size == 0 {
        bail!("empty resize dimension");
    }
    let scale = in_size as f32 / out_size as f32;
    let mut m = vec![0f32; in_size * out_size];
    for o in 0..out_size {
        let scaled = (o as f32 + 0.5) * scale - 0.5;
        let fl = scaled.floor() as i32;
        if fl >= in_size as i32 {
            bail!("resize interpolation lower bound out of range");
        }
        let lower = fl.max(0) as usize;
        let upper = (scaled.ceil() as i32)
            .min(in_size as i32 - 1)
            .max(0) as usize;
        if lower >= in_size || upper >= in_size {
            bail!("resize interpolation bound out of range");
        }
        let frac = scaled - lower as f32;
        for i in 0..in_size {
            let mut w = 0f32;
            if i == lower {
                w += 1.0 - frac;
            }
            if i == upper {
                w += frac;
            }
            if w != 0.0 {
                m[i * out_size + o] = w;
            }
        }
    }
    Ok(m)
}

struct Graph {
    tensors: Vec<TensorPlan>,
    ops: Vec<OpPlan>,
    used_names: HashSet<String>,
    new_counter: usize,
    transpose_code: u32,
    reshape_code: u32,
    matmul_code: u32,
}

impl Graph {
    fn add_tensor(&mut self, shape: Vec<i32>, type_: i8, data: Option<Vec<u8>>, tag: &str) -> i32 {
        let name = loop {
            self.new_counter += 1;
            let cand = format!("rw/{tag}/{}", self.new_counter);
            if self.used_names.insert(cand.clone()) {
                break cand;
            }
        };
        let idx = self.tensors.len() as i32;
        self.tensors.push(TensorPlan {
            shape,
            type_,
            data,
            name,
            sparse: None,
        });
        idx
    }

    fn new_activation(&mut self, shape: Vec<i32>, tag: &str) -> i32 {
        self.add_tensor(shape, 0, None, tag)
    }

    fn const_f32(&mut self, shape: Vec<i32>, values: &[f32]) -> Result<i32> {
        let n = shape_elems(&shape)?;
        if n != values.len() {
            bail!(
                "constant shape {shape:?} has {n} elements, got {}",
                values.len()
            );
        }
        Ok(self.add_tensor(shape, 0, Some(f32_data(values)), "f32"))
    }

    fn const_i32(&mut self, shape: Vec<i32>, values: &[i32]) -> Result<i32> {
        let n = shape_elems(&shape)?;
        if n != values.len() {
            bail!("constant shape {shape:?} has {n} elements, got {}", values.len());
        }
        Ok(self.add_tensor(shape, 2, Some(i32_data(values)), "i32"))
    }

    fn push_op(&mut self, opcode_index: u32, inputs: Vec<i32>, outputs: Vec<i32>, options: OptPlan) {
        self.ops.push(OpPlan {
            opcode_index,
            inputs,
            outputs,
            options,
        });
    }

    fn reshape(&mut self, input: i32, out: i32, shape: &[i32]) -> Result<()> {
        let shp = self.const_i32(vec![shape.len() as i32], shape)?;
        self.push_op(self.reshape_code, vec![input, shp], vec![out], OptPlan::None);
        Ok(())
    }

    fn transpose(&mut self, input: i32, out: i32, perm: &[i32]) -> Result<()> {
        let p = self.const_i32(vec![perm.len() as i32], perm)?;
        self.push_op(self.transpose_code, vec![input, p], vec![out], OptPlan::Transpose);
        Ok(())
    }

    /// Emit the exact equivalent of a half-pixel-center bilinear resize for
    /// `[1, H, W, C] -> [1, OH, OW, C]`.
    fn emit_resize_bilinear(&mut self, in_t: i32, out_t: i32) -> Result<()> {
        let in_shape = self
            .tensors
            .get(in_t as usize)
            .with_context(|| format!("resize input tensor {in_t} out of range"))?
            .shape
            .clone();
        let out_shape = self
            .tensors
            .get(out_t as usize)
            .with_context(|| format!("resize output tensor {out_t} out of range"))?
            .shape
            .clone();
        if in_shape.len() != 4 || in_shape[0] != 1 {
            bail!("RESIZE_BILINEAR input must be [1,H,W,C], got {in_shape:?}");
        }
        if out_shape.len() != 4 || out_shape[0] != 1 || out_shape[3] != in_shape[3] {
            bail!("RESIZE_BILINEAR output shape mismatch: {in_shape:?} -> {out_shape:?}");
        }
        let (h, w, c) = (in_shape[1], in_shape[2], in_shape[3]);
        let (oh, ow) = (out_shape[1], out_shape[2]);
        if h <= 0 || w <= 0 || c <= 0 || oh <= 0 || ow <= 0 {
            bail!("RESIZE_BILINEAR with empty dimension: {in_shape:?} -> {out_shape:?}");
        }
        let (hu, wu, ohu, owu) = (h as usize, w as usize, oh as usize, ow as usize);
        let yt = bilinear_matrix_transposed(hu, ohu)?;
        let xt = bilinear_matrix_transposed(wu, owu)?;
        let yt_t = self.const_f32(vec![h, oh], &yt)?;
        let xt_t = self.const_f32(vec![w, ow], &xt)?;

        // 1. [1,H,W,C] -> [1,W,C,H]
        let t1 = self.new_activation(vec![1, w, c, h], "rs1");
        self.transpose(in_t, t1, &[0, 2, 3, 1])?;
        // 2. [W*C, H]
        let t2 = self.new_activation(vec![w * c, h], "rs2");
        self.reshape(t1, t2, &[w * c, h])?;
        // 3. [W*C, OH] = [W*C, H] @ Yt
        let t3 = self.new_activation(vec![w * c, oh], "rs3");
        self.push_op(self.matmul_code, vec![t2, yt_t], vec![t3], OptPlan::BatchMatMul);
        // 4. [1, W, C, OH]
        let t4 = self.new_activation(vec![1, w, c, oh], "rs4");
        self.reshape(t3, t4, &[1, w, c, oh])?;
        // 5. [1, OH, W, C]
        let t5 = self.new_activation(vec![1, oh, w, c], "rs5");
        self.transpose(t4, t5, &[0, 3, 1, 2])?;
        // 6. [1, OH, C, W]
        let t6 = self.new_activation(vec![1, oh, c, w], "rs6");
        self.transpose(t5, t6, &[0, 1, 3, 2])?;
        // 7. [OH*C, W]
        let t7 = self.new_activation(vec![oh * c, w], "rs7");
        self.reshape(t6, t7, &[oh * c, w])?;
        // 8. [OH*C, OW] = [OH*C, W] @ Xt
        let t8 = self.new_activation(vec![oh * c, ow], "rs8");
        self.push_op(self.matmul_code, vec![t7, xt_t], vec![t8], OptPlan::BatchMatMul);
        // 9. [1, OH, C, OW]
        let t9 = self.new_activation(vec![1, oh, c, ow], "rs9");
        self.reshape(t8, t9, &[1, oh, c, ow])?;
        // 10. [1, OH, OW, C]
        self.transpose(t9, out_t, &[0, 1, 3, 2])?;
        Ok(())
    }

    /// Emit the exact equivalent of TFLite `DEPTH_TO_SPACE` (NHWC) for
    /// `[1, H, W, B*B*D] -> [1, H*B, W*B, D]`.
    fn emit_depth_to_space(&mut self, in_t: i32, out_t: i32, block: i32) -> Result<()> {
        let in_shape = self
            .tensors
            .get(in_t as usize)
            .with_context(|| format!("depth-to-space input tensor {in_t} out of range"))?
            .shape
            .clone();
        let out_shape = self
            .tensors
            .get(out_t as usize)
            .with_context(|| format!("depth-to-space output tensor {out_t} out of range"))?
            .shape
            .clone();
        if block <= 0 {
            bail!("DEPTH_TO_SPACE block_size must be positive, got {block}");
        }
        if in_shape.len() != 4 || in_shape[0] != 1 || out_shape.len() != 4 || out_shape[0] != 1 {
            bail!("DEPTH_TO_SPACE expects 4D batch-1 tensors: {in_shape:?} -> {out_shape:?}");
        }
        let (h, w, cin) = (in_shape[1], in_shape[2], in_shape[3]);
        let (oh, ow, d) = (out_shape[1], out_shape[2], out_shape[3]);
        if cin != d * block * block || oh != h * block || ow != w * block {
            bail!("DEPTH_TO_SPACE shape mismatch: {in_shape:?} -> {out_shape:?} block {block}");
        }
        // The channel axis splits as (B, B, D) with the first B indexing the
        // vertical sub-pixel and the second B the horizontal one:
        //   X[0,h,w, b1*B*D + b2*D + d]
        // Layout preserving reshape to [1,H,W,B,B*D]:
        let t1 = self.new_activation(vec![1, h, w, block, block * d], "d2s1");
        self.reshape(in_t, t1, &[1, h, w, block, block * d])?;
        // [1,H,B,W,B*D] moves the vertical sub-pixel next to H and the
        // horizontal sub-pixel next to W.
        let t2 = self.new_activation(vec![1, h, block, w, block * d], "d2s2");
        self.transpose(t1, t2, &[0, 1, 3, 2, 4])?;
        // [1,H*B,W*B,D]: row-major layout of (H,B,W,B,D) equals
        // (H*B, W*B, D), because d stays the fastest-changing index.
        self.reshape(t2, out_t, &[1, oh, ow, d])?;
        Ok(())
    }
}

/// Phase 1 of the rewrite: parse the original model into a mutable plan.
pub fn rewrite_tflite(data: &[u8]) -> Result<Vec<u8>> {
    let model = fb::root_as_model(data).map_err(|e| anyhow!("invalid TFLite flatbuffer: {e}"))?;

    let sgs = model.subgraphs().context("model has no subgraphs")?;
    if sgs.len() != 1 {
        bail!("expected exactly one subgraph, found {}", sgs.len());
    }
    let sg = sgs.get(0);

    let version = model.version();
    let description = model.description().unwrap_or("").to_string();

    // Operator codes.
    let code_vec = model.operator_codes().context("model has no operator codes")?;
    let mut codes: Vec<CodePlan> = Vec::with_capacity(code_vec.len());
    let mut resolved_codes: Vec<i32> = Vec::with_capacity(code_vec.len());
    for i in 0..code_vec.len() {
        let c = code_vec.get(i);
        let deprecated = c.deprecated_builtin_code();
        let builtin = c.builtin_code().0;
        let resolved = if deprecated as i32 == 127 {
            builtin
        } else {
            deprecated as i32
        };
        resolved_codes.push(resolved);
        codes.push(CodePlan {
            deprecated,
            custom_code: c.custom_code().map(|s| s.to_string()),
            version: c.version(),
            builtin_code: builtin,
        });
    }

    // Tensors.
    let buffers = model.buffers().context("model has no buffers")?;
    let tensor_vec = sg.tensors().context("subgraph has no tensors")?;
    let mut tensors: Vec<TensorPlan> = Vec::with_capacity(tensor_vec.len());
    for i in 0..tensor_vec.len() {
        let t = tensor_vec.get(i);
        let shape: Vec<i32> = t.shape().map(|v| v.iter().collect()).unwrap_or_default();
        let type_ = t.type_().0;
        let bidx = t.buffer() as usize;
        let data = if bidx < buffers.len() {
            let buf = buffers.get(bidx);
            match buf.data() {
                Some(v) if v.len() > 0 => Some(v.bytes().to_vec()),
                _ => None,
            }
        } else {
            bail!("tensor {i} references buffer {bidx} out of range");
        };
        let sparse = if t.sparsity().is_some() {
            let d = data
                .as_deref()
                .with_context(|| format!("sparse tensor {i} has no data"))?;
            Some(
                decode_sparse_f16(&t, &shape, d)
                    .with_context(|| format!("decoding sparse tensor {i}"))?,
            )
        } else {
            None
        };
        let raw_name = t.name().unwrap_or("");
        let name = if raw_name.is_empty() {
            format!("tensor_{i}")
        } else {
            raw_name.to_string()
        };
        tensors.push(TensorPlan {
            shape,
            type_,
            data,
            name,
            sparse,
        });
    }

    // Subgraph interface.
    let inputs: Vec<i32> = sg
        .inputs()
        .context("subgraph has no inputs")?
        .iter()
        .collect();
    let outputs: Vec<i32> = sg
        .outputs()
        .context("subgraph has no outputs")?
        .iter()
        .collect();

    // Operators.
    let op_vec = sg.operators().context("subgraph has no operators")?;
    let mut raw_ops: Vec<RawOp> = Vec::with_capacity(op_vec.len());
    for i in 0..op_vec.len() {
        let op = op_vec.get(i);
        let oi = op.opcode_index() as usize;
        if oi >= resolved_codes.len() {
            bail!("operator {i} has invalid opcode_index {oi}");
        }
        let code = resolved_codes[oi];
        let ins: Vec<i32> = op.inputs().map(|v| v.iter().collect()).unwrap_or_default();
        let outs: Vec<i32> = op.outputs().map(|v| v.iter().collect()).unwrap_or_default();
        let options = read_options(&op).with_context(|| format!("reading options of operator {i} (code {code})"))?;
        raw_ops.push(RawOp {
            opcode_index: oi as u32,
            code,
            inputs: ins,
            outputs: outs,
            options,
        });
    }

    // Fold DENSIFY (sparse float16 -> dense float16) into sparse constants.
    let mut alias: HashMap<i32, i32> = HashMap::new();
    for op in &raw_ops {
        if op.code != OP_DENSIFY {
            continue;
        }
        if op.inputs.len() != 1 || op.outputs.len() != 1 {
            bail!("DENSIFY expects one input and one output");
        }
        let ti = op.inputs[0];
        let to = op.outputs[0];
        let t = tensors
            .get_mut(ti as usize)
            .with_context(|| format!("DENSIFY input tensor {ti} out of range"))?;
        if t.type_ != 1 {
            bail!("DENSIFY input tensor {ti} is not FLOAT16 (type {})", t.type_);
        }
        let dense = t
            .sparse
            .take()
            .with_context(|| format!("DENSIFY input tensor {ti} has no sparsity metadata"))?;
        t.type_ = 0;
        t.data = Some(f32_data(&dense));
        alias.insert(to, ti);
    }

    // Fold DEQUANTIZE (float16 -> float32) into float32 constants.
    for op in &raw_ops {
        if op.code != OP_DEQUANTIZE {
            continue;
        }
        if op.inputs.len() != 1 || op.outputs.len() != 1 {
            bail!("DEQUANTIZE expects one input and one output");
        }
        let src = resolve_alias(&alias, op.inputs[0]);
        let to = op.outputs[0];
        let t = tensors
            .get_mut(src as usize)
            .with_context(|| format!("DEQUANTIZE input tensor {src} out of range"))?;
        match t.type_ {
            0 => {}
            1 => {
                let expected = shape_elems(&t.shape)? * 2;
                let raw = t
                    .data
                    .as_ref()
                    .with_context(|| format!("DEQUANTIZE input tensor {src} has no constant data"))?;
                if raw.len() != expected {
                    bail!(
                        "DEQUANTIZE input tensor {src} has {} data bytes, expected {expected}",
                        raw.len()
                    );
                }
                t.data = Some(convert_f16_to_f32(raw)?);
                t.type_ = 0;
                t.sparse = None;
            }
            other => bail!("DEQUANTIZE input tensor {src} has unsupported type {other}"),
        }
        alias.insert(to, src);
    }

    // Reserve opcodes required by the rewrite (unused codes are harmless).
    let transpose_code = ensure_code(&mut codes, &mut resolved_codes, OP_TRANSPOSE);
    let reshape_code = ensure_code(&mut codes, &mut resolved_codes, OP_RESHAPE);
    let matmul_code = ensure_code(&mut codes, &mut resolved_codes, OP_BATCH_MATMUL);

    let used_names: HashSet<String> = tensors.iter().map(|t| t.name.clone()).collect();
    let mut graph = Graph {
        tensors,
        ops: Vec::new(),
        used_names,
        new_counter: 0,
        transpose_code,
        reshape_code,
        matmul_code,
    };

    for op in &raw_ops {
        match op.code {
            OP_DENSIFY | OP_DEQUANTIZE => {}
            OP_RESIZE_BILINEAR => {
                if op.inputs.is_empty() || op.outputs.len() != 1 {
                    bail!("RESIZE_BILINEAR expects an input tensor and one output");
                }
                graph
                    .emit_resize_bilinear(op.inputs[0], op.outputs[0])
                    .context("rewriting RESIZE_BILINEAR")?;
            }
            OP_DEPTH_TO_SPACE => {
                if op.inputs.len() != 1 || op.outputs.len() != 1 {
                    bail!("DEPTH_TO_SPACE expects one input and one output");
                }
                let block = match op.options {
                    OptPlan::DepthToSpace { block_size } => block_size,
                    _ => bail!("DEPTH_TO_SPACE operator without DepthToSpaceOptions"),
                };
                graph
                    .emit_depth_to_space(op.inputs[0], op.outputs[0], block)
                    .context("rewriting DEPTH_TO_SPACE")?;
            }
            _ => {
                graph.ops.push(OpPlan {
                    opcode_index: op.opcode_index,
                    inputs: op.inputs.clone(),
                    outputs: op.outputs.clone(),
                    options: op.options.clone(),
                });
            }
        }
    }

    // Rewire consumers of folded tensors.
    for op in &mut graph.ops {
        for x in &mut op.inputs {
            *x = resolve_alias(&alias, *x);
        }
    }
    let outputs: Vec<i32> = outputs.iter().map(|&t| resolve_alias(&alias, t)).collect();

    let plan = Plan {
        version,
        description,
        codes,
        tensors: graph.tensors,
        ops: graph.ops,
        inputs,
        outputs,
    };
    serialize_plan(&plan)
}

struct Plan {
    version: u32,
    description: String,
    codes: Vec<CodePlan>,
    tensors: Vec<TensorPlan>,
    ops: Vec<OpPlan>,
    inputs: Vec<i32>,
    outputs: Vec<i32>,
}

fn serialize_plan(plan: &Plan) -> Result<Vec<u8>> {
    let mut fbb = FlatBufferBuilder::new();

    // Buffers: index 0 is the empty bootstrap buffer; every constant tensor
    // gets its own buffer.
    let empty_buffer = fb::Buffer::create(&mut fbb, &fb::BufferArgs { data: None });
    let mut buffer_offsets = vec![empty_buffer];
    let mut tensor_buffer_idx: Vec<u32> = Vec::with_capacity(plan.tensors.len());
    for t in &plan.tensors {
        match &t.data {
            Some(data) => {
                if data.is_empty() {
                    bail!("tensor {:?} has empty constant data", t.name);
                }
                let dv = fbb.create_vector(data);
                let b = fb::Buffer::create(&mut fbb, &fb::BufferArgs { data: Some(dv) });
                tensor_buffer_idx.push(buffer_offsets.len() as u32);
                buffer_offsets.push(b);
            }
            None => tensor_buffer_idx.push(0),
        }
    }

    // Tensors.
    let mut tensor_offsets = Vec::with_capacity(plan.tensors.len());
    for (i, t) in plan.tensors.iter().enumerate() {
        let shape_vec = fbb.create_vector(&t.shape);
        let name_off = fbb.create_string(&t.name);
        let table = fb::Tensor::create(
            &mut fbb,
            &fb::TensorArgs {
                shape: Some(shape_vec),
                type_: fb::TensorType(t.type_),
                buffer: tensor_buffer_idx[i],
                name: Some(name_off),
                ..Default::default()
            },
        );
        tensor_offsets.push(table);
    }

    // Operator codes.
    let mut code_offsets = Vec::with_capacity(plan.codes.len());
    for c in &plan.codes {
        let custom = match &c.custom_code {
            Some(s) => Some(fbb.create_string(s)),
            None => None,
        };
        let table = fb::OperatorCode::create(
            &mut fbb,
            &fb::OperatorCodeArgs {
                deprecated_builtin_code: c.deprecated,
                custom_code: custom,
                version: c.version,
                builtin_code: fb::BuiltinOperator(c.builtin_code),
            },
        );
        code_offsets.push(table);
    }

    // Operators.
    let mut op_offsets = Vec::with_capacity(plan.ops.len());
    for op in &plan.ops {
        let (tag, opt): (u8, Option<flatbuffers::WIPOffset<flatbuffers::UnionWIPOffset>>) =
            match &op.options {
                OptPlan::None => (BUILTIN_OPTIONS_NONE, None),
                OptPlan::Conv2D {
                    padding,
                    stride_w,
                    stride_h,
                    fused,
                    dilation_w,
                    dilation_h,
                } => {
                    let o = fb::Conv2DOptions::create(
                        &mut fbb,
                        &fb::Conv2DOptionsArgs {
                            padding: fb::Padding(*padding),
                            stride_w: *stride_w,
                            stride_h: *stride_h,
                            fused_activation_function: fb::ActivationFunctionType(*fused),
                            dilation_w_factor: *dilation_w,
                            dilation_h_factor: *dilation_h,
                        },
                    );
                    (BUILTIN_OPTIONS_CONV_2D, Some(o.as_union_value()))
                }
                OptPlan::DepthwiseConv2D {
                    padding,
                    stride_w,
                    stride_h,
                    depth_multiplier,
                    fused,
                    dilation_w,
                    dilation_h,
                } => {
                    let o = fb::DepthwiseConv2DOptions::create(
                        &mut fbb,
                        &fb::DepthwiseConv2DOptionsArgs {
                            padding: fb::Padding(*padding),
                            stride_w: *stride_w,
                            stride_h: *stride_h,
                            depth_multiplier: *depth_multiplier,
                            fused_activation_function: fb::ActivationFunctionType(*fused),
                            dilation_w_factor: *dilation_w,
                            dilation_h_factor: *dilation_h,
                        },
                    );
                    (BUILTIN_OPTIONS_DEPTHWISE_CONV_2D, Some(o.as_union_value()))
                }
                OptPlan::Pool2D {
                    padding,
                    stride_w,
                    stride_h,
                    filter_w,
                    filter_h,
                    fused,
                } => {
                    let o = fb::Pool2DOptions::create(
                        &mut fbb,
                        &fb::Pool2DOptionsArgs {
                            padding: fb::Padding(*padding),
                            stride_w: *stride_w,
                            stride_h: *stride_h,
                            filter_width: *filter_w,
                            filter_height: *filter_h,
                            fused_activation_function: fb::ActivationFunctionType(*fused),
                        },
                    );
                    (BUILTIN_OPTIONS_POOL_2D, Some(o.as_union_value()))
                }
                OptPlan::Concatenation { axis, fused } => {
                    let o = fb::ConcatenationOptions::create(
                        &mut fbb,
                        &fb::ConcatenationOptionsArgs {
                            axis: *axis,
                            fused_activation_function: fb::ActivationFunctionType(*fused),
                        },
                    );
                    (BUILTIN_OPTIONS_CONCATENATION, Some(o.as_union_value()))
                }
                OptPlan::Add {
                    fused,
                    pot_scale_int16,
                } => {
                    let o = fb::AddOptions::create(
                        &mut fbb,
                        &fb::AddOptionsArgs {
                            fused_activation_function: fb::ActivationFunctionType(*fused),
                            pot_scale_int16: *pot_scale_int16,
                        },
                    );
                    (BUILTIN_OPTIONS_ADD, Some(o.as_union_value()))
                }
                OptPlan::Pad => {
                    let o = fb::PadOptions::create(&mut fbb, &fb::PadOptionsArgs {});
                    (BUILTIN_OPTIONS_PAD, Some(o.as_union_value()))
                }
                OptPlan::Transpose => {
                    let o = fb::TransposeOptions::create(&mut fbb, &fb::TransposeOptionsArgs {});
                    (BUILTIN_OPTIONS_TRANSPOSE, Some(o.as_union_value()))
                }
                OptPlan::BatchMatMul => {
                    let o = fb::BatchMatMulOptions::create(
                        &mut fbb,
                        &fb::BatchMatMulOptionsArgs {
                            adj_x: false,
                            adj_y: false,
                            asymmetric_quantize_inputs: false,
                        },
                    );
                    (BUILTIN_OPTIONS_BATCH_MATMUL, Some(o.as_union_value()))
                }
                OptPlan::ResizeBilinear | OptPlan::DepthToSpace { .. } => {
                    bail!("internal error: rewritten operator left in plan")
                }
            };
        let ins = fbb.create_vector(&op.inputs);
        let outs = fbb.create_vector(&op.outputs);
        let table = fb::Operator::create(
            &mut fbb,
            &fb::OperatorArgs {
                opcode_index: op.opcode_index,
                inputs: Some(ins),
                outputs: Some(outs),
                builtin_options_type: fb::BuiltinOptions(tag),
                builtin_options: opt,
                custom_options: None,
                custom_options_format: fb::CustomOptionsFormat::FLEXBUFFERS,
                mutating_variable_inputs: None,
                intermediates: None,
            },
        );
        op_offsets.push(table);
    }

    // Subgraph.
    let tensors_vec = fbb.create_vector(&tensor_offsets);
    let inputs_vec = fbb.create_vector(&plan.inputs);
    let outputs_vec = fbb.create_vector(&plan.outputs);
    let ops_vec = fbb.create_vector(&op_offsets);
    let sg_name = fbb.create_string("main");
    let sg = fb::SubGraph::create(
        &mut fbb,
        &fb::SubGraphArgs {
            tensors: Some(tensors_vec),
            inputs: Some(inputs_vec),
            outputs: Some(outputs_vec),
            operators: Some(ops_vec),
            name: Some(sg_name),
        },
    );
    let sgs_vec = fbb.create_vector(&[sg]);
    let codes_vec = fbb.create_vector(&code_offsets);
    let desc = fbb.create_string(&plan.description);
    let buffers_vec = fbb.create_vector(&buffer_offsets);
    let model = fb::Model::create(
        &mut fbb,
        &fb::ModelArgs {
            version: plan.version,
            operator_codes: Some(codes_vec),
            subgraphs: Some(sgs_vec),
            description: Some(desc),
            buffers: Some(buffers_vec),
            ..Default::default()
        },
    );
    fb::finish_model_buffer(&mut fbb, model);
    Ok(fbb.finished_data().to_vec())
}

// ---------------------------------------------------------------------------
// TensorFlow Lite runtime via tract
// ---------------------------------------------------------------------------

fn wait_all_concrete(fact: &TypedFact, what: &str) -> Result<Vec<usize>> {
    fact.shape
        .as_concrete()
        .map(|s| s.to_vec())
        .with_context(|| format!("model {what} shape is not concrete: {:?}", fact.shape))
}

fn load_rewritten(data: &[u8]) -> Result<TypedRunnableModel<TypedModel>> {
    let rewritten = rewrite_tflite(data)?;
    let mut cursor = Cursor::new(rewritten);
    let model = tract_tflite::tflite()
        .model_for_read(&mut cursor)
        .context("tract could not load rewritten model")?
        .into_optimized()
        .context("tract could not optimize rewritten model")?
        .into_runnable()
        .context("tract could not build runnable plan")?;
    Ok(model)
}

fn output_numel(model: &TypedRunnableModel<TypedModel>) -> Result<Vec<Vec<usize>>> {
    let mut out = Vec::new();
    for o in &model.model().outputs {
        let fact = model.model().outlet_fact(*o)?;
        out.push(wait_all_concrete(fact, "output")?);
    }
    Ok(out)
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

// ---------------------------------------------------------------------------
// Detector
// ---------------------------------------------------------------------------

const DETECTOR_SIZE: usize = 224;
const DETECTOR_ANCHORS: usize = 2254;
const DETECTOR_THRESHOLD: f32 = -0.65;

fn detector_centers() -> Vec<[f32; 2]> {
    let mut centers = Vec::with_capacity(DETECTOR_ANCHORS);
    for (s, k) in [(8usize, 2usize), (16, 2), (32, 6)] {
        for y in 0..(DETECTOR_SIZE / s) {
            for x in 0..(DETECTOR_SIZE / s) {
                for _ in 0..k {
                    centers.push([(x as f32 + 0.5) * s as f32, (y as f32 + 0.5) * s as f32]);
                }
            }
        }
    }
    centers
}

/// MediaPipe pose detector (`pose_detection.tflite`) running on tract.
pub struct Detector {
    model: TypedRunnableModel<TypedModel>,
    score_idx: usize,
    coord_idx: usize,
    centers: Vec<[f32; 2]>,
}

impl Detector {
    pub fn from_tflite(data: &[u8]) -> Result<Self> {
        let model = load_rewritten(data).context("loading pose detector")?;
        {
            let m = model.model();
            let inp = wait_all_concrete(m.outlet_fact(m.inputs[0])?, "detector input")?;
            if inp != [1, DETECTOR_SIZE, DETECTOR_SIZE, 3] {
                bail!("expected detector input [1,224,224,3], got {inp:?}");
            }
        }
        let shapes = output_numel(&model)?;
        let mut score_idx = None;
        let mut coord_idx = None;
        for (i, shape) in shapes.iter().enumerate() {
            match numel(shape) {
                DETECTOR_ANCHORS => score_idx = Some(i),
                27048 => coord_idx = Some(i),
                _ => {}
            }
        }
        let score_idx = score_idx.context("detector model has no 2254-element output")?;
        let coord_idx = coord_idx.context("detector model has no 27048-element output")?;
        let centers = detector_centers();
        Ok(Self {
            model,
            score_idx,
            coord_idx,
            centers,
        })
    }

    /// Run one detection crop. Returns rows of
    /// `[kp2.x, kp2.y, 2*|kp2-kp3|, confidence, kp4.x, kp4.y]` in source pixels.
    pub fn predict(
        &self,
        image: &RgbImage,
        center: [f32; 2],
        side: f32,
    ) -> Result<Vec<[f32; 6]>> {
        if !(side > 0.0) || !side.is_finite() {
            bail!("detector crop side must be positive, got {side}");
        }
        let sc = DETECTOR_SIZE as f32 / side;
        let tx = 112.0 - center[0] * sc;
        let ty = 112.0 - center[1] * sc;
        let input = warp_affine_rgb(
            image,
            DETECTOR_SIZE,
            DETECTOR_SIZE,
            sc,
            sc,
            tx,
            ty,
            false,
            1.0 / 127.5,
            -1.0,
        );
        let arr = tract_ndarray::Array4::<f32>::from_shape_vec(
            (1, DETECTOR_SIZE, DETECTOR_SIZE, 3),
            input,
        )
        .map_err(|e| anyhow!("detector input reshape failed: {e}"))?;
        let tensor: Tensor = arr.into();
        let outputs = self.model.run(tvec!(tensor.into()))?;
        let scores_view = outputs[self.score_idx].to_array_view::<f32>()?;
        let scores = scores_view
            .as_slice()
            .context("detector score output is not contiguous")?;
        if scores.len() < DETECTOR_ANCHORS {
            bail!(
                "detector score output has {} values, expected {DETECTOR_ANCHORS}",
                scores.len()
            );
        }
        let coords_view = outputs[self.coord_idx].to_array_view::<f32>()?;
        let coords = coords_view
            .as_slice()
            .context("detector coordinate output is not contiguous")?;
        if coords.len() < DETECTOR_ANCHORS * 12 {
            bail!(
                "detector coordinate output has {} values, expected {}",
                coords.len(),
                DETECTOR_ANCHORS * 12
            );
        }

        let mut rows = Vec::new();
        for k in 0..DETECTOR_ANCHORS {
            let score = scores[k];
            if !(score > DETECTOR_THRESHOLD) {
                continue;
            }
            let c = self.centers[k];
            let mut pts = [[0f32; 2]; 3];
            for (j, p) in pts.iter_mut().enumerate() {
                let ox = coords[k * 12 + j * 2];
                let oy = coords[k * 12 + j * 2 + 1];
                p[0] = (ox + c[0] - 112.0) / sc + center[0];
                p[1] = (oy + c[1] - 112.0) / sc + center[1];
            }
            let size = 2.0 * ((pts[0][0] - pts[1][0]).powi(2) + (pts[0][1] - pts[1][1]).powi(2)).sqrt();
            let conf = 1.0 / (1.0 + (-score).exp());
            rows.push([pts[0][0], pts[0][1], size, conf, pts[2][0], pts[2][1]]);
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------------
// Landmark
// ---------------------------------------------------------------------------

const LANDMARK_SIZE: usize = 256;

/// 1-based? No: the MediaPipe pose landmark flip permutation (33 indices).
const LANDMARK_FLIP: [usize; 33] = [
    0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26,
    25, 28, 27, 30, 29, 32, 31,
];

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// MediaPipe full pose landmark model (`pose_landmark_full.tflite`) on tract.
pub struct Landmark {
    model: TypedRunnableModel<TypedModel>,
    out_a: usize,    // 195 values: 33 * (x, y, z, visibility, presence)
    out_b: usize,    // 117 values: 33 * (x, y, z) world landmarks
    out_flag: usize, // 1 value: overall detection confidence
}

impl Landmark {
    pub fn from_tflite(data: &[u8]) -> Result<Self> {
        let model = load_rewritten(data).context("loading pose landmark model")?;
        {
            let m = model.model();
            let inp = wait_all_concrete(m.outlet_fact(m.inputs[0])?, "landmark input")?;
            if inp != [1, LANDMARK_SIZE, LANDMARK_SIZE, 3] {
                bail!("expected landmark input [1,256,256,3], got {inp:?}");
            }
        }
        let shapes = output_numel(&model)?;
        let mut out_a = None;
        let mut out_b = None;
        let mut out_flag = None;
        for (i, shape) in shapes.iter().enumerate() {
            match numel(shape) {
                195 => out_a = Some(i),
                117 => out_b = Some(i),
                1 => out_flag = Some(i),
                _ => {}
            }
        }
        Ok(Self {
            model,
            out_a: out_a.context("landmark model has no 195-element output")?,
            out_b: out_b.context("landmark model has no 117-element output")?,
            out_flag: out_flag.context("landmark model has no scalar output")?,
        })
    }

    /// Run one landmark crop centered at `(x, y)` with crop `size`.
    ///
    /// Returns 33 rows of `[x, y, z, confidence]` where z is the negative
    /// world-landmark depth (`-b[:, 2]`).
    pub fn predict(
        &self,
        image: &RgbImage,
        x: f32,
        y: f32,
        size: f32,
        mirror: bool,
    ) -> Result<Vec<[f32; 4]>> {
        if !(size > 0.0) || !size.is_finite() {
            bail!("landmark crop size must be positive, got {size}");
        }
        let k = LANDMARK_SIZE as f32 / (size * 1.24);
        let tx = 128.0 - k * x;
        let ty = 128.0 - k * y;
        let input = warp_affine_rgb(
            image,
            LANDMARK_SIZE,
            LANDMARK_SIZE,
            k,
            k,
            tx,
            ty,
            mirror,
            1.0 / 255.0,
            0.0,
        );
        let arr = tract_ndarray::Array4::<f32>::from_shape_vec(
            (1, LANDMARK_SIZE, LANDMARK_SIZE, 3),
            input,
        )
        .map_err(|e| anyhow!("landmark input reshape failed: {e}"))?;
        let tensor: Tensor = arr.into();
        let outputs = self.model.run(tvec!(tensor.into()))?;

        let views: Vec<_> = (0..3)
            .map(|which| match which {
                0 => &outputs[self.out_a],
                1 => &outputs[self.out_b],
                _ => &outputs[self.out_flag],
            })
            .collect();
        let a_view = views[0].to_array_view::<f32>()?;
        let a_raw = a_view
            .as_slice()
            .context("landmark non-world output is not contiguous")?;
        let b_view = views[1].to_array_view::<f32>()?;
        let b_raw = b_view
            .as_slice()
            .context("landmark world output is not contiguous")?;
        let flag_view = views[2].to_array_view::<f32>()?;
        let flag_raw = flag_view
            .as_slice()
            .context("landmark flag output is not contiguous")?;
        if a_raw.len() < 33 * 5 || b_raw.len() < 33 * 3 || flag_raw.is_empty() {
            bail!(
                "unexpected landmark output sizes: {} {} {}",
                a_raw.len(),
                b_raw.len(),
                flag_raw.len()
            );
        }

        // Apply the mirror permutation exactly like capture.py:
        //   a = a[flip]; b = b[flip]; a[:, 0] = 255 - a[:, 0]
        let mut a = [[0f32; 5]; 33];
        let mut b = [[0f32; 3]; 33];
        for i in 0..33 {
            let src = if mirror { LANDMARK_FLIP[i] } else { i };
            for j in 0..5 {
                a[i][j] = a_raw[src * 5 + j];
            }
            for j in 0..3 {
                b[i][j] = b_raw[src * 3 + j];
            }
            if mirror {
                a[i][0] = 255.0 - a[i][0];
            }
        }

        let flag = flag_raw[0];
        let mut pts = [[0f32; 2]; 33];
        let mut conf = [0f32; 33];
        for i in 0..33 {
            pts[i][0] = (a[i][0] - 128.0) / k + x;
            pts[i][1] = (a[i][1] - 128.0) / k + y;
            let vis = sigmoid(a[i][3].clamp(-35.0, 35.0));
            let pres = sigmoid(a[i][4].clamp(-35.0, 35.0));
            conf[i] = vis.min(pres) * flag;
        }
        let mx = (pts[23][0] + pts[24][0]) * 0.5;
        let my = (pts[23][1] + pts[24][1]) * 0.5;
        let err = ((mx - x).powi(2) + (my - y).powi(2)).sqrt() / size;
        let shrink = (-(err - 0.1f32).max(0.0).powi(2) / 0.0144).exp();
        let mut rows = Vec::with_capacity(33);
        for i in 0..33 {
            rows.push([pts[i][0], pts[i][1], -b[i][2], conf[i] * shrink]);
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------------
// Affine warp with bilinear sampling and zero border (cv2.warpAffine default)
// ---------------------------------------------------------------------------

/// Warp `image` (RGB u8) into a `dw x dh` tensor of network inputs.
///
/// The forward affine transform is diagonal: `dst_x = kx*src_x + tx`,
/// `dst_y = ky*src_y + ty`; sampling maps destination pixels back to the
/// source with bilinear interpolation and a constant-zero border. If `mirror`
/// is set, the destination image is flipped horizontally (as `crop[:, ::-1]`).
/// Pixel values are converted with `value * scale + offset`.
#[allow(clippy::too_many_arguments)]
fn warp_affine_rgb(
    image: &RgbImage,
    dw: usize,
    dh: usize,
    kx: f32,
    ky: f32,
    tx: f32,
    ty: f32,
    mirror: bool,
    scale: f32,
    offset: f32,
) -> Vec<f32> {
    let w = image.width() as i32;
    let h = image.height() as i32;
    let src = image.as_raw();
    let mut out = vec![offset; dw * dh * 3];
    for oy in 0..dh {
        let sy = (oy as f32 - ty) / ky;
        let y0f = sy.floor();
        let y0 = y0f as i32;
        let fy = sy - y0f;
        if !(y0f.is_finite()) || y0 >= h || y0 < -1 {
            continue;
        }
        for ox in 0..dw {
            let oxi = if mirror { dw - 1 - ox } else { ox };
            let sx = (oxi as f32 - tx) / kx;
            let x0f = sx.floor();
            let x0 = x0f as i32;
            let fx = sx - x0f;
            if !(x0f.is_finite()) || x0 >= w || x0 < -1 {
                continue;
            }
            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;
            let p00 = sample_rgb(src, w, h, x0, y0);
            let p10 = sample_rgb(src, w, h, x0 + 1, y0);
            let p01 = sample_rgb(src, w, h, x0, y0 + 1);
            let p11 = sample_rgb(src, w, h, x0 + 1, y0 + 1);
            let o = (oy * dw + ox) * 3;
            for ch in 0..3 {
                let p = p00[ch] * w00 + p10[ch] * w10 + p01[ch] * w01 + p11[ch] * w11;
                out[o + ch] = p * scale + offset;
            }
        }
    }
    out
}

#[inline]
fn sample_rgb(src: &[u8], w: i32, h: i32, x: i32, y: i32) -> [f32; 3] {
    if x < 0 || y < 0 || x >= w || y >= h {
        return [0.0; 3];
    }
    let i = ((y as usize) * (w as usize) + x as usize) * 3;
    [src[i] as f32, src[i + 1] as f32, src[i + 2] as f32]
}
