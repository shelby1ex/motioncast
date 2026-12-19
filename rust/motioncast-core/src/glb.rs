//! Bake robot links and a solved motion into a self-contained animated GLB.
//! Port of `scripts/build.py` `bake`.

use crate::robot::Robot;
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// `poses[bone]` holds `frames` rows of `[x, y, z, qx, qy, qz, qw]`.
pub type Rig = BTreeMap<String, Vec<[f32; 7]>>;

struct Buf {
    data: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Buf {
    fn add_f32(&mut self, values: &[f32], kind: &str, limits: bool) -> usize {
        let byte_offset = self.data.len();
        for v in values {
            self.data.extend_from_slice(&v.to_le_bytes());
        }
        let idx = self.views.len();
        self.views.push(json!({
            "buffer": 0, "byteOffset": byte_offset, "byteLength": values.len() * 4
        }));
        let comps = match kind {
            "VEC3" => 3,
            "VEC4" => 4,
            _ => 1,
        };
        let mut desc = serde_json::Map::new();
        desc.insert("bufferView".into(), json!(idx));
        desc.insert("componentType".into(), json!(5126));
        desc.insert("type".into(), json!(kind));
        desc.insert("count".into(), json!(values.len() / comps));
        if limits {
            let mut mn = vec![f32::INFINITY; comps];
            let mut mx = vec![f32::NEG_INFINITY; comps];
            for chunk in values.chunks_exact(comps) {
                for c in 0..comps {
                    mn[c] = mn[c].min(chunk[c]);
                    mx[c] = mx[c].max(chunk[c]);
                }
            }
            desc.insert(
                "min".into(),
                json!(mn.iter().map(|v| *v as f64).collect::<Vec<_>>()),
            );
            desc.insert(
                "max".into(),
                json!(mx.iter().map(|v| *v as f64).collect::<Vec<_>>()),
            );
        }
        self.accessors.push(Value::Object(desc));
        idx
    }

    fn add_u32(&mut self, values: &[u32]) -> usize {
        let byte_offset = self.data.len();
        for v in values {
            self.data.extend_from_slice(&v.to_le_bytes());
        }
        let idx = self.views.len();
        self.views.push(json!({
            "buffer": 0, "byteOffset": byte_offset, "byteLength": values.len() * 4
        }));
        self.accessors.push(json!({
            "bufferView": idx, "componentType": 5125, "type": "SCALAR", "count": values.len()
        }));
        idx
    }
}

pub fn bake(robot: &Robot, poses: &Rig, frames: usize, rate: f64, name: &str) -> Result<Vec<u8>> {
    let verts = &robot.verts;
    let tris = &robot.tris;
    let bones = &robot.bones;

    let mut buf = Buf {
        data: Vec::new(),
        views: Vec::new(),
        accessors: Vec::new(),
    };
    let mut channels: Vec<Value> = Vec::new();
    let mut samplers: Vec<Value> = Vec::new();
    let mut meshes: Vec<Value> = Vec::new();
    let mut nodes: Vec<Value> = Vec::new();

    let tint = &robot.tint_hex;
    let ch = |i: usize| -> f64 { u8::from_str_radix(&tint[i..i + 2], 16).unwrap() as f64 / 255.0 };
    let color = [ch(0), ch(2), ch(4)];

    let timeline: Vec<f32> = (0..frames).map(|i| (i as f64 / rate) as f32).collect();
    let timeline_acc = buf.add_f32(&timeline, "SCALAR", true);

    let mut children: Vec<Value> = Vec::new();

    for (bi, bone) in bones.iter().enumerate() {
        let seq = match poses.get(bone) {
            Some(s) => s,
            None => bail!("missing solved link `{bone}`"),
        };
        if seq.len() != frames {
            bail!("link `{bone}` has {} frames, expected {frames}", seq.len());
        }
        let mut q: Vec<[f32; 4]> = seq.iter().map(|r| [r[3], r[4], r[5], r[6]]).collect();
        for k in 1..q.len() {
            let d = q[k][0] * q[k - 1][0]
                + q[k][1] * q[k - 1][1]
                + q[k][2] * q[k - 1][2]
                + q[k][3] * q[k - 1][3];
            if d < 0.0 {
                for c in &mut q[k] {
                    *c = -*c;
                }
            }
        }
        // Vertices and triangles owned by this bone.
        let selected: Vec<usize> = verts
            .iter()
            .enumerate()
            .filter(|(_, v)| v[12] as usize == bi)
            .map(|(i, _)| i)
            .collect();
        let v: Vec<&[f32; 13]> = selected.iter().map(|&i| &verts[i]).collect();
        let tt: Vec<[u32; 3]> = tris
            .iter()
            .copied()
            .filter(|t| verts[t[0] as usize][12] as usize == bi)
            .collect();
        if v.is_empty() {
            bail!("bone `{bone}` has no vertices");
        }
        let positions: Vec<f32> = v.iter().flat_map(|r| [r[0], r[1], r[2]]).collect();
        let mut normals: Vec<f32> = Vec::with_capacity(v.len() * 3);
        let colors: Vec<f32> = v.iter().flat_map(|r| [r[6], r[7], r[8]]).collect();
        for r in &v {
            let n = [r[3], r[4], r[5]];
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len < 1.0e-6 {
                normals.extend_from_slice(&[0.0, 1.0, 0.0]);
            } else {
                normals.extend_from_slice(&[n[0] / len, n[1] / len, n[2] / len]);
            }
        }
        let pos_acc = buf.add_f32(&positions, "VEC3", true);
        let nrm_acc = buf.add_f32(&normals, "VEC3", false);
        let col_acc = buf.add_f32(&colors, "VEC3", false);
        let attrs = json!({
            "POSITION": pos_acc, "NORMAL": nrm_acc, "COLOR_0": col_acc
        });
        let mut prims: Vec<Value> = Vec::new();
        for mat in 0..2 {
            let mut idx: Vec<u32> = Vec::new();
            for t in &tt {
                let is_lit = (verts[t[0] as usize][11] - 1.0).abs() < 0.5;
                let want_lit = mat == 1;
                if is_lit == want_lit {
                    for corner in t {
                        let local = selected
                            .binary_search(&(*corner as usize))
                            .expect("triangle references a vertex of another bone");
                        idx.push(local as u32);
                    }
                }
            }
            if idx.is_empty() {
                continue;
            }
            let idx_acc = buf.add_u32(&idx);
            prims.push(json!({ "attributes": attrs, "indices": idx_acc, "material": mat }));
        }
        meshes.push(json!({ "primitives": prims }));

        let node = nodes.len() + 1;
        children.push(json!(node));
        let seq0 = seq[0];
        nodes.push(json!({
            "name": format!("{}_{}", name, bone),
            "mesh": meshes.len() - 1,
            "translation": [seq0[0], seq0[1], seq0[2]],
            "rotation": q[0],
        }));

        for (prop, kind) in [("translation", 0), ("rotation", 1)] {
            let acc = if kind == 0 {
                let vals: Vec<f32> = seq.iter().flat_map(|r| [r[0], r[1], r[2]]).collect();
                buf.add_f32(&vals, "VEC3", false)
            } else {
                let vals: Vec<f32> = q.iter().flat_map(|r| [r[0], r[1], r[2], r[3]]).collect();
                buf.add_f32(&vals, "VEC4", false)
            };
            let s = samplers.len();
            samplers.push(json!({ "interpolation": "LINEAR", "input": timeline_acc, "output": acc }));
            channels.push(json!({
                "sampler": s,
                "target": { "node": node, "path": prop }
            }));
        }
    }

    let mut root = serde_json::Map::new();
    root.insert("name".into(), json!(format!("Actor_{name}")));
    root.insert("children".into(), Value::Array(children));
    let mut all_nodes = vec![Value::Object(root)];
    all_nodes.extend(nodes);

    let gltf = json!({
        "asset": { "version": "2.0", "generator": "MOV2RIG" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": all_nodes,
        "materials": [
            { "pbrMetallicRoughness": { "metallicFactor": 0.16, "roughnessFactor": 0.44 }, "doubleSided": true },
            { "pbrMetallicRoughness": { "metallicFactor": 0.16, "roughnessFactor": 0.44 }, "emissiveFactor": color, "doubleSided": true },
        ],
        "animations": [{ "name": "Source", "samplers": samplers, "channels": channels }],
        "meshes": meshes,
        "buffers": [{ "byteLength": buf.data.len() }],
        "bufferViews": buf.views,
        "accessors": buf.accessors,
    });
    let mut text = serde_json::to_vec(&gltf)?;
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let mut out = Vec::with_capacity(28 + text.len() + buf.data.len());
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&((28 + text.len() + buf.data.len()) as u32).to_le_bytes());
    out.extend_from_slice(&(text.len() as u32).to_le_bytes());
    out.extend_from_slice(b"JSON");
    out.extend_from_slice(&text);
    out.extend_from_slice(&(buf.data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"BIN\0");
    out.extend_from_slice(&buf.data);
    Ok(out)
}
