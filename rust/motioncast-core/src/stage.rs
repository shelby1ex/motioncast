//! Shared-stage reconstruction from a steady, full-body shot.
//! Port of `scripts/stage.py`. World Z points toward the lens.

use crate::filter::{
    gaussian_filter1d, interp, maximum_filter1d, median, median_filter, percentile_filter,
    percentile_of_sorted, unwrap,
};
use crate::solve::Frame;

/// Apply `gaussian_filter1d` to every column of a row-major matrix (axis 0).
pub fn gaussian_cols(x: &[Vec<f64>], sigma: f64) -> Vec<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let cols = x[0].len();
    let mut out = vec![vec![0.0; cols]; n];
    for c in 0..cols {
        let col: Vec<f64> = x.iter().map(|r| r[c]).collect();
        let g = gaussian_filter1d(&col, sigma);
        for i in 0..n {
            out[i][c] = g[i];
        }
    }
    out
}

/// `percentile_filter` along axis 0 of a row-major matrix (one filter per column).
pub fn percentile_cols(x: &[Vec<f64>], percentile: f64, size: usize) -> Vec<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let cols = x[0].len();
    let mut out = vec![vec![0.0; cols]; n];
    for c in 0..cols {
        let col: Vec<f64> = x.iter().map(|r| r[c]).collect();
        let g = percentile_filter(&col, percentile, size);
        for i in 0..n {
            out[i][c] = g[i];
        }
    }
    out
}

fn median_cols(x: &[Vec<f64>], size: usize) -> Vec<Vec<f64>> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let cols = x[0].len();
    let mut out = vec![vec![0.0; cols]; n];
    for c in 0..cols {
        let col: Vec<f64> = x.iter().map(|r| r[c]).collect();
        let g = median_filter(&col, size);
        for i in 0..n {
            out[i][c] = g[i];
        }
    }
    out
}

pub fn smooth(x: &[Vec<f64>], rate: f64, seconds: f64) -> Vec<Vec<f64>> {
    let sigma = (rate * seconds).max(0.35);
    gaussian_cols(x, sigma)
}

fn smooth1(x: &[f64], rate: f64, seconds: f64) -> Vec<f64> {
    gaussian_filter1d(x, (rate * seconds).max(0.35))
}

/// Heading angle (radians, unwrapped) of the body around world Y.
pub fn heading(p: &[Frame], height: &[f64], rate: f64) -> Vec<f64> {
    let n = p.len();
    let axis = |k: usize| -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut vec = vec![vec![0.0; 2]; n];
        let mut conf = vec![0.0; n];
        for i in 0..n {
            let vx = p[i][k][0] - p[i][k + 1][0];
            let vz = p[i][k][2] - p[i][k + 1][2];
            let wx = vx * 1.65 / height[i];
            let wy = -vz;
            let len = (wx * wx + wy * wy).sqrt();
            let d = len.max(0.03);
            vec[i][0] = wx / d;
            vec[i][1] = wy / d;
            conf[i] = p[i][k][3].min(p[i][k + 1][3]) * if len > 0.055 { 1.0 } else { 0.0 };
        }
        (vec, conf)
    };
    let (hip, h) = axis(23);
    let (shoulder, s) = axis(11);
    let mut combined = vec![vec![0.0; 2]; n];
    for i in 0..n {
        combined[i][0] = hip[i][0] * h[i] + shoulder[i][0] * s[i] * 1.4;
        combined[i][1] = hip[i][1] * h[i] + shoulder[i][1] * s[i] * 1.4;
    }
    let direction = smooth(&combined, rate, 0.055);
    let valid: Vec<usize> = (0..n)
        .filter(|&i| (direction[i][0].powi(2) + direction[i][1].powi(2)).sqrt() > 0.22)
        .collect();
    if valid.is_empty() {
        return vec![0.0; n];
    }
    let raw: Vec<f64> = valid
        .iter()
        .map(|&i| direction[i][1].atan2(direction[i][0]))
        .collect();
    let a = unwrap(&raw);
    let q: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let kp: Vec<f64> = valid.iter().map(|&i| i as f64).collect();
    let full = interp(&q, &kp, &a);
    smooth1(&full, rate, 0.04)
}

/// Ballistic flight height estimate (metres) from toe clearance and hip rise.
pub fn airborne(p: &[Frame], height: &[f64], rate: f64) -> Vec<f64> {
    let n = p.len();
    let feet: Vec<f64> = (0..n)
        .map(|i| {
            [27usize, 28, 31, 32]
                .iter()
                .map(|&k| p[i][k][1])
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let hips: Vec<f64> = (0..n)
        .map(|i| (p[i][23][1] + p[i][24][1]) * 0.5)
        .collect();
    let width = ((2.0 * (0.46 * rate).round_ties_even() + 1.0).max(3.0)) as usize;
    let feet_base = percentile_filter(&feet, 84.0, width);
    let hips_base = percentile_filter(&hips, 84.0, width);
    let mut z = vec![0.0; n];
    for i in 0..n {
        let lift = (feet_base[i] - feet[i]) * 1.65 / height[i];
        let rise = (hips_base[i] - hips[i]) * 1.65 / height[i];
        let mut v = (lift - 0.014).min(rise + 0.018).max(0.0);
        v *= ((rise - 0.012) / 0.045).clamp(0.0, 1.0);
        let vis = p[i][27][3].min(p[i][28][3]);
        v *= ((vis - 0.18) / 0.34).clamp(0.0, 1.0);
        z[i] = v;
    }
    let msize = ((0.24 * rate).round_ties_even() as isize).max(1) as usize;
    let mx = maximum_filter1d(&z, msize);
    for i in 0..n {
        z[i] *= if mx[i] > 0.055 { 1.0 } else { 0.0 };
        z[i] = z[i].clamp(0.0, 0.65);
    }
    smooth1(&z, rate, 0.03)
}

/// Lateral (x) and depth (z) stage paths for each performer: frames × people × 2.
pub fn paths(pose: &[Frame], boxes: &[Vec<f64>], rate: f64, separate: bool) -> Vec<Vec<[f64; 2]>> {
    let n = pose.len();
    let people = boxes.first().map(|b| b.len()).unwrap_or(0);
    let mut pelvic_x = vec![vec![0.0; people]; n];
    let mut floor = vec![vec![0.0; people]; n];
    let mut height = vec![vec![0.0; people]; n];
    for i in 0..n {
        for j in 0..people {
            pelvic_x[i][j] = 0.5 * (pose[i][23][0] + pose[i][24][0]);
            floor[i][j] = [27usize, 28, 31, 32]
                .iter()
                .map(|&k| pose[i][k][1])
                .fold(f64::NEG_INFINITY, f64::max);
            height[i][j] = boxes[i][j];
        }
    }
    let flat_height: Vec<f64> = height.iter().flatten().copied().collect();
    let ref_h = median(&flat_height);
    let mut x = smooth(&pelvic_x, rate, 0.05);
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    for row in &x {
        for &v in row {
            xmin = xmin.min(v);
            xmax = xmax.max(v);
        }
    }
    let mid = 0.5 * (xmin + xmax);
    for row in &mut x {
        for v in row.iter_mut() {
            *v = (*v - mid) * (1.7 / ref_h);
        }
    }
    let floor_size = (2.0 * (0.32 * rate).round_ties_even() + 1.0) as usize;
    let floor = percentile_cols(&floor, 80.0, floor_size);
    let size_size = (2.0 * (0.22 * rate).round_ties_even() + 1.0) as usize;
    let size = median_cols(&height, size_size);
    let flat_floor: Vec<f64> = floor.iter().flatten().copied().collect();
    let floor_med = median(&flat_floor);
    let mut depth = vec![vec![0.0; people]; n];
    for i in 0..n {
        for j in 0..people {
            depth[i][j] = 2.95 * (size[i][j] / ref_h).ln() + 3.0 * (floor[i][j] - floor_med) / ref_h;
        }
    }
    for row in &mut depth {
        for v in row.iter_mut() {
            *v = v.clamp(-2.5, 2.5);
        }
    }
    let mut depth = smooth(&depth, rate, 0.32);
    let center = |d: &mut Vec<Vec<f64>>| {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for row in d.iter() {
            for &v in row {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        let c = 0.5 * (lo + hi);
        for row in d.iter_mut() {
            for v in row.iter_mut() {
                *v -= c;
            }
        }
    };
    if !separate {
        center(&mut depth);
        return (0..n)
            .map(|i| (0..people).map(|j| [x[i][j], depth[i][j]]).collect())
            .collect();
    }
    for i in 0..people {
        for j in (i + 1)..people {
            let gap: Vec<f64> = (0..n).map(|f| (x[f][i] - x[f][j]).abs()).collect();
            // Runs where gap < 0.68.
            let mut f = 0;
            while f < n {
                if gap[f] < 0.68 {
                    let start = f;
                    while f < n && gap[f] < 0.68 {
                        f += 1;
                    }
                    let end = f;
                    let dz: Vec<f64> = (start..end).map(|t| depth[t][i] - depth[t][j]).collect();
                    let sign = if median(&dz) >= 0.0 { 1.0 } else { -1.0 };
                    let mut adjust = vec![0.0; n];
                    for t in start..end {
                        let g = gap[t] / 0.68;
                        let diff = sign
                            * (0.78 * (1.0 - g * g).max(0.0).sqrt() - sign * (depth[t][i] - depth[t][j]))
                                .max(0.0);
                        adjust[t] = diff * 0.5;
                    }
                    let adjust = smooth1(&adjust, rate, 0.07);
                    for t in 0..n {
                        depth[t][i] += adjust[t];
                        depth[t][j] -= adjust[t];
                    }
                } else {
                    f += 1;
                }
            }
        }
    }
    center(&mut depth);
    (0..n)
        .map(|i| (0..people).map(|j| [x[i][j], depth[i][j]]).collect())
        .collect()
}

/// Move solved bones so the pelvis lands on the stage path (x, z), keeping y.
pub fn place(keys: &mut std::collections::BTreeMap<String, Vec<[f32; 7]>>, path: &[[f64; 2]]) {
    let Some(pelvis) = keys.get("pelvis") else {
        return;
    };
    let n = pelvis.len();
    let mut shift = vec![[0.0f64; 3]; n];
    for i in 0..n {
        shift[i][0] = path[i][0] - pelvis[i][0] as f64;
        shift[i][2] = path[i][1] - pelvis[i][2] as f64;
    }
    for bone in keys.values_mut() {
        for i in 0..n.min(bone.len()) {
            bone[i][0] = (bone[i][0] as f64 + shift[i][0]) as f32;
            bone[i][1] = (bone[i][1] as f64 + shift[i][1]) as f32;
            bone[i][2] = (bone[i][2] as f64 + shift[i][2]) as f32;
        }
    }
}

#[allow(dead_code)]
fn _unused(_: f64) -> f64 {
    percentile_of_sorted(&[0.0], 50.0)
}
