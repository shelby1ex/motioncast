//! 2D landmarks + depth -> 3D joint transforms in metres.
//! World axes: +X screen right, +Y up, +Z toward the camera. Left side first.
//! Port of `scripts/solve.py`.

use crate::filter::{gaussian_filter1d, gradient, median, percentile_filter, percentile_of_sorted};
use crate::math::*;
use crate::stage;
use crate::glb::Rig;
use anyhow::{bail, Result};
use std::collections::BTreeMap;

/// One frame of 33 pose landmarks: `[x, y, z, confidence]` in upright source pixels.
pub type Frame = [[f64; 4]; 33];

fn unit_s(v: V3) -> V3 {
    let n = norm(v).max(1e-8);
    scale(v, 1.0 / n)
}

fn sm1(x: &[f64], s: f64, rate: f64) -> Vec<f64> {
    gaussian_filter1d(x, (s * rate / 30.0).max(0.32))
}

fn sm2(x: &[[f64; 2]], s: f64, rate: f64) -> Vec<[f64; 2]> {
    let sigma = (s * rate / 30.0).max(0.32);
    let n = x.len();
    let c0: Vec<f64> = x.iter().map(|r| r[0]).collect();
    let c1: Vec<f64> = x.iter().map(|r| r[1]).collect();
    let g0 = gaussian_filter1d(&c0, sigma);
    let g1 = gaussian_filter1d(&c1, sigma);
    (0..n).map(|i| [g0[i], g1[i]]).collect()
}

fn sm3(x: &[V3], s: f64, rate: f64) -> Vec<V3> {
    let sigma = (s * rate / 30.0).max(0.32);
    let n = x.len();
    let mut out = vec![[0.0; 3]; n];
    for d in 0..3 {
        let col: Vec<f64> = x.iter().map(|r| r[d]).collect();
        let g = gaussian_filter1d(&col, sigma);
        for i in 0..n {
            out[i][d] = g[i];
        }
    }
    out
}

fn vsub(a: &[V3], b: &[V3]) -> Vec<V3> {
    a.iter().zip(b).map(|(&x, &y)| sub(x, y)).collect()
}
fn vadd(a: &[V3], b: &[V3]) -> Vec<V3> {
    a.iter().zip(b).map(|(&x, &y)| add(x, y)).collect()
}
fn vdot(a: &[V3], b: &[V3]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, &y)| dot(x, y)).collect()
}
fn vnorm(a: &[V3]) -> Vec<f64> {
    a.iter().map(|&v| norm(v)).collect()
}
/// `unit()` from solve.py: divide by `max(norm, 1e-8)`.
fn vunit(a: &[V3]) -> Vec<V3> {
    a.iter().map(|&v| unit_s(v)).collect()
}

fn around(axis: V3, angles: &[f64]) -> Vec<Mat3> {
    angles.iter().map(|&a| rotvec(axis, a)).collect()
}

fn matmul_seq(a: &[Mat3], b: &[Mat3]) -> Vec<Mat3> {
    a.iter().zip(b).map(|(x, y)| mat_mul(x, y)).collect()
}

fn col_seq(m: &[Mat3], c: usize) -> Vec<V3> {
    m.iter().map(|x| mat_col(x, c)).collect()
}

/// `axes(x, y)`: orthonormal frame with Y along `y`, X from `x`.
fn axes_one(x: V3, y: V3) -> Result<Mat3> {
    let yu = unit_s(y);
    let zraw = cross(x, yu);
    let z = unit_s(zraw);
    if norm(z) < 0.1 {
        bail!("Degenerate joint axis. Check landmarks and depth.");
    }
    Ok(mat_from_cols(cross(yu, z), yu, z))
}

fn axes_seq(x: &[V3], y: &[V3]) -> Result<Vec<Mat3>> {
    x.iter().zip(y).map(|(&xi, &yi)| axes_one(xi, yi)).collect()
}

/// Transport a usable local X when a bone points toward its reference vector.
fn parallel(direction: &[V3], guide: &[V3]) -> Result<Vec<Mat3>> {
    let diru = vunit(direction);
    let mut rows: Vec<V3> = Vec::with_capacity(direction.len());
    for (u, g) in diru.iter().zip(guide.iter()) {
        let mut x = sub(*g, scale(*u, dot(*g, *u)));
        if let Some(&last) = rows.last() {
            let v = sub(last, scale(*u, dot(last, *u)));
            if norm(v) > 0.001 {
                if dot(v, x) < 0.0 {
                    x = scale(x, -1.0);
                }
                x = add(scale(unit_s(v), 0.87), scale(x, 0.13));
            }
        }
        if norm(x) < 0.001 {
            let mut idx = 0;
            if u[1].abs() < u[idx].abs() {
                idx = 1;
            }
            if u[2].abs() < u[idx].abs() {
                idx = 2;
            }
            let e = match idx {
                0 => X,
                1 => Y,
                _ => Z,
            };
            x = cross(e, *u);
        }
        rows.push(unit_s(x));
    }
    axes_seq(&rows, direction)
}

fn put(out: &mut Rig, name: String, pos: &[V3], r: &[Mat3]) {
    let rows = pos
        .iter()
        .zip(r.iter())
        .map(|(p, m)| {
            let q = mat_to_quat(m);
            [
                p[0] as f32,
                p[1] as f32,
                p[2] as f32,
                q[0] as f32,
                q[1] as f32,
                q[2] as f32,
                q[3] as f32,
            ]
        })
        .collect();
    out.insert(name, rows);
}

/// Solve one performer. `box_h` is the per-frame standing height in pixels.
pub fn solve(p: &[Frame], box_h: &[f64], rate: f64, travel: bool, spatial: bool) -> Result<Rig> {
    let n = p.len();
    if n == 0 {
        bail!("empty pose");
    }
    let h = sm1(box_h, 2.0, rate);

    let pelvis_x: Vec<f64> = (0..n).map(|i| 0.5 * (p[i][23][0] + p[i][24][0])).collect();
    let pelvis_y: Vec<f64> = (0..n).map(|i| 0.5 * (p[i][23][1] + p[i][24][1])).collect();
    let pelvis_z: Vec<f64> = (0..n).map(|i| 0.5 * (p[i][23][2] + p[i][24][2])).collect();

    // data[j][i] = centred [x, y, z] of joint j in metres.
    let mut data: Vec<Vec<V3>> = vec![vec![[0.0; 3]; n]; 33];
    for j in 0..33 {
        for i in 0..n {
            let sx = 1.65 / h[i];
            data[j][i][0] = (p[i][j][0] - pelvis_x[i]) * sx;
            data[j][i][1] = -(p[i][j][1] - pelvis_y[i]) * sx;
            data[j][i][2] = p[i][j][2] - pelvis_z[i];
        }
    }

    let heading = if spatial {
        stage::heading(p, &h, rate)
    } else {
        vec![0.0; n]
    };
    let flight = if spatial {
        stage::airborne(p, &h, rate)
    } else {
        vec![0.0; n]
    };

    // Ankles (joints 27, 28), screen coordinates.
    let mut ankle_x = vec![vec![0.0; n]; 2];
    let mut ankle_y = vec![vec![0.0; n]; 2];
    for k in 0..2 {
        for i in 0..n {
            ankle_x[k][i] = p[i][27 + k][0];
            ankle_y[k][i] = p[i][27 + k][1];
        }
    }
    let ankle_max: Vec<f64> = (0..n).map(|i| ankle_y[0][i].max(ankle_y[1][i])).collect();
    let floor_size = ((rate * 0.72).round_ties_even() as usize).max(3);
    let floor_raw = percentile_filter(&ankle_max, 78.0, floor_size);
    let floor = sm1(&floor_raw, 2.0, rate);
    let mut lift = vec![[0.0; 2]; n];
    for i in 0..n {
        for k in 0..2 {
            lift[i][k] = ((floor[i] - ankle_y[k][i]) * (1.52 / h[i]) - 0.016).clamp(0.0, 0.39);
        }
    }
    let mut lift = sm2(&lift, 0.8, rate);
    for i in 0..n {
        for k in 0..2 {
            lift[i][k] = (lift[i][k] - flight[i]).max(0.0);
        }
    }
    let pitch: Vec<[f64; 2]> = (0..n)
        .map(|i| {
            let f = |l: f64| 0.85 * (l / 0.27).clamp(0.0, 1.0).powf(0.82);
            [f(lift[i][0]), f(lift[i][1])]
        })
        .collect();

    let mut ax = ankle_x.clone();
    let mut planted = vec![[false; 2]; n];
    for k in 0..2 {
        let g = gradient(&ankle_x[k]);
        for i in 0..n {
            planted[i][k] = flight[i] < 0.01
                && lift[i][k] < 0.018
                && (g[i].abs() * rate / h[i] < 0.24);
        }
    }
    for k in 0..2 {
        let mut i = 0;
        while i < n {
            if planted[i][k] {
                let start = i;
                while i < n && planted[i][k] {
                    i += 1;
                }
                let end = i;
                if (end - start) as f64 >= (0.12 * rate).max(3.0) {
                    let foot: Vec<f64> = ax[k][start..end].to_vec();
                    let len = foot.len();
                    let med = median(&foot);
                    let d = 0.09 * rate;
                    for t in 0..len {
                        let fade = 1.0f64.min(t.min(len - 1 - t) as f64 / d);
                        ax[k][start + t] = foot[t] + 0.89 * fade * (med - foot[t]);
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    let center: Vec<f64> = if travel {
        vec![pelvis_x[0]; n]
    } else {
        sm1(&pelvis_x, 17.0, rate)
    };
    let rx: Vec<f64> = (0..n)
        .map(|i| (pelvis_x[i] - center[i]) * 1.49 / h[i])
        .collect();
    let mut fx = vec![[0.0; 2]; n];
    for i in 0..n {
        for k in 0..2 {
            fx[i][k] = (ax[k][i] - center[i]) * 1.49 / h[i];
        }
    }
    let fz_in: Vec<[f64; 2]> = (0..n).map(|i| [data[27][i][2], data[28][i][2]]).collect();
    let mut fz = sm2(&fz_in, 1.5, rate);
    for i in 0..n {
        for k in 0..2 {
            fz[i][k] = fz[i][k].clamp(-0.33, 0.26);
        }
    }
    let fz_med: Vec<f64> = (0..n).map(|i| 0.5 * (fz[i][0] + fz[i][1])).collect();
    let fz_med_s = sm1(&fz_med, 12.0, rate);
    for i in 0..n {
        for k in 0..2 {
            fz[i][k] -= fz_med_s[i] * 0.72;
            fz[i][k] -= lift[i][k] * 0.34;
        }
    }
    let gap: Vec<f64> = (0..n)
        .map(|i| {
            let a = (0.182 - (fx[i][0] - fx[i][1])).clamp(0.0, 0.26);
            let b = ((0.28 - (fz[i][1] - fz[i][0]).abs()) / 0.19).clamp(0.0, 1.0);
            let c = ((0.19 - lift[i][0].max(lift[i][1])) / 0.12).clamp(0.0, 1.0);
            a * b * c
        })
        .collect();
    if spatial {
        let mut push_in = vec![[0.0; 2]; n];
        for i in 0..n {
            let sx = fx[i][0] - fx[i][1];
            let sz = fz[i][0] - fz[i][1];
            let delta = (0.171 - (sx * sx + sz * sz).sqrt()).max(0.0);
            let dx = sx + 0.055 * heading[i].cos();
            let dz = sz - 0.055 * heading[i].sin();
            let len = (dx * dx + dz * dz).sqrt().max(1e-8);
            push_in[i] = [delta * dx / len, delta * dz / len];
        }
        let push = sm2(&push_in, 1.2, rate);
        for i in 0..n {
            fx[i][0] += push[i][0] * 0.5;
            fx[i][1] -= push[i][0] * 0.5;
            fz[i][0] += push[i][1] * 0.5;
            fz[i][1] -= push[i][1] * 0.5;
        }
    } else {
        let g = sm1(&gap, 1.6, rate);
        for i in 0..n {
            fx[i][0] += g[i] * 0.5;
            fx[i][1] -= g[i] * 0.5;
        }
    }
    let mut fy = vec![[0.0; 2]; n];
    for i in 0..n {
        for k in 0..2 {
            fy[i][k] = 0.105 * pitch[i][k].cos() + 0.193 * pitch[i][k].sin() + lift[i][k] * 0.65;
        }
    }

    let torso = |joint: usize| -> (Vec<f64>, Vec<f64>) {
        let v = sm3(&vsub(&data[joint], &data[joint + 1]), 1.0, rate);
        let mut yaw: Vec<f64> = (0..n)
            .map(|i| (-v[i][2]).atan2(v[i][0].max(0.05)).clamp(-1.35, 1.35))
            .collect();
        if spatial {
            let diff: Vec<f64> = (0..n)
                .map(|i| {
                    let difference = (-v[i][2]).atan2(v[i][0]) - heading[i];
                    difference.sin().atan2(difference.cos()).clamp(-0.52, 0.52)
                })
                .collect();
            let s = sm1(&diff, 1.4, rate);
            for i in 0..n {
                yaw[i] = heading[i] + s[i];
            }
        }
        let roll: Vec<f64> = (0..n)
            .map(|i| {
                let lat = (v[i][0] * v[i][0] + v[i][2] * v[i][2]).sqrt().max(0.10);
                v[i][1].atan2(lat).clamp(-0.4, 0.4)
            })
            .collect();
        (yaw, roll)
    };
    let (yp, rp) = torso(23);
    let (ys, rs) = torso(11);

    let hip_angles: Vec<f64> = (0..n).map(|i| 0.72 * yp[i] + 0.28 * ys[i]).collect();
    let hip_roll: Vec<f64> = rp.iter().map(|&r| r * 0.78).collect();
    let hip_r = matmul_seq(&around(Y, &hip_angles), &around(Z, &hip_roll));
    let hip_x = col_seq(&hip_r, 0);
    let mut off = vec![[[0.0; 3]; 2]; n];
    for i in 0..n {
        off[i][0] = scale(hip_x[i], 0.089);
        off[i][1] = scale(hip_x[i], -0.089);
    }

    let mut ry: Vec<f64> = (0..n)
        .map(|i| 0.105 + (floor[i] - pelvis_y[i]) * 1.47 / h[i] - flight[i])
        .collect();
    let p58 = {
        let mut sorted = ry.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        percentile_of_sorted(&sorted, 58.0)
    };
    let shifted: Vec<f64> = ry.iter().map(|&v| v + 0.775 - p58).collect();
    ry = sm1(&shifted, 1.0, rate);
    let cap: Vec<f64> = (0..n)
        .map(|i| {
            let mut c = f64::INFINITY;
            for k in 0..2 {
                let dx = rx[i] + off[i][k][0] - fx[i][k];
                let dz = off[i][k][2] - fz[i][k];
                let lateral = dx * dx + dz * dz;
                let v = fy[i][k]
                    + (0.701f64.powi(2) - lateral).max(0.01).sqrt()
                    - off[i][k][1];
                c = c.min(v);
            }
            c
        })
        .collect();
    let ry_min: Vec<f64> = (0..n).map(|i| ry[i].min(cap[i])).collect();
    let ry_sm = sm1(&ry_min, 0.75, rate);
    let ry: Vec<f64> = (0..n).map(|i| ry_sm[i].min(cap[i])).collect();
    let root: Vec<V3> = (0..n).map(|i| [rx[i], ry[i], 0.0]).collect();
    let hips: Vec<[V3; 2]> = (0..n).map(|i| [add(root[i], off[i][0]), add(root[i], off[i][1])]).collect();

    let spine: Vec<V3> = (0..n)
        .map(|i| unit_s(scale(add(data[11][i], data[12][i]), 0.5)))
        .collect();
    let by = around(Y, &ys);
    let bz = around(Z, &rs);
    let byz = matmul_seq(&by, &bz);
    let body_x = col_seq(&byz, 0);
    let body_y: Vec<V3> = (0..n)
        .map(|i| unit_s(add(scale(spine[i], 0.55), scale(mat_col(&byz[i], 1), 0.45))))
        .collect();
    let body = axes_seq(&body_x, &body_y)?;
    let core = axes_seq(&hip_x, &spine)?;
    let chest: Vec<V3> = (0..n).map(|i| add_scaled(root[i], spine[i], 0.387)).collect();

    let yaw_in: Vec<f64> = (0..n)
        .map(|i| {
            let eyes = 0.5 * (data[7][i][0] + data[8][i][0]);
            ((data[0][i][0] - eyes) * 7.9).clamp(-1.0, 1.0)
        })
        .collect();
    let mut yaw = sm1(&yaw_in, 1.3, rate);
    let roll_in: Vec<f64> = (0..n)
        .map(|i| {
            (data[2][i][1] - data[5][i][1])
                .atan2((data[2][i][0] - data[5][i][0]).max(0.035))
                .clamp(-0.53, 0.53)
        })
        .collect();
    let nod: Vec<f64> = (0..n)
        .map(|i| {
            let eyes_y = 0.5 * (data[7][i][1] + data[8][i][1]);
            ((eyes_y - data[0][i][1]) * 3.7).clamp(-0.25, 0.3)
        })
        .collect();
    if spatial {
        let rel_in: Vec<f64> = (0..n)
            .map(|i| {
                let ex = 0.5 * (data[7][i][0] + data[8][i][0]);
                let ez = 0.5 * (data[7][i][2] + data[8][i][2]);
                let fx_ = data[0][i][0] - ex;
                let fz_ = data[0][i][2] - ez;
                ((fx_ * heading[i].cos() - fz_ * heading[i].sin()) * 6.5).clamp(-0.92, 0.92)
            })
            .collect();
        let rel_s = sm1(&rel_in, 1.3, rate);
        for i in 0..n {
            yaw[i] = ys[i] + rel_s[i];
        }
    }
    let roll_s = sm1(&roll_in, 1.0, rate);
    let hq = matmul_seq(&matmul_seq(&around(Y, &yaw), &around(Z, &roll_s)), &around(X, &nod));
    let head: Vec<V3> = (0..n)
        .map(|i| {
            let eyes = scale(add(data[7][i], data[8][i]), 0.5);
            let face_dir = unit_s(sub(data[0][i], eyes));
            let neck_dir = unit_s(add(scale(spine[i], 0.55), scale(face_dir, 0.45)));
            let mut hpos = add_scaled(chest[i], neck_dir, 0.154);
            hpos = add_scaled(hpos, mat_col(&hq[i], 1), 0.118);
            add(hpos, scale(Z, 0.014))
        })
        .collect();

    let mut out: Rig = BTreeMap::new();
    put(&mut out, "pelvis".into(), &root, &hip_r);
    put(&mut out, "chest".into(), &chest, &body);
    let core_pos: Vec<V3> = (0..n)
        .map(|i| add(scale(root[i], 0.61), scale(chest[i], 0.39)))
        .collect();
    put(&mut out, "core".into(), &core_pos, &core);
    let neck_pos: Vec<V3> = (0..n)
        .map(|i| add(scale(chest[i], 0.54), scale(head[i], 0.46)))
        .collect();
    let neck_rot = axes_seq(&col_seq(&hq, 0), &vsub(&head, &chest))?;
    put(&mut out, "neck".into(), &neck_pos, &neck_rot);
    put(&mut out, "head".into(), &head, &hq);

    for (k, s) in [(0usize, 1.0f64), (1usize, -1.0f64)] {
        let tag = if s > 0.0 { "1" } else { "-1" };
        let ear_off: V3 = [0.144 * s, 0.125, -0.033];
        let ear_pos: Vec<V3> = (0..n).map(|i| add(head[i], mat_vec(&hq[i], ear_off))).collect();
        put(&mut out, format!("ear{tag}"), &ear_pos, &hq);

        // Two-link leg, bend pole from the tracked knee and toe.
        let a: Vec<V3> = (0..n).map(|i| hips[i][k]).collect();
        let mut b: Vec<V3> = (0..n).map(|i| [fx[i][k], fy[i][k], fz[i][k]]).collect();
        let ba = vsub(&b, &a);
        let leg = vunit(&ba);
        let length: Vec<f64> = vnorm(&ba).iter().map(|&l| l.clamp(0.035, 0.701)).collect();
        for i in 0..n {
            b[i] = add(a[i], scale(leg[i], length[i]));
        }
        let along: Vec<f64> = length
            .iter()
            .map(|&l| (0.36f64.powi(2) - 0.343f64.powi(2) + l * l) / (2.0 * l))
            .collect();
        let mid: Vec<V3> = (0..n).map(|i| add(a[i], scale(leg[i], along[i]))).collect();
        let radius: Vec<f64> = along
            .iter()
            .map(|&al| (0.36f64.powi(2) - al * al).max(0.0).sqrt())
            .collect();
        let toe: Vec<V3> = (0..n)
            .map(|i| sub(data[31 + k][i], data[27 + k][i]))
            .collect();
        let fy_in: Vec<f64> = (0..n)
            .map(|i| {
                let t = (toe[i][0] / 0.146).clamp(-0.89, 0.89).asin();
                0.5 * yp[i] + 0.78 * t + 0.11 * s
            })
            .collect();
        let mut footyaw = sm1(&fy_in, 1.5, rate);
        for v in &mut footyaw {
            *v = v.clamp(-1.25, 1.25);
        }
        let guess: Vec<f64> = (0..n)
            .map(|i| {
                ((rx[i] + data[25 + k][i][0] * 0.93 - mid[i][0]) / (radius[i] + 0.018))
                    .clamp(-0.975, 0.975)
                    .asin()
            })
            .collect();
        let pole_ang_in: Vec<f64> = (0..n)
            .map(|i| 0.5 * guess[i] + 0.35 * footyaw[i] + 0.15 * yp[i] + 0.07 * s)
            .collect();
        let pole_ang = sm1(&pole_ang_in, 1.1, rate);
        let mut pole = col_seq(&around(Y, &pole_ang), 2);
        if spatial {
            let body_yaw_x = col_seq(&around(Y, &yp), 0);
            let bend: Vec<f64> = (0..n)
                .map(|i| {
                    let v = [0, 1, 2].map(|d| data[25 + k][i][d] + root[i][d] - mid[i][d]);
                    dot(v, body_yaw_x[i]) / (radius[i] + 0.027)
                })
                .collect();
            let toe_angle: Vec<f64> = (0..n)
                .map(|i| (dot(toe[i], body_yaw_x[i]) / 0.145).clamp(-0.86, 0.86).asin())
                .collect();
            let fy_s_in: Vec<f64> = (0..n).map(|i| 0.57 * toe_angle[i] + 0.11 * s).collect();
            let fy_s = sm1(&fy_s_in, 1.35, rate);
            for i in 0..n {
                footyaw[i] = yp[i] + fy_s[i];
            }
            let pa_in: Vec<f64> = (0..n)
                .map(|i| {
                    0.49 * bend[i].clamp(-0.94, 0.94).asin() + 0.21 * toe_angle[i] + 0.06 * s
                })
                .collect();
            let pa_s = sm1(&pa_in, 1.1, rate);
            let pa: Vec<f64> = (0..n).map(|i| yp[i] + pa_s[i]).collect();
            pole = col_seq(&around(Y, &pa), 2);
        }
        let poleg: Vec<V3> = (0..n)
            .map(|i| {
                let d = dot(pole[i], leg[i]);
                unit_s(sub(pole[i], scale(leg[i], d)))
            })
            .collect();
        let knee: Vec<V3> = (0..n).map(|i| add(mid[i], scale(poleg[i], radius[i]))).collect();
        let side: Vec<V3> = (0..n)
            .map(|i| cross(scale(leg[i], -1.0), poleg[i]))
            .collect();
        let thigh_rot = axes_seq(&side, &vsub(&a, &knee))?;
        let shin_rot = axes_seq(&side, &vsub(&knee, &b))?;
        put(&mut out, format!("thigh{tag}"), &a, &thigh_rot);
        put(&mut out, format!("shin{tag}"), &knee, &shin_rot);
        let pitch_k: Vec<f64> = (0..n).map(|i| pitch[i][k]).collect();
        let boot_rot = matmul_seq(&around(Y, &footyaw), &around(X, &pitch_k));
        put(&mut out, format!("boot{tag}"), &b, &boot_rot);

        // Arm targets in image and depth. Deflect near-visor goals before IK.
        let body_xs = col_seq(&body, 0);
        let shoulder: Vec<V3> = (0..n)
            .map(|i| add_scaled(chest[i], body_xs[i], s * 0.166))
            .collect();
        let upper = sm3(&vunit(&vsub(&data[13 + k], &data[11 + k])), 0.75, rate);
        let lower = sm3(&vunit(&vsub(&data[15 + k], &data[13 + k])), 0.72, rate);
        let mut aim: Vec<V3> = (0..n)
            .map(|i| add_scaled(add_scaled(shoulder[i], upper[i], 0.25), lower[i], 0.223))
            .collect();
        if spatial {
            let forward = col_seq(&body, 2);
            for i in 0..n {
                let d = sub(aim[i], head[i]);
                let near = ((0.355 - norm(d)) / 0.12).clamp(0.0, 1.0);
                let push = near * (0.245 - dot(d, forward[i])).clamp(0.0, 0.37);
                aim[i] = add_scaled(aim[i], forward[i], push);
            }
        } else {
            for i in 0..n {
                let d = sub(aim[i], head[i]);
                let near = ((0.35 - (d[0] * d[0] + d[1] * d[1]).sqrt()) / 0.14).clamp(0.0, 1.0);
                let shift = near * (head[i][2] + 0.25 - aim[i][2]).clamp(0.0, 0.37);
                aim[i][2] += shift;
            }
        }
        let aim_sh = vsub(&aim, &shoulder);
        let arm = vunit(&aim_sh);
        let reach: Vec<f64> = vnorm(&aim_sh).iter().map(|&l| l.clamp(0.105, 0.471)).collect();
        let w0: Vec<V3> = (0..n)
            .map(|i| add(shoulder[i], scale(arm[i], reach[i])))
            .collect();
        let center_dist: Vec<f64> = reach
            .iter()
            .map(|&r| (0.25f64.powi(2) - 0.223f64.powi(2) + r * r) / (2.0 * r))
            .collect();
        let proj_in: Vec<V3> = (0..n)
            .map(|i| add_scaled(upper[i], arm[i], -dot(upper[i], arm[i])))
            .collect();
        let proj_s = sm3(&proj_in, 1.15, rate);
        let bias: V3 = [s, -1.0, 0.0];
        let proj: Vec<V3> = (0..n)
            .map(|i| add(proj_s[i], scale(bias, 0.045)))
            .collect();
        let pw: Vec<V3> = (0..n)
            .map(|i| {
                let d = dot(proj[i], arm[i]);
                unit_s(sub(proj[i], scale(arm[i], d)))
            })
            .collect();
        let mut el: Vec<V3> = (0..n)
            .map(|i| {
                let hh = (0.25f64.powi(2) - center_dist[i] * center_dist[i]).max(0.0).sqrt();
                add_scaled(add_scaled(shoulder[i], arm[i], center_dist[i]), pw[i], hh)
            })
            .collect();
        let el_in = vsub(&el, &shoulder);
        let el_s = sm3(&el_in, 0.83, rate);
        let el_u = vunit(&el_s);
        for i in 0..n {
            el[i] = add(shoulder[i], scale(el_u[i], 0.25));
        }
        let w_in = vsub(&w0, &el);
        let w_s = sm3(&w_in, 0.8, rate);
        let w_u = vunit(&w_s);
        let w: Vec<V3> = (0..n).map(|i| add_scaled(el[i], w_u[i], 0.223)).collect();

        let arm_rot = parallel(&vsub(&shoulder, &el), &body_xs)?;
        put(&mut out, format!("arm{tag}"), &shoulder, &arm_rot);
        let guide_f: Vec<V3> = body_xs.iter().map(|&g| sub(g, scale(Y, 0.32))).collect();
        let fore_rot = parallel(&vsub(&el, &w), &guide_f)?;
        put(&mut out, format!("fore{tag}"), &el, &fore_rot);

        let fingers_in: Vec<V3> = (0..n)
            .map(|i| {
                let m = scale(add(data[19 + k][i], data[17 + k][i]), 0.5);
                sub(m, data[15 + k][i])
            })
            .collect();
        let fingers = vunit(&fingers_in);
        let hand_in: Vec<V3> = (0..n)
            .map(|i| {
                let ve = unit_s(sub(w[i], el[i]));
                let vis = p[i][19 + k][3].min(p[i][17 + k][3]);
                let kk = (vis * 1.5).clamp(0.0, 0.95);
                add(ve, scale(fingers[i], kk))
            })
            .collect();
        let hand_s = sm3(&hand_in, 1.3, rate);
        let hand = vunit(&hand_s);
        let neg_hand: Vec<V3> = hand.iter().map(|&h| scale(h, -1.0)).collect();
        let hand_rot = parallel(&neg_hand, &vec![X; n])?;
        put(&mut out, format!("hand{tag}"), &w, &hand_rot);

        let curl_in: Vec<f64> = (0..n)
            .map(|i| (1.0 - norm(sub(data[19 + k][i], data[15 + k][i])) * 7.0).clamp(0.0, 1.0))
            .collect();
        let curl = sm1(&curl_in, 1.35, rate);
        for f in 0..5usize {
            let v: V3 = if f == 4 {
                [-s * 0.038, -0.036, -0.009]
            } else {
                let extra = if f == 3 { 0.005 } else { 0.0 };
                [(f as f64 - 1.5) * 0.022 * s, -0.084 + extra, 0.0]
            };
            let angle: Vec<f64> = (0..n)
                .map(|i| {
                    if f == 4 {
                        s * (-0.86 + 0.46 * curl[i])
                    } else {
                        (f as f64 - 1.5) * s * (0.19 - 0.12 * curl[i])
                    }
                })
                .collect();
            let bend: Vec<f64> = (0..n)
                .map(|i| (if f == 4 { 0.44 } else { 0.065 }) + 0.84 * curl[i])
                .collect();
            let rr = matmul_seq(&around(Z, &angle), &around(X, &bend));
            let pos: Vec<V3> = (0..n)
                .map(|i| add(w[i], mat_vec(&hand_rot[i], v)))
                .collect();
            let rot: Vec<Mat3> = (0..n)
                .map(|i| mat_mul(&hand_rot[i], &rr[i]))
                .collect();
            put(&mut out, format!("f{tag}.{f}"), &pos, &rot);
        }
    }
    if spatial {
        for bone in out.values_mut() {
            for (i, row) in bone.iter_mut().enumerate() {
                row[1] = (row[1] as f64 + flight[i]) as f32;
            }
        }
    }
    for (name, rows) in &out {
        if rows.iter().any(|r| r.iter().any(|v| !v.is_finite())) {
            bail!("Invalid target pose in {name}");
        }
    }
    Ok(out)
}
