//! Original procedural hard-surface character. Port of `scripts/robot.py`.
//! Geometry is built in local joint frames; vertices carry position, normal,
//! linear colour + PBR factors and the owning bone index.

use crate::math::*;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Color {
    pub rgb: [f32; 3],
    pub r: f32,
    pub m: f32,
    pub f: f32,
}

impl Color {
    fn mat(hex: &str, r: f64, m: f64, f: f64) -> Color {
        let ch = |i: usize| -> f64 {
            u8::from_str_radix(&hex[i..i + 2], 16).unwrap() as f64 / 255.0
        };
        Color {
            rgb: [
                ch(0).powf(2.2) as f32,
                ch(2).powf(2.2) as f32,
                ch(4).powf(2.2) as f32,
            ],
            r: r as f32,
            m: m as f32,
            f: f as f32,
        }
    }
    fn six(&self) -> [f32; 6] {
        [
            self.rgb[0], self.rgb[1], self.rgb[2], self.r, self.m, self.f,
        ]
    }
}

struct Palette {
    cer: Color,
    fog: Color,
    slate: Color,
    gun: Color,
    iron: Color,
    rubber: Color,
    jet: Color,
    seal: Color,
    yellow: Color,
    sole: Color,
    enamel: Color,
    teal: Color,
    mint: Color,
    lamp: Color,
    gold: Color,
}

fn rx(d: f64) -> Mat3 {
    rot_x(d.to_radians())
}
fn ry(d: f64) -> Mat3 {
    rot_y(d.to_radians())
}
fn rz(d: f64) -> Mat3 {
    rot_z(d.to_radians())
}

fn power(x: f64, k: f64) -> f64 {
    x.signum() * x.abs().powf(k)
}

fn unit3(a: V3) -> V3 {
    let n = norm(a);
    [a[0] / n.max(1e-12), a[1] / n.max(1e-12), a[2] / n.max(1e-12)]
}
fn unit_arr(a: V3) -> V3 {
    unit3(a)
}

/// `frame(y, axis=Z)`: orthonormal frame whose Y is `y`.
fn frame(y: V3, axis: V3) -> Mat3 {
    let y = unit3(y);
    let axis = if dot(y, axis).abs() > 0.985 { X } else { axis };
    let x = unit3(cross(y, axis));
    let z = cross(x, y);
    mat_from_cols(x, y, z)
}

#[derive(Clone, Copy)]
enum SizeArg {
    Both(f64),
    Wd(f64, f64),
}

pub struct Builder {
    pub verts: Vec<[f32; 13]>,
    pub tris: Vec<[u32; 3]>,
    pub bones: Vec<String>,
    j: usize,
    pal: Palette,
}

fn base_palette() -> Palette {
    Palette {
        cer: Color::mat("F3F4ED", 0.28, 0.09, 0.0),
        fog: Color::mat("BDC9CD", 0.32, 0.25, 0.0),
        slate: Color::mat("536372", 0.37, 0.42, 0.0),
        gun: Color::mat("2A3744", 0.27, 0.57, 0.0),
        iron: Color::mat("111F2D", 0.34, 0.36, 0.0),
        rubber: Color::mat("11202C", 0.58, 0.03, 0.0),
        jet: Color::mat("07131F", 0.39, 0.16, 0.0),
        seal: Color::mat("354454", 0.53, 0.16, 0.0),
        yellow: Color::mat("FFB22B", 0.28, 0.22, 0.0),
        sole: Color::mat("3B505A", 0.58, 0.15, 0.0),
        enamel: Color::mat("F3F4ED", 0.28, 0.09, 0.0),
        teal: Color::mat("00AAAE", 0.3, 0.25, 0.0),
        mint: Color::mat("16D9C9", 0.27, 0.19, 0.0),
        lamp: Color::mat("22FFF1", 0.25, 0.06, 1.0),
        gold: Color::mat("FF862E", 0.28, 0.24, 0.0),
    }
}

impl Builder {
    pub fn new() -> Self {
        Self {
            verts: Vec::new(),
            tris: Vec::new(),
            bones: Vec::new(),
            j: 0,
            pal: base_palette(),
        }
    }

    fn joint(&mut self, name: &str) {
        if let Some(i) = self.bones.iter().position(|b| b == name) {
            self.j = i;
        } else {
            self.bones.push(name.to_string());
            self.j = self.bones.len() - 1;
        }
    }

    fn mesh(&mut self, p: &[V3], n: &[V3], c: Color, tri: &[[u32; 3]]) {
        let base = self.verts.len() as u32;
        let six = c.six();
        for (pi, ni) in p.iter().zip(n.iter()) {
            let mut v = [0.0f32; 13];
            v[0] = pi[0] as f32;
            v[1] = pi[1] as f32;
            v[2] = pi[2] as f32;
            v[3] = ni[0] as f32;
            v[4] = ni[1] as f32;
            v[5] = ni[2] as f32;
            v[6..12].copy_from_slice(&six);
            v[12] = self.j as f32;
            self.verts.push(v);
        }
        for t in tri {
            self.tris.push([t[0] + base, t[1] + base, t[2] + base]);
        }
    }

    /// `p` is a `rows x k` grid.
    fn surf(&mut self, p: &[Vec<V3>], c: Color, at: V3, m: &Mat3) {
        let rows = p.len();
        let k = p[0].len();
        let mut dv = vec![vec![[0.0; 3]; k]; rows];
        for j in 0..k {
            for r in 0..rows {
                dv[r][j] = if rows == 1 {
                    [0.0; 3]
                } else if r == 0 {
                    sub(p[1][j], p[0][j])
                } else if r == rows - 1 {
                    sub(p[rows - 1][j], p[rows - 2][j])
                } else {
                    scale(sub(p[r + 1][j], p[r - 1][j]), 0.5)
                };
            }
        }
        let mut pos = Vec::with_capacity(rows * k);
        let mut nor = Vec::with_capacity(rows * k);
        for r in 0..rows {
            for j in 0..k {
                let du = sub(p[r][(j + 1) % k], p[r][(j + k - 1) % k]);
                let n = unit_arr(cross(dv[r][j], du));
                pos.push(add(mat_vec(m, p[r][j]), at));
                nor.push(mat_vec(m, n));
            }
        }
        let mut tri = Vec::with_capacity((rows - 1) * k * 2);
        for r in 0..rows - 1 {
            for j in 0..k {
                let q = (r * k + j) as u32;
                let qk = ((r + 1) * k + j) as u32;
                let rr = (r * k + (j + 1) % k) as u32;
                let rk = ((r + 1) * k + (j + 1) % k) as u32;
                tri.push([q, qk, rr]);
                tri.push([rr, qk, rk]);
            }
        }
        self.mesh(&pos, &nor, c, &tri);
    }

    fn loft_rows(&mut self, at: V3, profile: &[[f64; 5]], c: Color, m: &Mat3, k: usize, sq: f64) {
        let k = if k < 100 {
            (((k as f64 * 0.51) as usize) / 2 * 2).max(8)
        } else {
            48
        };
        let rows = profile.len();
        let mut p = vec![vec![[0.0; 3]; k]; rows];
        for i in 0..rows {
            let y = profile[i][0];
            let x = profile[i][1].max(1e-6);
            let z = profile[i][2].max(1e-6);
            let b = profile[i][3];
            let d = profile[i][4];
            for j in 0..k {
                let ang = j as f64 * (2.0 * PI / k as f64);
                let s = if sq != 1.0 {
                    let e = 2.0 / sq;
                    (ang.cos().abs().powf(e) + ang.sin().abs().powf(e)).powf(-0.5 * sq)
                } else {
                    1.0
                };
                p[i][j] = [x * ang.cos() * s + d, y, z * ang.sin() * s + b];
            }
        }
        self.surf(&p, c, at, m);
    }

    fn loft(&mut self, at: V3, profile: &[[f64; 3]], c: Color, m: &Mat3, k: usize, sq: f64) {
        let rows: Vec<[f64; 5]> = profile
            .iter()
            .map(|r| [r[0], r[1], r[2], 0.0, 0.0])
            .collect();
        self.loft_rows(at, &rows, c, m, k, sq);
    }

    fn orb_full(
        &mut self,
        at: V3,
        size: (f64, f64, f64),
        c: Color,
        m: &Mat3,
        sq: f64,
        k: usize,
        l: usize,
        vp: Option<f64>,
    ) {
        let l = ((l as f64 * 0.46) as usize).max(6);
        let lo = -PI / 2.0 + 0.00001;
        let hi = PI / 2.0 - 0.00001;
        let w = vp.unwrap_or(sq);
        let (x, y, z) = size;
        let mut profile = Vec::with_capacity(l + 1);
        for i in 0..=l {
            let a = lo + (hi - lo) * i as f64 / l as f64;
            let v = power(a.sin(), w);
            let u = power(a.cos(), w);
            profile.push([y * v, x * u, z * u]);
        }
        self.loft(at, &profile, c, m, k, sq);
    }

    fn orb(&mut self, at: V3, size: (f64, f64, f64), c: Color) {
        self.orb_full(at, size, c, &IDENTITY, 1.0, 24, 14, None);
    }
    fn orb_m(&mut self, at: V3, size: (f64, f64, f64), c: Color, m: Mat3) {
        self.orb_full(at, size, c, &m, 1.0, 24, 14, None);
    }

    fn can_full(
        &mut self,
        at: V3,
        size: (f64, f64, f64),
        c: Color,
        m: &Mat3,
        b: f64,
        k: usize,
        sq: f64,
    ) {
        let (x, mut h, z) = size;
        h *= 0.5;
        let b = b.min(x * 0.97).min(h * 0.98).min(z * 0.97);
        let mut pf: Vec<[f64; 3]> = vec![[-h, 0.0, 0.0], [-h, x - b, z - b]];
        for an in [PI / 6.0, PI / 3.0, PI / 2.0] {
            pf.push([
                -h + b - b * an.cos(),
                x - b + b * an.sin(),
                z - b + b * an.sin(),
            ]);
        }
        let mut full = pf.clone();
        full.extend(pf.iter().rev().copied());
        self.loft(at, &full, c, m, k, sq);
    }

    fn can(&mut self, at: V3, size: (f64, f64, f64), c: Color, m: Mat3, b: f64, k: usize, sq: f64) {
        self.can_full(at, size, c, &m, b, k, sq);
    }

    fn bar(
        &mut self,
        p1: V3,
        p2: V3,
        size: SizeArg,
        c: Color,
        b: f64,
        k: usize,
        axis: V3,
        sq: f64,
    ) {
        let (w, d) = match size {
            SizeArg::Both(v) => (v, v),
            SizeArg::Wd(w, d) => (w, d),
        };
        let mid = scale(add(p1, p2), 0.5);
        let m = frame(sub(p2, p1), axis);
        self.can(mid, (w, norm(sub(p2, p1)) + b, d), c, m, b, k, sq);
    }
    fn bar_d(&mut self, p1: V3, p2: V3, w: f64, d: f64, c: Color, k: usize) {
        self.bar(p1, p2, SizeArg::Wd(w, d), c, 0.002, k, Z, 0.8);
    }
    fn bar_s(&mut self, p1: V3, p2: V3, s: f64, c: Color, k: usize) {
        self.bar(p1, p2, SizeArg::Both(s), c, 0.002, k, Z, 0.8);
    }

    fn tube(&mut self, guide: &[V3], radius: f64, c: Color, k: usize, m: usize) {
        // Natural cubic spline through guide points at unit spacing, evaluated at m samples.
        let n = guide.len();
        let mut sec: [Vec<f64>; 3] = Default::default();
        let mut profiles: [Vec<f64>; 3] = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
        for dim in 0..3 {
            for i in 0..n {
                profiles[dim][i] = guide[i][dim];
            }
            sec[dim] = natural_spline_second_derivs(&profiles[dim]);
        }
        let u: Vec<f64> = (0..m)
            .map(|i| (n as f64 - 1.0) * i as f64 / (m as f64 - 1.0))
            .collect();
        let mut a = vec![[0.0; 3]; m];
        for dim in 0..3 {
            for (i, &x) in u.iter().enumerate() {
                a[i][dim] = eval_natural(&profiles[dim], &sec[dim], x);
            }
        }
        // y = unit(gradient(a, axis=0))
        let mut y = vec![[0.0; 3]; m];
        let mut grad = vec![[0.0; 3]; m];
        for d in 0..3 {
            let col: Vec<f64> = a.iter().map(|p| p[d]).collect();
            let g = crate::filter::gradient(&col);
            for i in 0..m {
                grad[i][d] = g[i];
            }
        }
        for i in 0..m {
            y[i] = unit_arr(grad[i]);
        }
        let mut bvec = mat_col(&frame(y[0], Z), 0);
        let mut xs = Vec::with_capacity(m);
        for yy in &y {
            bvec = unit3(sub(bvec, scale(*yy, dot(*yy, bvec))));
            xs.push(bvec);
        }
        let mut zs = Vec::with_capacity(m);
        for i in 0..m {
            zs.push(cross(xs[i], y[i]));
        }
        let mut p = vec![vec![[0.0; 3]; k]; m];
        for i in 0..m {
            for j in 0..k {
                let ang = j as f64 * 2.0 * PI / k as f64;
                let off = add(
                    scale(xs[i], ang.cos() * radius),
                    scale(zs[i], ang.sin() * radius),
                );
                p[i][j] = add(a[i], off);
            }
        }
        self.surf(&p, c, [0.0; 3], &IDENTITY);
    }

    fn ring_full(
        &mut self,
        at: V3,
        size: (f64, f64),
        radius: f64,
        c: Color,
        m: &Mat3,
        sq: f64,
        k: usize,
        l: usize,
    ) {
        let mut profile = Vec::with_capacity(l + 1);
        for i in 0..=l {
            let ang = i as f64 * 2.0 * PI / l as f64;
            profile.push([
                ang.sin() * radius,
                size.0 + ang.cos() * radius,
                size.1 + ang.cos() * radius,
            ]);
        }
        self.loft(at, &profile, c, m, k, sq);
    }
    fn ring(&mut self, at: V3, size: (f64, f64), radius: f64, c: Color, m: Mat3) {
        self.ring_full(at, size, radius, c, &m, 1.0, 48, 8);
    }
    fn ring_sq(&mut self, at: V3, size: (f64, f64), radius: f64, c: Color, m: Mat3, sq: f64, k: usize, l: usize) {
        self.ring_full(at, size, radius, c, &m, sq, k, l);
    }
}

fn natural_spline_second_derivs(y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut m = vec![0.0; n];
    if n < 3 {
        return m;
    }
    // Tridiagonal system for interior points (unit spacing).
    let k = n - 2;
    let mut a = vec![0.0; k]; // sub
    let mut b = vec![4.0; k]; // diag
    let mut c = vec![0.0; k]; // super
    let mut d = vec![0.0; k];
    for i in 0..k {
        let idx = i + 1;
        d[i] = 6.0 * (y[idx + 1] - 2.0 * y[idx] + y[idx - 1]);
        if i > 0 {
            a[i] = 1.0;
        }
        if i + 1 < k {
            c[i] = 1.0;
        }
    }
    // Thomas algorithm.
    for i in 1..k {
        let w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        d[i] -= w * d[i - 1];
    }
    if k > 0 {
        m[n - 2] = d[k - 1] / b[k - 1];
        for i in (0..k - 1).rev() {
            m[i + 1] = (d[i] - c[i] * m[i + 2]) / b[i];
        }
    }
    m
}

fn eval_natural(y: &[f64], m: &[f64], x: f64) -> f64 {
    let n = y.len();
    if n == 1 {
        return y[0];
    }
    let i = (x.floor() as usize).min(n - 2);
    let t = x - i as f64;
    let a = 1.0 - t;
    let b = t;
    a * y[i] + b * y[i + 1] + ((a * a * a - a) * m[i] + (b * b * b - b) * m[i + 1]) / 6.0
}

// ---------------------------------------------------------------------------
// Character parts. Coordinates follow the Python source verbatim.

struct Parts;

fn helmet(b: &mut Builder) {
    let pal = b.pal_snapshot();
    b.joint("head");
    b.orb_full([0.0, 0.006, -0.018], (0.236, 0.186, 0.194), pal.enamel, &IDENTITY, 0.76, 112, 60, Some(0.83));
    b.orb_full([0.0, -0.001, 0.071], (0.229, 0.157, 0.149), pal.fog, &IDENTITY, 0.78, 136, 72, Some(0.74));
    b.orb_full([0.0, -0.003, 0.079], (0.227, 0.154, 0.146), pal.iron, &IDENTITY, 0.8, 136, 72, Some(0.73));
    b.orb_full([0.0, -0.005, 0.087], (0.220, 0.146, 0.146), Color::mat("102438", 0.32, 0.27, 2.0), &IDENTITY, 0.84, 144, 80, Some(0.75));
    for eye in [-1.0f64, 1.0] {
        b.orb_full([eye * 0.080, 0.009, 0.225], (0.015, 0.033, 0.012), pal.lamp, &IDENTITY, 0.84, 22, 14, None);
    }
    b.tube(&[[-0.024, -0.038, 0.23], [0.0, -0.047, 0.231], [0.024, -0.038, 0.23]], 0.0046, pal.lamp, 12, 13);
    for s in [-1.0f64, 1.0] {
        let m = rz(-90.0 * s);
        let side = |b: &mut Builder, x: f64, r: f64, w: f64, c: Color, bb: f64| {
            b.can([s * x, 0.002, -0.024], (r, w, r), c, m, bb, 48, 1.0);
        };
        side(b, 0.226, 0.114, 0.068, pal.rubber, 0.016);
        side(b, 0.249, 0.106, 0.043, pal.gun, 0.009);
        side(b, 0.262, 0.100, 0.029, pal.teal, 0.009);
        side(b, 0.271, 0.095, 0.028, pal.mint, 0.008);
        side(b, 0.281, 0.087, 0.020, pal.enamel, 0.008);
        side(b, 0.292, 0.067, 0.006, pal.iron, 0.002);
        side(b, 0.296, 0.057, 0.008, pal.slate, 0.002);
        side(b, 0.300, 0.054, 0.009, pal.iron, 0.002);
        b.ring([s * 0.305, 0.002, -0.024], (0.046, 0.046), 0.002, pal.lamp, m);
        for j in -1..=1i32 {
            let jf = j as f64;
            b.bar_d(
                [s * 0.306, -0.018 + jf.abs() * 0.008, -0.025 + jf * 0.013],
                [s * 0.306, 0.021 - jf.abs() * 0.008, -0.025 + jf * 0.013],
                0.003,
                0.003,
                pal.mint,
                8,
            );
        }
        b.bar_d([s * 0.278, -0.072, -0.093], [s * 0.273, -0.036, -0.117], 0.009, 0.006, pal.gold, 12);
        b.joint(&format!("ear{}", s as i32));
        let me = mat_mul(&rz(-s * 13.0), &rx(-13.0));
        let earfront = |b: &mut Builder, offset: f64, pf: &[[f64; 4]], col: Color| {
            let at = mat_vec(&me, [0.0, 0.0, offset]);
            let rows: Vec<[f64; 5]> = pf.iter().map(|r| [r[0], r[1], r[2], 0.0, s * r[3]]).collect();
            b.loft_rows(at, &rows, col, &me, 32, 0.64);
        };
        earfront(
            b,
            0.0,
            &[
                [-0.047, 0.077, 0.049, 0.0],
                [0.013, 0.08, 0.054, 0.0],
                [0.040, 0.066, 0.048, 0.009],
                [0.105, 0.029, 0.032, 0.025],
                [0.123, 0.020, 0.026, 0.028],
                [0.132, 0.014, 0.020, 0.028],
                [0.135, 0.006, 0.010, 0.028],
                [0.136, 0.0, 0.0, 0.028],
            ],
            pal.cer,
        );
        earfront(
            b,
            0.032,
            &[
                [0.014, 0.062, 0.017, 0.0],
                [0.027, 0.059, 0.020, 0.003],
                [0.102, 0.014, 0.013, 0.026],
                [0.108, 0.010, 0.011, 0.026],
                [0.11, 0.0, 0.0, 0.026],
            ],
            pal.iron,
        );
        earfront(
            b,
            0.043,
            &[
                [0.012, 0.048, 0.009, 0.0],
                [0.033, 0.040, 0.010, 0.006],
                [0.089, 0.010, 0.005, 0.022],
                [0.094, 0.003, 0.003, 0.022],
            ],
            pal.mint,
        );
        b.joint("head");
        let mc = mat_mul(&rz(-s * 34.0), &rx(-24.0));
        b.orb_full([s * 0.216, 0.088, 0.072], (0.015, 0.010, 0.031), pal.gold, &mc, 0.73, 18, 9, None);
        for j in 0..3i32 {
            let jf = j as f64;
            b.bar_d(
                [s * (0.108 + jf * 0.018), 0.147, -0.114 + jf * 0.006],
                [s * (0.105 + jf * 0.018), 0.127, -0.151 + jf * 0.007],
                0.004,
                0.006,
                pal.slate,
                10,
            );
        }
    }
    b.can([0.0, -0.175, 0.0], (0.112, 0.031, 0.102), pal.iron, IDENTITY, 0.012, 28, 1.0);
    b.ring([0.0, -0.184, 0.0], (0.097, 0.087), 0.006, pal.mint, IDENTITY);
}

fn body(b: &mut Builder, id: usize) {
    let pal = b.pal_snapshot();
    b.joint("neck");
    b.can([0.0, 0.0, 0.0], (0.074, 0.222, 0.071), pal.rubber, IDENTITY, 0.009, 28, 1.0);
    for j in 0..5i32 {
        b.ring([0.0, -0.054 + j as f64 * 0.027, 0.0], (0.073, 0.071), 0.0047, pal.gun, IDENTITY);
    }
    b.joint("core");
    b.orb_full([0.0, 0.0, 0.0], (0.103, 0.177, 0.084), pal.rubber, &IDENTITY, 0.84, 24, 14, None);
    for i in 0..4i32 {
        let m = 0.018 * (i as f64 - 1.5);
        b.can([0.0, m - 0.034, 0.0], (0.104 + m.abs() * 0.25, 0.015, 0.086), pal.iron, IDENTITY, 0.004, 28, 0.81);
    }
    b.joint("chest");
    b.orb_full([0.0, -0.079, -0.002], (0.146, 0.151, 0.094), pal.iron, &IDENTITY, 0.77, 32, 18, None);
    b.loft(
        [0.0, 0.0, 0.0],
        &[
            [-0.199, 0.0, 0.0],
            [-0.197, 0.104, 0.077],
            [-0.188, 0.117, 0.088],
            [-0.165, 0.124, 0.093],
            [-0.112, 0.147, 0.108],
            [-0.067, 0.165, 0.113],
            [-0.021, 0.163, 0.099],
            [0.015, 0.135, 0.083],
            [0.028, 0.095, 0.067],
            [0.03, 0.0, 0.0],
        ],
        pal.enamel,
        &IDENTITY,
        48,
        0.8,
    );
    b.can([0.0, -0.193, 0.0], (0.117, 0.026, 0.092), pal.gun, IDENTITY, 0.008, 28, 0.76);
    b.can([0.0, -0.188, 0.002], (0.121, 0.013, 0.094), pal.mint, IDENTITY, 0.004, 28, 0.78);
    b.can([0.0, 0.027, -0.013], (0.128, 0.059, 0.105), pal.teal, rx(-12.0), 0.024, 36, 0.78);
    b.ring_sq([0.0, 0.045, -0.010], (0.110, 0.085), 0.022, pal.mint, rx(-12.0), 0.8, 44, 14);
    b.can([0.0, 0.052, 0.0], (0.086, 0.031, 0.08), pal.jet, IDENTITY, 0.008, 28, 1.0);
    for s in [-1.0f64, 1.0] {
        b.tube(
            &[
                [s * 0.032, -0.134, 0.104],
                [s * 0.083, -0.113, 0.099],
                [s * 0.133, -0.072, 0.084],
                [s * 0.142, -0.036, 0.063],
            ],
            0.009,
            pal.teal,
            10,
            13,
        );
        b.tube(
            &[
                [s * 0.056, -0.147, 0.097],
                [s * 0.096, -0.127, 0.092],
                [s * 0.117, -0.109, 0.083],
            ],
            0.004,
            pal.iron,
            10,
            13,
        );
        b.can([s * 0.158, -0.021, 0.0], (0.078, 0.060, 0.078), pal.gun, rz(-90.0 * s), 0.014, 28, 1.0);
        for i in 0..2i32 {
            let i = i as f64;
            b.bar_d(
                [s * 0.076, -0.042 + i * 0.014, 0.101 - i * 0.004],
                [s * 0.103, -0.042 + i * 0.014, 0.094 - i * 0.004],
                0.0028,
                0.003,
                pal.iron,
                8,
            );
        }
        b.orb_full([s * 0.127, 0.006, 0.064], (0.020, 0.007, 0.014), pal.yellow, &rz(-s * 19.0), 0.68, 12, 8, None);
    }
    let m = rx(90.0);
    b.can([0.0, -0.073, 0.110], (0.069, 0.017, 0.069), pal.cer, m, 0.006, 40, 1.0);
    b.can([0.0, -0.073, 0.12], (0.061, 0.013, 0.061), pal.jet, m, 0.004, 40, 1.0);
    b.ring([0.0, -0.073, 0.127], (0.053, 0.053), 0.002, pal.teal, m);
    let strokes = |b: &mut Builder, points: &[(f64, f64)]| {
        for w in points.windows(2) {
            let p1 = [w[0].0 * 0.001, -0.073 + w[0].1 * 0.001, 0.130];
            let p2 = [w[1].0 * 0.001, -0.073 + w[1].1 * 0.001, 0.130];
            b.bar(p1, p2, SizeArg::Wd(0.0067, 0.003), pal.lamp, 0.003, 10, Z, 0.8);
            b.orb_full(p2, (0.0064, 0.0064, 0.003), pal.lamp, &IDENTITY, 1.0, 12, 7, None);
        }
    };
    match id {
        0 => {
            strokes(b, &[(-25.0, -28.0), (-3.0, 29.0), (3.0, 29.0), (25.0, -28.0)]);
            strokes(b, &[(-16.0, -7.0), (16.0, -7.0)]);
        }
        1 => {
            strokes(
                b,
                &[
                    (-19.0, -29.0),
                    (-19.0, 29.0),
                    (7.0, 29.0),
                    (17.0, 26.0),
                    (21.0, 19.0),
                    (21.0, 9.0),
                    (13.0, 1.0),
                    (-16.0, 1.0),
                ],
            );
            strokes(
                b,
                &[
                    (10.0, 1.0),
                    (21.0, -5.0),
                    (23.0, -15.0),
                    (19.0, -24.0),
                    (10.0, -29.0),
                    (-19.0, -29.0),
                ],
            );
        }
        2 => {
            strokes(
                b,
                &[
                    (22.0, 18.0),
                    (14.0, 27.0),
                    (1.0, 30.0),
                    (-12.0, 27.0),
                    (-22.0, 14.0),
                    (-23.0, -4.0),
                    (-19.0, -20.0),
                    (-10.0, -28.0),
                    (5.0, -29.0),
                    (17.0, -23.0),
                    (22.0, -17.0),
                ],
            );
        }
        3 => {
            strokes(
                b,
                &[
                    (-20.0, -29.0),
                    (-20.0, 29.0),
                    (1.0, 29.0),
                    (14.0, 24.0),
                    (22.0, 12.0),
                    (22.0, -11.0),
                    (14.0, -23.0),
                    (3.0, -29.0),
                    (-20.0, -29.0),
                ],
            );
        }
        _ => {}
    }
    b.can([0.0, -0.083, -0.102], (0.100, 0.054, 0.116), pal.gun, rx(-90.0), 0.012, 24, 0.5);
    b.can([0.0, -0.080, -0.131], (0.086, 0.024, 0.098), pal.cer, rx(-90.0), 0.009, 24, 0.5);
    for i in 0..3i32 {
        b.bar_s(
            [-0.043, -0.085 + i as f64 * 0.015, -0.145],
            [0.043, -0.085 + i as f64 * 0.015, -0.145],
            0.004,
            pal.iron,
            10,
        );
    }
    b.joint("pelvis");
    b.loft(
        [0.0, 0.0, 0.0],
        &[
            [-0.085, 0.0, 0.0],
            [-0.079, 0.061, 0.056],
            [-0.043, 0.126, 0.086],
            [0.004, 0.155, 0.103],
            [0.043, 0.148, 0.099],
            [0.083, 0.124, 0.085],
            [0.085, 0.0, 0.0],
        ],
        pal.rubber,
        &IDENTITY,
        36,
        0.8,
    );
    b.can([0.0, 0.066, 0.0], (0.142, 0.051, 0.102), pal.seal, IDENTITY, 0.011, 36, 0.7);
    b.can([0.0, 0.068, 0.002], (0.145, 0.032, 0.103), pal.teal, IDENTITY, 0.007, 36, 0.69);
    b.can([0.0, 0.066, 0.102], (0.044, 0.021, 0.023), pal.fog, rx(90.0), 0.005, 24, 0.42);
    b.can([0.0, 0.066, 0.115], (0.036, 0.010, 0.017), pal.gun, rx(90.0), 0.003, 24, 0.46);
    for i in 0..3i32 {
        let i = i as f64;
        let col = if i < 2.0 { pal.lamp } else { pal.gold };
        b.bar_s(
            [-0.022 + i * 0.018, 0.059, 0.121],
            [-0.014 + i * 0.018, 0.074, 0.121],
            0.004,
            col,
            8,
        );
    }
    for s in [-1.0f64, 1.0] {
        b.can([s * 0.123, 0.034, -0.005], (0.069, 0.045, 0.048), pal.teal, rz(-90.0 * s), 0.012, 20, 0.68);
        b.bar_d([s * 0.087, 0.048, 0.099], [s * 0.087, 0.091, 0.095], 0.008, 0.007, pal.cer, 10);
        b.bar_d([s * 0.11, 0.05, 0.087], [s * 0.11, 0.085, 0.083], 0.005, 0.006, pal.gold, 10);
    }
}

fn arm(b: &mut Builder, s: f64) {
    let pal = b.pal_snapshot();
    b.joint(&format!("arm{}", s as i32));
    b.orb([0.0; 3], (0.072, 0.072, 0.072), pal.gun);
    b.loft(
        [0.0; 3],
        &[
            [-0.224, 0.041, 0.041],
            [-0.198, 0.046, 0.046],
            [-0.14, 0.053, 0.054],
            [-0.065, 0.063, 0.063],
            [-0.044, 0.06, 0.06],
        ],
        pal.rubber,
        &IDENTITY,
        26,
        1.0,
    );
    b.can([0.0, -0.057, 0.0], (0.084, 0.080, 0.084), pal.enamel, IDENTITY, 0.02, 28, 1.0);
    b.orb_full([0.0, -0.014, 0.0], (0.083, 0.085, 0.083), pal.enamel, &IDENTITY, 1.0, 30, 18, None);
    b.can([0.0, -0.099, 0.0], (0.078, 0.019, 0.078), pal.teal, IDENTITY, 0.006, 28, 1.0);
    b.can([0.0, -0.115, 0.0], (0.071, 0.02, 0.071), pal.mint, IDENTITY, 0.006, 28, 1.0);
    b.can([0.0, -0.133, 0.0], (0.060, 0.013, 0.060), pal.iron, IDENTITY, 0.004, 28, 1.0);
    b.can([0.0, -0.194, 0.0], (0.050, 0.023, 0.050), pal.slate, IDENTITY, 0.004, 28, 1.0);
    b.can([0.0, -0.211, 0.0], (0.048, 0.012, 0.048), pal.gold, IDENTITY, 0.003, 28, 1.0);
    b.joint(&format!("fore{}", s as i32));
    b.orb([0.0; 3], (0.056, 0.056, 0.056), pal.iron);
    b.can([0.0, -0.045, 0.0], (0.049, 0.05, 0.049), pal.gun, IDENTITY, 0.007, 28, 1.0);
    b.loft(
        [0.0; 3],
        &[
            [-0.194, 0.046, 0.05],
            [-0.182, 0.050, 0.054],
            [-0.120, 0.061, 0.062],
            [-0.082, 0.068, 0.068],
            [-0.059, 0.065, 0.066],
            [-0.046, 0.057, 0.058],
            [-0.042, 0.048, 0.05],
        ],
        pal.cer,
        &IDENTITY,
        32,
        1.0,
    );
    b.can([0.0, -0.176, 0.0], (0.056, 0.018, 0.057), pal.mint, IDENTITY, 0.005, 28, 1.0);
    b.can([0.0, -0.197, 0.0], (0.052, 0.026, 0.053), pal.gun, IDENTITY, 0.006, 28, 1.0);
    b.can([0.0, -0.213, 0.0], (0.048, 0.018, 0.049), pal.rubber, IDENTITY, 0.003, 28, 1.0);
    b.ring([0.0, -0.200, 0.0], (0.052, 0.053), 0.0027, pal.lamp, IDENTITY);
    for bb in [-1.0f64, 1.0] {
        b.can(
            [0.0, -0.103, bb * 0.062],
            (0.018, 0.008, 0.039),
            pal.jet,
            rx(90.0 * bb - 9.0 * bb),
            0.003,
            16,
            0.55,
        );
        b.bar_d([0.0, -0.122, bb * 0.065], [0.0, -0.087, bb * 0.071], 0.004, 0.003, pal.lamp, 10);
    }
    b.joint(&format!("hand{}", s as i32));
    b.orb_full([0.0; 3], (0.041, 0.041, 0.04), pal.gun, &IDENTITY, 1.0, 16, 10, None);
    b.orb_full([0.0, -0.051, 0.0], (0.049, 0.058, 0.034), pal.rubber, &IDENTITY, 0.67, 18, 12, None);
    b.orb_full([0.0, -0.049, 0.023], (0.047, 0.046, 0.018), pal.enamel, &IDENTITY, 0.65, 20, 10, None);
    b.bar_d([-0.022, -0.037, 0.041], [0.022, -0.037, 0.041], 0.004, 0.003, pal.teal, 8);
    for j in 0..5i32 {
        b.joint(&format!("f{}.{}", s as i32, j));
        let l = [0.049, 0.055, 0.051, 0.043, 0.045][j as usize];
        let w = if j == 4 { 0.0135 } else { 0.0116 };
        b.orb_full([0.0, -0.016, 0.0], (w, 0.024, w), pal.seal, &IDENTITY, 1.0, 10, 8, None);
        b.orb_full([0.0, -l + 0.009, -0.006], (w, 0.020, w), pal.jet, &rx(18.0), 1.0, 10, 8, None);
        b.orb_full([0.0, -0.017, 0.009], (0.009, 0.016, 0.006), pal.fog, &IDENTITY, 1.0, 10, 6, None);
    }
}

fn leg(b: &mut Builder, s: f64) {
    let pal = b.pal_snapshot();
    b.joint(&format!("thigh{}", s as i32));
    b.orb([0.0; 3], (0.082, 0.082, 0.082), pal.rubber);
    b.loft(
        [0.0; 3],
        &[
            [-0.331, 0.048, 0.050],
            [-0.302, 0.054, 0.057],
            [-0.22, 0.066, 0.067],
            [-0.127, 0.075, 0.078],
            [-0.075, 0.080, 0.082],
            [-0.02, 0.079, 0.079],
            [0.02, 0.066, 0.069],
        ],
        pal.seal,
        &IDENTITY,
        28,
        1.0,
    );
    b.loft(
        [0.0; 3],
        &[
            [-0.161, 0.083, 0.086],
            [-0.143, 0.088, 0.091],
            [-0.067, 0.092, 0.093],
            [-0.020, 0.088, 0.090],
            [0.021, 0.076, 0.08],
            [0.045, 0.061, 0.062],
        ],
        pal.iron,
        &IDENTITY,
        32,
        0.83,
    );
    b.can([0.0, -0.159, 0.0], (0.087, 0.022, 0.089), pal.teal, IDENTITY, 0.006, 32, 0.83);
    b.can([0.0, -0.152, 0.0], (0.089, 0.012, 0.092), pal.mint, IDENTITY, 0.003, 32, 0.83);
    b.can([0.0, -0.203, 0.0], (0.072, 0.019, 0.074), pal.jet, IDENTITY, 0.004, 28, 1.0);
    b.can([0.0, -0.291, 0.0], (0.059, 0.039, 0.061), pal.iron, IDENTITY, 0.006, 28, 1.0);
    b.can([0.0, -0.301, 0.0], (0.060, 0.013, 0.062), pal.fog, IDENTITY, 0.004, 28, 1.0);
    for i in 0..2i32 {
        let i = i as f64;
        let col = if i == 0.0 { pal.cer } else { pal.mint };
        b.bar_d(
            [s * (0.084 - i * 0.005), -0.142, 0.03 + i * 0.013],
            [s * (0.085 - i * 0.005), -0.013, 0.03 + i * 0.013],
            0.005,
            0.009,
            col,
            10,
        );
    }
    b.joint(&format!("shin{}", s as i32));
    b.orb([0.0; 3], (0.066, 0.066, 0.066), pal.gun);
    b.can([0.0; 3], (0.044, 0.14, 0.044), pal.iron, rz(90.0), 0.009, 24, 1.0);
    for i in [-1.0f64, 1.0] {
        b.can([i * 0.07, 0.0, 0.0], (0.033, 0.008, 0.033), pal.slate, rz(90.0), 0.003, 20, 1.0);
        b.can([i * 0.075, 0.0, 0.0], (0.018, 0.006, 0.018), pal.teal, rz(90.0), 0.002, 16, 1.0);
    }
    b.orb_full([0.0, -0.012, 0.046], (0.054, 0.061, 0.032), pal.enamel, &IDENTITY, 0.8, 22, 14, None);
    b.loft_rows(
        [0.0; 3],
        &[
            [-0.289, 0.050, 0.050, 0.0, 0.0],
            [-0.26, 0.051, 0.052, 0.0, 0.0],
            [-0.194, 0.058, 0.059, 0.0, 0.0],
            [-0.135, 0.073, 0.074, 0.0, -0.005],
            [-0.097, 0.077, 0.075, 0.0, -0.007],
            [-0.062, 0.073, 0.069, 0.0, 0.0],
            [-0.046, 0.057, 0.052, 0.0, 0.0],
            [-0.034, 0.043, 0.045, 0.0, 0.0],
        ],
        pal.cer,
        &IDENTITY,
        32,
        1.0,
    );
    b.can([0.0, -0.262, 0.0], (0.055, 0.028, 0.057), pal.gun, IDENTITY, 0.004, 28, 1.0);
    b.can([0.0, -0.283, 0.0], (0.055, 0.022, 0.055), pal.rubber, IDENTITY, 0.004, 28, 1.0);
    b.can([0.0, -0.312, 0.0], (0.053, 0.036, 0.053), pal.jet, IDENTITY, 0.003, 28, 1.0);
    b.can([0.0, -0.085, -0.003], (0.076, 0.020, 0.074), pal.teal, IDENTITY, 0.006, 28, 1.0);
    b.can([0.0, -0.105, -0.006], (0.078, 0.016, 0.076), pal.mint, IDENTITY, 0.004, 28, 1.0);
    b.bar_d([0.0, -0.221, 0.056], [0.0, -0.137, 0.067], 0.009, 0.004, pal.fog, 10);
    b.bar_d([0.0, -0.208, 0.061], [0.0, -0.161, 0.067], 0.004, 0.003, pal.teal, 8);
    b.joint(&format!("boot{}", s as i32));
    b.can([0.0, -0.090, 0.054], (0.084, 0.030, 0.148), pal.sole, IDENTITY, 0.010, 36, 0.55);
    b.can([0.0, -0.074, 0.054], (0.088, 0.036, 0.151), pal.cer, IDENTITY, 0.013, 36, 0.57);
    b.can([0.0, -0.056, 0.054], (0.087, 0.019, 0.15), pal.iron, IDENTITY, 0.007, 36, 0.56);
    b.can([0.0, -0.043, 0.003], (0.087, 0.019, 0.099), pal.mint, IDENTITY, 0.006, 32, 0.58);
    b.loft_rows(
        [0.0; 3],
        &[
            [-0.057, 0.081, 0.145, 0.0, 0.054],
            [-0.038, 0.083, 0.143, 0.0, 0.053],
            [-0.016, 0.08, 0.135, 0.0, 0.047],
            [0.004, 0.076, 0.115, 0.0, 0.031],
            [0.037, 0.072, 0.083, 0.0, 0.009],
            [0.058, 0.071, 0.073, 0.0, 0.0],
            [0.065, 0.064, 0.070, 0.0, 0.0],
            [0.067, 0.05, 0.05, 0.0, 0.0],
        ],
        pal.enamel,
        &IDENTITY,
        32,
        0.68,
    );
    b.can([0.0, 0.054, -0.003], (0.075, 0.035, 0.078), pal.gun, IDENTITY, 0.010, 28, 0.75);
    b.can([0.0, 0.066, -0.003], (0.074, 0.013, 0.076), pal.teal, IDENTITY, 0.005, 28, 0.78);
    b.orb_full([0.0, 0.019, 0.081], (0.047, 0.059, 0.023), pal.seal, &rx(-38.0), 0.56, 18, 10, None);
    for j in 0..3i32 {
        let y = 0.040 - j as f64 * 0.016;
        let z = 0.093 + j as f64 * 0.016;
        b.bar_d([-0.039, y, z], [0.039, y, z], 0.006, 0.006, pal.cer, 10);
    }
    for side in [-1.0f64, 1.0] {
        b.bar_d([side * 0.082, -0.026, 0.020], [side * 0.070, 0.019, 0.071], 0.009, 0.006, pal.cer, 10);
        b.bar_d([side * 0.083, -0.026, -0.012], [side * 0.070, 0.019, 0.039], 0.007, 0.006, pal.teal, 10);
        b.bar_d([side * 0.084, -0.079, -0.031], [side * 0.087, -0.079, 0.032], 0.005, 0.004, pal.slate, 8);
    }
    b.can([0.0, 0.034, -0.074], (0.022, 0.09, 0.012), pal.gold, rx(-8.0), 0.005, 14, 0.6);
}

impl Builder {
    fn pal_snapshot(&self) -> Palette {
        Palette {
            cer: self.pal.cer,
            fog: self.pal.fog,
            slate: self.pal.slate,
            gun: self.pal.gun,
            iron: self.pal.iron,
            rubber: self.pal.rubber,
            jet: self.pal.jet,
            seal: self.pal.seal,
            yellow: self.pal.yellow,
            sole: self.pal.sole,
            enamel: self.pal.enamel,
            teal: self.pal.teal,
            mint: self.pal.mint,
            lamp: self.pal.lamp,
            gold: self.pal.gold,
        }
    }
}

pub struct Robot {
    pub verts: Vec<[f32; 13]>,
    pub tris: Vec<[u32; 3]>,
    pub bones: Vec<String>,
    pub tint_hex: String,
}

/// Build the 29-link robot for performer `index` (0..).
pub fn create(index: usize) -> Robot {
    let colors = [
        ("02C9C0", "00787F", "11EADB", "31FFF2", "FF9936"),
        ("FFB610", "B25C01", "FFCE24", "FFD44B", "FF7631"),
        ("F13F83", "A51856", "FF6198", "FF709C", "FFBB67"),
        ("8660F4", "4834AB", "AC89FF", "B09BFF", "FFB041"),
        ("578CF2", "2F54A9", "86BAFF", "90E4FF", "FFA643"),
        ("87C83E", "419032", "C5FA7A", "CBFF70", "FF9328"),
    ];
    let id = index % colors.len();
    let (shell, dark, edge, lit, clip) = colors[id];
    let mut b = Builder::new();
    let mut pal = base_palette();
    pal.enamel = Color::mat(shell, 0.29, 0.115, 0.0);
    pal.teal = Color::mat(dark, 0.31, 0.16, 0.0);
    pal.mint = Color::mat(edge, 0.28, 0.11, 0.0);
    pal.lamp = Color::mat(lit, 0.27, 0.04, 1.0);
    pal.gold = Color::mat(clip, 0.31, 0.18, 0.0);
    b.pal = pal;
    helmet(&mut b);
    body(&mut b, id);
    for s in [1.0f64, -1.0] {
        arm(&mut b, s);
        leg(&mut b, s);
    }
    Robot {
        verts: b.verts,
        tris: b.tris,
        bones: b.bones,
        tint_hex: shell.to_string(),
    }
}
