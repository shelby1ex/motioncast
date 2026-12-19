//! 1D signal filters matching SciPy's `scipy.ndimage` defaults used by the Python pipeline.

fn clamp_i(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// `scipy.ndimage.gaussian_filter1d(x, sigma, mode="nearest", truncate=4.0)`.
pub fn gaussian_filter1d(x: &[f64], sigma: f64) -> Vec<f64> {
    let n = x.len();
    if n == 0 || sigma <= 1e-15 {
        return x.to_vec();
    }
    let radius = (4.0 * sigma + 0.5) as usize;
    let mut weights = Vec::with_capacity(2 * radius + 1);
    let mut sum = 0.0;
    for i in 0..=2 * radius {
        let d = i as f64 - radius as f64;
        let w = (-0.5 * (d / sigma) * (d / sigma)).exp();
        weights.push(w);
        sum += w;
    }
    for w in &mut weights {
        *w /= sum;
    }
    let mut out = vec![0.0; n];
    for (i, o) in out.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (k, w) in weights.iter().enumerate() {
            let j = clamp_i(i as isize + k as isize - radius as isize, n);
            acc += w * x[j];
        }
        *o = acc;
    }
    out
}

/// `np.percentile` with linear interpolation over a sorted window.
pub fn percentile_of_sorted(sorted: &[f64], percentile: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let rank = (percentile / 100.0) * (n as f64 - 1.0);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

fn clamped_window(x: &[f64], i: usize, size: usize, out: &mut Vec<f64>) {
    let n = x.len();
    let half = (size / 2) as isize;
    out.clear();
    for k in -half..=(size as isize - 1 - half) {
        out.push(x[clamp_i(i as isize + k, n)]);
    }
    out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
}

/// `scipy.ndimage.percentile_filter(x, percentile, size, mode="nearest")` (1D).
///
/// SciPy selects `rank = int(size * percentile / 100)` (no interpolation) and
/// the window spans `[-size/2, size-1-size/2]` around each sample.
pub fn percentile_filter(x: &[f64], percentile: f64, size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let mut p = percentile;
    if p < 0.0 {
        p += 100.0;
    }
    let rank = if p >= 100.0 {
        size - 1
    } else {
        ((size as f64) * p.clamp(0.0, 100.0) / 100.0) as usize
    };
    let rank = rank.min(size - 1);
    let mut out = vec![0.0; n];
    let mut window = Vec::with_capacity(size);
    for (i, o) in out.iter_mut().enumerate() {
        clamped_window(x, i, size, &mut window);
        *o = window[rank];
    }
    out
}

/// `scipy.ndimage.median_filter(x, size, mode="nearest")`: rank `size / 2`.
pub fn median_filter(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let rank = (size / 2).min(size - 1);
    let mut out = vec![0.0; n];
    let mut window = Vec::with_capacity(size);
    for (i, o) in out.iter_mut().enumerate() {
        clamped_window(x, i, size, &mut window);
        *o = window[rank];
    }
    out
}

/// `scipy.ndimage.maximum_filter1d(x, size, mode="nearest")`.
pub fn maximum_filter1d(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size <= 1 {
        return x.to_vec();
    }
    let half = (size / 2) as isize;
    let mut out = vec![0.0; n];
    for (i, o) in out.iter_mut().enumerate() {
        let mut m = f64::NEG_INFINITY;
        for k in -half..=(size as isize - 1 - half) {
            m = m.max(x[clamp_i(i as isize + k, n)]);
        }
        *o = m;
    }
    out
}

/// `np.gradient(x)` with unit spacing (edge_order=1).
pub fn gradient(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut out = vec![0.0; n];
    if n == 0 {
        return out;
    }
    if n == 1 {
        return out;
    }
    out[0] = x[1] - x[0];
    out[n - 1] = x[n - 1] - x[n - 2];
    for i in 1..n - 1 {
        out[i] = 0.5 * (x[i + 1] - x[i - 1]);
    }
    out
}

/// `np.interp(query, xp, fp)` with ascending `xp` and edge clamping.
pub fn interp(query: &[f64], xp: &[f64], fp: &[f64]) -> Vec<f64> {
    assert_eq!(xp.len(), fp.len());
    let mut out = Vec::with_capacity(query.len());
    if xp.is_empty() {
        out.resize(query.len(), f64::NAN);
        return out;
    }
    let mut j = 0usize;
    for &q in query {
        if q <= xp[0] {
            out.push(fp[0]);
            continue;
        }
        if q >= xp[xp.len() - 1] {
            out.push(fp[fp.len() - 1]);
            continue;
        }
        while j + 1 < xp.len() && xp[j + 1] < q {
            j += 1;
        }
        // Advance while q is beyond the next knot.
        let mut k = j;
        while k + 1 < xp.len() && xp[k + 1] < q {
            k += 1;
        }
        j = k;
        let (x0, x1) = (xp[k], xp[k + 1]);
        let t = if x1 == x0 { 0.0 } else { (q - x0) / (x1 - x0) };
        out.push(fp[k] + t * (fp[k + 1] - fp[k]));
    }
    out
}

/// `np.interp` for integer sample indices against sorted integer keys.
pub fn interp_at(keys: &[usize], values: &[f64], at: &[usize]) -> Vec<f64> {
    let kp: Vec<f64> = keys.iter().map(|&k| k as f64).collect();
    let q: Vec<f64> = at.iter().map(|&k| k as f64).collect();
    interp(&q, &kp, values)
}

/// `np.percentile(x, p, method="nearest")`.
pub fn percentile_nearest(x: &[f64], percentile: f64) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if s.is_empty() {
        return f64::NAN;
    }
    let n = s.len();
    let idx = ((percentile / 100.0) * (n as f64 - 1.0)).round_ties_even() as usize;
    s[idx.min(n - 1)]
}

/// `np.median` (linear interpolation for even counts).
pub fn median(x: &[f64]) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    percentile_of_sorted(&s, 50.0)
}

/// `np.unwrap` on radians.
pub fn unwrap(angles: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(angles.len());
    if angles.is_empty() {
        return out;
    }
    let mut prev = angles[0];
    let mut offset = 0.0;
    out.push(prev);
    for &a in &angles[1..] {
        let d = a - prev;
        if d > std::f64::consts::PI {
            offset -= std::f64::consts::TAU;
        } else if d < -std::f64::consts::PI {
            offset += std::f64::consts::TAU;
        }
        prev = a;
        out.push(a + offset);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_matches_scipy() {
        let x = [0.0, 1.0, 4.0, 2.0, 8.0, 5.0, 3.0];
        let g = gaussian_filter1d(&x, 1.2);
        // scipy.ndimage.gaussian_filter1d(x, 1.2, mode="nearest")
        let expect = [
            0.60629658, 1.5614082, 2.77483486, 4.0292642, 4.94684962, 4.76851047, 3.87090876,
        ];
        for (a, b) in g.iter().zip(expect.iter()) {
            assert!((a - b).abs() < 1e-7, "{a} vs {b}");
        }
    }

    #[test]
    fn percentile_and_median() {
        // scipy.ndimage.percentile_filter(y, 50, 3, mode="nearest")
        let y = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0];
        let p = percentile_filter(&y, 50.0, 3);
        assert_eq!(p, vec![3.0, 3.0, 1.0, 4.0, 5.0, 5.0, 2.0]);
        assert_eq!(median_filter(&y, 3), p);
        // even sizes: median_filter takes rank size/2; percentile takes int(size*p/100)
        let x = [1.0, 5.0, 2.0, 8.0, 3.0, 9.0];
        assert_eq!(median_filter(&x, 4), vec![1.0, 2.0, 5.0, 5.0, 8.0, 9.0]);
        assert_eq!(
            percentile_filter(&x, 80.0, 4),
            vec![5.0, 5.0, 8.0, 8.0, 9.0, 9.0]
        );
        assert_eq!(
            percentile_filter(&x, 40.0, 4),
            vec![1.0, 1.0, 2.0, 3.0, 3.0, 8.0]
        );
        // short input with clamping (nearest)
        assert_eq!(
            median_filter(&[3.0, 1.0, 2.0], 5),
            vec![3.0, 2.0, 2.0]
        );
        assert_eq!(maximum_filter1d(&x, 4), vec![5.0, 5.0, 8.0, 8.0, 9.0, 9.0]);
        assert_eq!(median(&[1.0, 2.0, 3.0, 4.0]), 2.5);
        assert_eq!(
            percentile_nearest(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 65.0),
            5.0
        );
    }
}
