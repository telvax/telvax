//! Native clustering and dimensionality reduction for `std.ml` (#696): HDBSCAN and UMAP
//! over `Tensor[f64, N, D]`, with deterministic seeds and no Python bridge.

use std::sync::Arc;

use crate::RuntimeError;
use crate::value::{TensorVal, Value};

fn err(msg: impl Into<String>) -> Result<Value, RuntimeError> {
    Err(RuntimeError::new(msg))
}

fn want_i64(v: &Value, name: &str) -> Result<i64, RuntimeError> {
    match v {
        Value::Int(n) => Ok(*n),
        other => Err(RuntimeError::new(format!(
            "{name}: expected Int, found {}",
            other.type_name()
        ))),
    }
}

fn matrix(args: &[Value], name: &str) -> Result<(usize, usize, Vec<f64>), RuntimeError> {
    let Value::Tensor(t) = &args[0] else {
        return Err(RuntimeError::new(format!(
            "{name}: argument 1 must be a Tensor"
        )));
    };
    if t.shape.len() != 2 {
        return Err(RuntimeError::new(format!(
            "{name}: expected a rank-2 [N, D] tensor"
        )));
    }
    Ok((t.shape[0], t.shape[1], t.to_f64_vec()))
}

fn euclidean(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let na = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 1.0;
    }
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    (1.0 - dot / (na * nb)).clamp(0.0, 2.0)
}

fn pairwise(n: usize, d: usize, x: &[f64], metric: &str) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    let f = if metric == "cosine" {
        cosine
    } else {
        euclidean
    };
    for i in 0..n {
        for j in (i + 1)..n {
            let v = f(&x[i * d..(i + 1) * d], &x[j * d..(j + 1) * d]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

/// HDBSCAN (`std.ml.hdbscan(x, min_cluster_size, metric?) -> Tensor[i64, N]`):
/// mutual-reachability MST, single-linkage hierarchy and excess-of-mass (EOM) cluster
/// extraction; noise points get `-1`.
fn hdbscan(args: &[Value]) -> Result<Value, RuntimeError> {
    const NAME: &str = "std.ml.hdbscan";
    if !(2..=3).contains(&args.len()) {
        return err(format!("{NAME}: expected 2 to 3 argument(s)"));
    }
    let (n, d, x) = matrix(args, NAME)?;
    let mcs = want_i64(&args[1], NAME)? as usize;
    if mcs < 2 {
        return err(format!("{NAME}: min_cluster_size must be at least 2"));
    }
    let metric = match args.get(2) {
        None => "euclidean",
        Some(Value::Str(s)) if s.as_ref() == "euclidean" || s.as_ref() == "cosine" => s.as_ref(),
        Some(_) => {
            return err(format!(
                "{NAME}: metric must be \"euclidean\" or \"cosine\""
            ));
        }
    };
    if n == 0 {
        return Ok(Value::Tensor(Arc::new(TensorVal::from_i64(
            vec![0],
            vec![],
        ))));
    }
    let k = (mcs - 1).min(n.saturating_sub(1));
    let dist = pairwise(n, d, &x, metric);
    let mut core = vec![0.0_f64; n];
    for i in 0..n {
        let mut nn: Vec<f64> = (0..n)
            .filter(|&j| j != i)
            .map(|j| dist[i * n + j])
            .collect();
        nn.select_nth_unstable_by(k.saturating_sub(1), |a, b| a.total_cmp(b));
        core[i] = nn[k.saturating_sub(1)];
    }
    let mr = |i: usize, j: usize| dist[i * n + j].max(core[i]).max(core[j]);
    // Prim's MST on the mutual-reachability graph.
    let mut in_tree = vec![false; n];
    let mut best = vec![f64::INFINITY; n];
    let mut parent = vec![usize::MAX; n];
    best[0] = 0.0;
    let mut edges: Vec<(f64, usize, usize)> = Vec::with_capacity(n.saturating_sub(1));
    for _ in 0..n {
        let mut u = usize::MAX;
        for i in 0..n {
            if !in_tree[i] && (u == usize::MAX || best[i] < best[u]) {
                u = i;
            }
        }
        if u == usize::MAX {
            break;
        }
        in_tree[u] = true;
        if parent[u] != usize::MAX {
            edges.push((best[u], u, parent[u]));
        }
        for v in 0..n {
            if !in_tree[v] {
                let w = mr(u, v);
                if w < best[v] {
                    best[v] = w;
                    parent[v] = u;
                }
            }
        }
    }
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Condensed cluster tree with excess-of-mass (EOM) selection (HDBSCAN).
    // Each component tracks its birth level, death level and the child roots merged into it.
    let mut uf: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let mut birth = vec![0.0_f64; n];
    let mut death = vec![f64::INFINITY; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut up = vec![usize::MAX; n];
    fn find(uf: &mut [usize], a: usize) -> usize {
        let mut r = a;
        while uf[r] != r {
            r = uf[r];
        }
        let mut c = a;
        while uf[c] != r {
            let next = uf[c];
            uf[c] = r;
            c = next;
        }
        r
    }
    let max_level = edges.last().map_or(0.0, |e| e.0) + 1.0;
    for &(w, a, b) in &edges {
        let (ra, rb) = (find(&mut uf, a), find(&mut uf, b));
        if ra == rb {
            continue;
        }
        let (lo, hi) = if size[ra] >= size[rb] {
            (rb, ra)
        } else {
            (ra, rb)
        };
        death[lo] = w;
        birth[hi] = w;
        size[hi] += size[lo];
        children[hi].push(lo);
        uf[lo] = hi;
        up[lo] = hi;
    }
    let final_root = find(&mut uf, 0);
    death[final_root] = max_level;
    // Bottom-up EOM: a cluster is selected when its own stability (size * lifetime) exceeds
    // the sum of its selected descendants' stabilities.
    let mut selected: Vec<usize> = Vec::new();
    #[allow(clippy::too_many_arguments)]
    fn select(
        r: usize,
        mcs: usize,
        max_level: f64,
        size: &[usize],
        birth: &[f64],
        death: &[f64],
        children: &[Vec<usize>],
        selected: &mut Vec<usize>,
    ) -> f64 {
        let kids: Vec<usize> = children[r].clone();
        let kids_stab: f64 = kids
            .iter()
            .map(|&c| select(c, mcs, max_level, size, birth, death, children, selected))
            .sum();
        if size[r] < mcs {
            return kids_stab;
        }
        let own = size[r] as f64 * (death[r] - birth[r]).max(0.0).max(max_level - birth[r]);
        if own >= kids_stab {
            selected.push(r);
            own
        } else {
            kids_stab
        }
    }
    select(
        final_root,
        mcs,
        max_level,
        &size,
        &birth,
        &death,
        &children,
        &mut selected,
    );
    let chosen: std::collections::HashSet<usize> = selected.into_iter().collect();

    let mut ids = std::collections::HashMap::new();
    let mut labels = Vec::with_capacity(n);
    for i in 0..n {
        let mut cur = i;
        let mut picked = None;
        loop {
            if chosen.contains(&cur) {
                picked = Some(cur);
                break;
            }
            let parent = up[cur];
            if parent == usize::MAX || parent == cur {
                break;
            }
            cur = parent;
        }
        match picked {
            Some(root) => {
                let next = ids.len() as i64;
                let id = *ids.entry(root).or_insert(next);
                labels.push(id);
            }
            None => labels.push(-1),
        }
    }
    Ok(Value::Tensor(Arc::new(TensorVal::from_i64(
        vec![n],
        labels,
    ))))
}

fn splitmix(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state = state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// UMAP (`std.ml.umap(x, n_components, n_neighbors?, seed?) -> Tensor[f64, N, n_components]`):
/// fuzzy simplicial set + deterministic SGD optimisation with attractive/repulsive forces.
fn umap(args: &[Value]) -> Result<Value, RuntimeError> {
    const NAME: &str = "std.ml.umap";
    if !(2..=4).contains(&args.len()) {
        return err(format!("{NAME}: expected 2 to 4 argument(s)"));
    }
    let (n, d, x) = matrix(args, NAME)?;
    let out_dim = want_i64(&args[1], NAME)? as usize;
    let k = args
        .get(2)
        .map_or(15usize, |v| want_i64(v, NAME).unwrap_or(15) as usize);
    let seed = args
        .get(3)
        .map_or(42u64, |v| want_i64(v, NAME).unwrap_or(42) as u64);
    if out_dim == 0 || out_dim > 16 {
        return err(format!("{NAME}: n_components must be between 1 and 16"));
    }
    if n == 0 {
        return Ok(Value::Tensor(Arc::new(TensorVal::from_f64(
            vec![0, out_dim],
            vec![],
        ))));
    }
    let k = k.clamp(2, n.saturating_sub(1).max(2));
    let dist = pairwise(n, d, &x, "cosine");
    // Fuzzy simplicial set: smooth kNN distance per point, symmetrized with probabilistic sum.
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    for i in 0..n {
        let mut nbrs: Vec<(usize, f64)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (j, dist[i * n + j]))
            .collect();
        nbrs.sort_by(|a, b| a.1.total_cmp(&b.1));
        nbrs.truncate(k);
        let rho = nbrs[0].1;
        let target = (k as f64).log2();
        let mut lo = 1e-6_f64;
        let mut hi = 1e6_f64;
        for _ in 0..64 {
            let mid = (lo * hi).sqrt();
            let sum: f64 = nbrs
                .iter()
                .map(|&(_, dd)| ((-(dd - rho) / mid).exp()).max(1e-12))
                .sum::<f64>();
            if sum > target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let sigma = (lo * hi).sqrt();
        for (j, dd) in nbrs {
            let w = ((-(dd - rho) / sigma).exp()).max(1e-12);
            edges.push((i, j, w));
        }
    }
    // Merge bidirectional edges with probabilistic sum and deduplicate.
    edges.sort_by_key(|&(i, j, _)| (i.min(j), i.max(j)));
    let mut fuzzy: Vec<(usize, usize, f64)> = Vec::new();
    for (i, j, w) in edges {
        if let Some(last) = fuzzy.last_mut()
            && last.0 == i.min(j)
            && last.1 == i.max(j)
        {
            last.2 += w - last.2 * w;
        } else {
            fuzzy.push((i.min(j), i.max(j), w));
        }
    }
    let mut rand = splitmix(seed);
    let mut emb = vec![0.0_f64; n * out_dim];
    for v in &mut emb {
        *v = (rand() as f64 / u64::MAX as f64) * 2.0 - 1.0;
    }
    let a = 1.0_f64;
    let b = 0.8_f64;
    let min_dist = 0.1_f64;
    let epochs = 200;
    for epoch in 0..epochs {
        let lr = (1.0 - epoch as f64 / epochs as f64).max(0.01);
        for &(i, j, w) in &fuzzy {
            let mut delta = vec![0.0_f64; out_dim];
            let mut dist_sq = 1e-12_f64;
            for c in 0..out_dim {
                let diff = emb[i * out_dim + c] - emb[j * out_dim + c];
                delta[c] = diff;
                dist_sq += diff * diff;
            }
            let prob = 1.0 / (1.0 + a * dist_sq.powf(b));
            let grad = w * prob * (2.0 * a * b * dist_sq.powf(b - 1.0));
            for c in 0..out_dim {
                let g = (grad * delta[c]).clamp(-2.0, 2.0) * lr;
                emb[i * out_dim + c] -= g;
                emb[j * out_dim + c] += g;
            }
            // Negative sample
            let neg = (rand() as usize) % n;
            if neg != i && neg != j {
                let mut nd = vec![0.0_f64; out_dim];
                let mut ndsq = 1e-12_f64;
                for c in 0..out_dim {
                    let diff = emb[i * out_dim + c] - emb[neg * out_dim + c];
                    nd[c] = diff;
                    ndsq += diff * diff;
                }
                let denom = (min_dist + ndsq).powf(b);
                let nprob = 1.0 / (1.0 + a * denom);
                let ngrad = -w * nprob * (2.0 * a * b * denom * (min_dist + ndsq).recip());
                for c in 0..out_dim {
                    let g = (ngrad * nd[c]).clamp(-2.0, 2.0) * lr;
                    emb[i * out_dim + c] -= g;
                    emb[neg * out_dim + c] += g;
                }
            }
        }
    }
    Ok(Value::Tensor(Arc::new(TensorVal::from_f64(
        vec![n, out_dim],
        emb,
    ))))
}

pub(crate) fn call(name: &str, args: &[Value]) -> Result<Value, RuntimeError> {
    match name.rsplit("::").next().unwrap_or(name) {
        "hdbscan" => hdbscan(args),
        "umap" => umap(args),
        other => err(format!("std.ml has no function `{other}`")),
    }
}

#[cfg(test)]
mod clustering_tests {
    use super::*;

    fn blobs() -> Vec<f64> {
        let mut x = Vec::new();
        for (cx, cy) in [(0.0, 0.0), (10.0, 10.0)] {
            for i in 0..20 {
                x.push(cx + (i % 5) as f64 * 0.05);
                x.push(cy + (i / 5) as f64 * 0.05);
            }
        }
        x
    }

    #[test]
    fn hdbscan_separates_two_blobs() {
        let args = [
            Value::Tensor(Arc::new(TensorVal::from_f64(vec![40, 2], blobs()))),
            Value::Int(10),
        ];
        let Value::Tensor(t) = hdbscan(&args).unwrap() else {
            panic!("expected Tensor")
        };
        let labels = t
            .array
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .unwrap()
            .values()
            .to_vec();
        assert_eq!(labels.len(), 40);
        assert_eq!(labels[0], labels[19]);
        assert_eq!(labels[20], labels[39]);
        assert_ne!(labels[0], labels[20]);
    }

    #[test]
    fn umap_reduces_dimension_deterministically() {
        let args = [
            Value::Tensor(Arc::new(TensorVal::from_f64(vec![40, 2], blobs()))),
            Value::Int(2),
            Value::Int(5),
        ];
        let Value::Tensor(t) = umap(&args).unwrap() else {
            panic!("expected Tensor")
        };
        assert_eq!(t.shape, vec![40, 2]);
        let v = t.to_f64_vec();
        assert!(v.iter().all(|x| x.is_finite()));
        let Value::Tensor(t2) = umap(&args).unwrap() else {
            panic!("expected Tensor")
        };
        assert_eq!(v, t2.to_f64_vec());
    }
}
