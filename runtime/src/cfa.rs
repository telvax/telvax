//! `std.ml.cfa_loadings`: Análise Fatorial Confirmatória (AFC/SEM) por máxima verossimilhança,
//! compatível com `semopy.Model("f =~ x1 + x2 + ...").fit(df)` usado em
//! `ad012-indice-rev/codigo/dataproc/prep/modelo_relevancia.py:224` (#709).
//!
//! Identificação: primeiro carregamento de cada fator fixo em 1.0, variâncias residuais
//! e matriz de covariâncias dos fatores livres (Cholesky). Minimiza
//! `N * (log det Σ + tr(S Σ⁻¹))` com BFGS + backtracking sobre a matriz de covariância
//! empírica `S = Xᵀ X / N`.

use crate::value::Value;

fn err(msg: impl Into<String>) -> crate::RuntimeError {
    crate::RuntimeError::new(msg)
}

fn want_str(v: &Value) -> Result<String, crate::RuntimeError> {
    match v {
        Value::Str(s) => Ok(s.to_string()),
        other => Err(err(format!("expected Text, found {}", other.type_name()))),
    }
}

/// Inverte uma matriz simétrica positiva definida `a` (n×n) via Gauss-Jordan; devolve `(inv, logdet)`.
#[allow(clippy::needless_range_loop)]
fn inv_spd(a: &[Vec<f64>]) -> Option<(Vec<Vec<f64>>, f64)> {
    let n = a.len();
    let mut m = vec![vec![0.0_f64; 2 * n]; n];
    for i in 0..n {
        for j in 0..n {
            m[i][j] = a[i][j];
        }
        m[i][n + i] = 1.0;
    }
    let mut logdet = 0.0;
    for col in 0..n {
        let mut piv = col;
        for r in col + 1..n {
            if m[r][col].abs() > m[piv][col].abs() {
                piv = r;
            }
        }
        if m[piv][col] <= 1e-12 {
            return None;
        }
        if piv != col {
            m.swap(col, piv);
        }
        let d = m[col][col];
        logdet += d.ln();
        for j in 0..2 * n {
            m[col][j] /= d;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = m[r][col];
            if f != 0.0 {
                for j in 0..2 * n {
                    m[r][j] -= f * m[col][j];
                }
            }
        }
    }
    let inv = m.iter().map(|row| row[n..].to_vec()).collect();
    Some((inv, logdet))
}

struct Spec {
    factor_names: Vec<String>,
    /// Para cada fator: índices (0..D) das variáveis no modelo, o primeiro é o marcador (λ=1).
    loadings: Vec<Vec<usize>>,
}

fn parse_spec(spec: &str, names: &[String]) -> Result<Spec, crate::RuntimeError> {
    let mut factor_names = Vec::new();
    let mut loadings = Vec::new();
    for line in spec.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((factor, rhs)) = line.split_once("=~") else {
            return Err(err(format!(
                "std.ml.cfa_loadings: invalid spec line `{line}`"
            )));
        };
        let factor = factor.trim().to_string();
        let vars: Vec<usize> = rhs
            .split('+')
            .map(|v| {
                let v = v.trim();
                names
                    .iter()
                    .position(|n| n == v)
                    .ok_or_else(|| err(format!("std.ml.cfa_loadings: unknown variable `{v}`")))
            })
            .collect::<Result<_, _>>()?;
        if vars.len() < 2 {
            return Err(err(
                "std.ml.cfa_loadings: each factor needs at least 2 variables",
            ));
        }
        factor_names.push(factor);
        loadings.push(vars);
    }
    if factor_names.is_empty() {
        return Err(err("std.ml.cfa_loadings: empty spec"));
    }
    Ok(Spec {
        factor_names,
        loadings,
    })
}

/// Empacota/desempacota os parâmetros livres em um vetor plano.
struct Model<'a> {
    s: Vec<Vec<f64>>, // covariância empírica D×D
    d: usize,
    spec: &'a Spec,
    free_l: Vec<(usize, usize)>, // (linha variável, coluna fator)
    f: usize,
}

impl Model<'_> {
    #[allow(clippy::needless_range_loop)]
    fn unpack(&self, p: &[f64]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
        let mut lambda = vec![vec![0.0_f64; self.f]; self.d];
        for (k, vars) in self.spec.loadings.iter().enumerate() {
            lambda[vars[0]][k] = 1.0;
        }
        for (i, &(row, col)) in self.free_l.iter().enumerate() {
            lambda[row][col] = p[i];
        }
        let off = self.free_l.len();
        let psi: Vec<f64> = p[off..off + self.d].iter().map(|x| _softplus(*x)).collect();
        let mut chol = vec![vec![0.0_f64; self.f]; self.f];
        let mut q = off + self.d;
        for i in 0..self.f {
            for j in 0..=i {
                let v = p[q];
                q += 1;
                chol[i][j] = if i == j { _softplus(v) } else { v };
            }
        }
        (lambda, psi, chol)
    }

    #[allow(clippy::needless_range_loop)]
    fn objective(&self, p: &[f64]) -> f64 {
        let (lambda, psi, chol) = self.unpack(p);
        let mut phi = vec![vec![0.0_f64; self.f]; self.f];
        for i in 0..self.f {
            for j in 0..self.f {
                for k in 0..=i.min(j) {
                    phi[i][j] += chol[i][k] * chol[j][k];
                }
            }
        }
        let mut sigma = vec![vec![0.0_f64; self.d]; self.d];
        for i in 0..self.d {
            for j in 0..self.d {
                let mut v = if i == j { psi[i] } else { 0.0 };
                for a in 0..self.f {
                    for b in 0..self.f {
                        v += lambda[i][a] * phi[a][b] * lambda[j][b];
                    }
                }
                sigma[i][j] = v;
            }
        }
        let Some((inv, logdet)) = inv_spd(&sigma) else {
            return 1e12;
        };
        let mut tr = 0.0_f64;
        for i in 0..self.d {
            for j in 0..self.d {
                let mut prod = 0.0_f64;
                for k in 0..self.d {
                    prod += self.s[i][k] * inv[k][j];
                }
                if i == j {
                    tr += prod;
                }
            }
        }
        logdet + tr
    }
}

fn _softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        (-x).exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[allow(clippy::needless_range_loop)]
fn bfgs(model: &Model<'_>, p0: &[f64], iters: usize) -> Vec<f64> {
    let n = p0.len();
    let mut p = p0.to_vec();
    let mut f = model.objective(&p);
    let mut h = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        h[i][i] = 1.0;
    }
    for _ in 0..iters {
        let mut g = vec![0.0_f64; n];
        let eps = 1e-7;
        for i in 0..n {
            let mut plus = p.clone();
            plus[i] += eps;
            let mut minus = p.clone();
            minus[i] -= eps;
            g[i] = (model.objective(&plus) - model.objective(&minus)) / (2.0 * eps);
        }
        let gnorm = g.iter().map(|x| x * x).sum::<f64>().sqrt();
        if gnorm < 1e-9 {
            break;
        }
        let mut dir = vec![0.0_f64; n];
        for i in 0..n {
            for j in 0..n {
                dir[i] -= h[i][j] * g[j];
            }
        }
        if dir.iter().map(|x| x * x).sum::<f64>().sqrt() < 1e-10 {
            break;
        }
        // Backtracking Armijo
        let mut step = 1.0_f64;
        let mut improved = false;
        for _ in 0..50 {
            let cand: Vec<f64> = p.iter().zip(&dir).map(|(a, d)| a + step * d).collect();
            let fc = model.objective(&cand);
            if fc < f - 1e-4 * step * g.iter().zip(&dir).map(|(a, d)| a * d).sum::<f64>() {
                let p_old = p.clone();
                let g_old = g.clone();
                p = cand;
                let f_new = fc;
                let s: Vec<f64> = p.iter().zip(&p_old).map(|(a, b)| a - b).collect();
                let y: Vec<f64> = g.iter().zip(&g_old).map(|(a, b)| a - b).collect();
                let ys: f64 = y.iter().zip(&s).map(|(a, b)| a * b).sum();
                if ys > 1e-12 {
                    let mut hy = vec![0.0_f64; n];
                    for i in 0..n {
                        for j in 0..n {
                            hy[i] += h[i][j] * y[j];
                        }
                    }
                    let yhy: f64 = y.iter().zip(&hy).map(|(a, b)| a * b).sum();
                    let c1 = 1.0 + yhy / ys;
                    let c2 = 1.0 / ys;
                    for i in 0..n {
                        for j in 0..n {
                            h[i][j] = c1 * h[i][j] - c2 * (s[i] * hy[j] + hy[i] * s[j])
                                + (c2 * c2 * (yhy + ys)) * s[i] * s[j];
                        }
                    }
                }
                f = f_new;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }
    p
}

#[allow(clippy::if_same_then_else)]
#[allow(clippy::same_item_push)]
pub(crate) fn call(args: &[Value]) -> Result<Value, crate::RuntimeError> {
    if args.len() != 3 {
        return Err(err("std.ml.cfa_loadings takes x, names and spec"));
    }
    let Value::Tensor(x) = &args[0] else {
        return Err(err("std.ml.cfa_loadings: x must be a Tensor"));
    };
    let Value::Vec(names) = &args[1] else {
        return Err(err("std.ml.cfa_loadings: names must be a List[Text]"));
    };
    let names: Vec<String> = names
        .snapshot()
        .iter()
        .map(want_str)
        .collect::<Result<_, _>>()?;
    let spec = parse_spec(&want_str(&args[2])?, &names)?;
    if x.shape.len() != 2 || x.shape[1] != names.len() {
        return Err(err("std.ml.cfa_loadings: x must be [N, D] matching names"));
    }
    let (n, d) = (x.shape[0], x.shape[1]);
    let data = x.to_f64_vec();
    let mut means = vec![0.0_f64; d];
    for row in data.chunks_exact(d) {
        for (j, &v) in row.iter().enumerate() {
            means[j] += v;
        }
    }
    for m in &mut means {
        *m /= n.max(1) as f64;
    }
    let mut s = vec![vec![0.0_f64; d]; d];
    for row in data.chunks_exact(d) {
        for i in 0..d {
            for j in 0..=i {
                s[i][j] += (row[i] - means[i]) * (row[j] - means[j]);
            }
        }
    }
    let inv_n = 1.0 / n.max(1) as f64;
    for i in 0..d {
        for j in 0..=i {
            s[i][j] *= inv_n;
            s[j][i] = s[i][j];
        }
    }
    let f = spec.factor_names.len();
    let mut free_l = Vec::new();
    for (k, vars) in spec.loadings.iter().enumerate() {
        for &row in &vars[1..] {
            free_l.push((row, k));
        }
    }
    let model = Model {
        s,
        d,
        spec: &spec,
        free_l,
        f,
    };
    let mut p0 = Vec::new();
    for _ in &model.free_l {
        p0.push(0.5);
    }
    for _ in 0..d {
        p0.push(0.0); // softplus(0) = 0.693 variância residual inicial
    }
    for i in 0..f {
        for j in 0..=i {
            p0.push(if i == j { 0.0 } else { 0.0 });
        }
    }
    let fitted = bfgs(&model, &p0, 400);
    let (lambda, _, _) = model.unpack(&fitted);
    let mut flat = Vec::with_capacity(d * f);
    for row in &lambda {
        flat.extend_from_slice(row);
    }
    Ok(Value::Tuple(std::sync::Arc::new(vec![
        Value::Tensor(std::sync::Arc::new(crate::value::TensorVal::from_f64(
            vec![d, f],
            flat,
        ))),
        Value::vec(
            spec.factor_names
                .iter()
                .map(|n| Value::str(n.as_str()))
                .collect(),
        ),
    ])))
}
