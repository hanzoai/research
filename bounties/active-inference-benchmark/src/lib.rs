//! Categorical belief updates and Expected Free Energy (EFE) planning
//! reference implementation for simulation-only benchmarking.

use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerError {
    AllActionsMasked,
    InvalidModel(&'static str),
}

/// Categorical POMDP specification for discrete-time, discrete-state planning.
#[derive(Debug, Clone)]
pub struct CategoricalPomdp {
    pub num_states: usize,
    pub num_obs: usize,
    pub num_actions: usize,
    /// Observation likelihood A[o][s] = P(o | s), columns sum to 1.
    pub a_matrix: Vec<Vec<f64>>,
    /// Transition tensor B[a][s_next][s] = P(s_next | s, a), columns sum to 1.
    pub b_tensor: Vec<Vec<Vec<f64>>>,
    /// Log-preference vector C[o] = ln P_pref(o) (or normalized preference probs).
    pub c_prefs: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct EfeBreakdown {
    pub risk: f64,
    pub ambiguity: f64,
    pub extrinsic_cost: f64,
    pub info_gain: f64,
}

impl EfeBreakdown {
    pub fn total_risk_ambiguity(&self) -> f64 {
        self.risk + self.ambiguity
    }

    pub fn total_extrinsic_epistemic(&self) -> f64 {
        self.extrinsic_cost - self.info_gain
    }
}

#[derive(Debug, Clone)]
pub struct PlanResult {
    pub policy: Vec<usize>,
    pub efe: f64,
    pub latency_ns: u128,
}

fn safe_ln(x: f64) -> f64 {
    if x <= 1e-15 {
        -34.538776394910684 // ln(1e-15)
    } else {
        x.ln()
    }
}

pub fn normalize(v: &[f64]) -> Vec<f64> {
    let sum: f64 = v.iter().sum();
    if sum <= 0.0 {
        vec![1.0 / v.len() as f64; v.len()]
    } else {
        v.iter().map(|&x| x / sum).collect()
    }
}

/// Exact categorical Bayesian belief update: q(s | o) \propto P(o | s) * q(s).
pub fn bayesian_update(prior: &[f64], a_matrix: &[Vec<f64>], obs: usize) -> Vec<f64> {
    let unnorm: Vec<f64> = prior
        .iter()
        .enumerate()
        .map(|(s, &p)| p * a_matrix[obs][s])
        .collect();
    normalize(&unnorm)
}

/// Predict next state distribution: q(s' | a) = B[a] * q(s).
pub fn predict_state(belief: &[f64], b_action: &[Vec<f64>]) -> Vec<f64> {
    let n = belief.len();
    let mut next = vec![0.0; n];
    for s_next in 0..n {
        let mut acc = 0.0;
        for s in 0..n {
            acc += b_action[s_next][s] * belief[s];
        }
        next[s_next] = acc;
    }
    normalize(&next)
}

/// Predict observation distribution: q(o | s) = A * q(s).
pub fn predict_obs(belief: &[f64], a_matrix: &[Vec<f64>]) -> Vec<f64> {
    let num_obs = a_matrix.len();
    let mut qo = vec![0.0; num_obs];
    for o in 0..num_obs {
        let mut acc = 0.0;
        for (s, &qs) in belief.iter().enumerate() {
            acc += a_matrix[o][s] * qs;
        }
        qo[o] = acc;
    }
    normalize(&qo)
}

/// Compute Expected Free Energy decomposition for a single predicted state belief q(s).
/// Identity: Risk + Ambiguity == Extrinsic Cost - Information Gain.
pub fn compute_step_efe(q_s: &[f64], a_matrix: &[Vec<f64>], p_pref: &[f64]) -> EfeBreakdown {
    let q_o = predict_obs(q_s, a_matrix);
    let p_pref_norm = normalize(p_pref);

    // Risk: D_KL(q(o) || p_pref(o))
    let mut risk = 0.0;
    // Extrinsic cost: -E_q(o)[ln p_pref(o)]
    let mut extrinsic_cost = 0.0;
    // Entropy H(q(o))
    let mut h_qo = 0.0;

    for o in 0..q_o.len() {
        let qo = q_o[o];
        if qo > 1e-15 {
            risk += qo * (safe_ln(qo) - safe_ln(p_pref_norm[o]));
            extrinsic_cost -= qo * safe_ln(p_pref_norm[o]);
            h_qo -= qo * safe_ln(qo);
        }
    }

    // Ambiguity: E_q(s)[H(P(o | s))]
    let mut ambiguity = 0.0;
    for (s, &qs) in q_s.iter().enumerate() {
        if qs > 1e-15 {
            let mut h_o_given_s = 0.0;
            for o in 0..a_matrix.len() {
                let p_os = a_matrix[o][s];
                if p_os > 1e-15 {
                    h_o_given_s -= p_os * safe_ln(p_os);
                }
            }
            ambiguity += qs * h_o_given_s;
        }
    }

    // Information gain: I(S; O) = H(q(o)) - E_q(s)[H(P(o | s))]
    let info_gain = h_qo - ambiguity;

    EfeBreakdown {
        risk,
        ambiguity,
        extrinsic_cost,
        info_gain,
    }
}

/// Evaluate total EFE of a policy (sequence of actions) from an initial belief.
pub fn evaluate_policy_efe(pomdp: &CategoricalPomdp, belief: &[f64], policy: &[usize]) -> f64 {
    let mut q_s = belief.to_vec();
    let mut total_efe = 0.0;
    for &action in policy {
        q_s = predict_state(&q_s, &pomdp.b_tensor[action]);
        let step = compute_step_efe(&q_s, &pomdp.a_matrix, &pomdp.c_prefs);
        total_efe += step.total_risk_ambiguity();
    }
    total_efe
}

fn unmasked_actions(mask: &[bool]) -> Result<Vec<usize>, PlannerError> {
    let valid: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &allowed)| if allowed { Some(i) } else { None })
        .collect();
    if valid.is_empty() {
        Err(PlannerError::AllActionsMasked)
    } else {
        Ok(valid)
    }
}

/// Exact enumerated planner over all unmasked policies of length `horizon`.
pub fn plan_exact(
    pomdp: &CategoricalPomdp,
    belief: &[f64],
    action_mask: &[bool],
    horizon: usize,
) -> Result<PlanResult, PlannerError> {
    let start = Instant::now();
    let valid = unmasked_actions(action_mask)?;

    let mut best_policy = Vec::new();
    let mut best_efe = f64::INFINITY;

    let mut current = Vec::with_capacity(horizon);
    fn dfs(
        pomdp: &CategoricalPomdp,
        belief: &[f64],
        valid: &[usize],
        horizon: usize,
        current: &mut Vec<usize>,
        best_policy: &mut Vec<usize>,
        best_efe: &mut f64,
    ) {
        if current.len() == horizon {
            let efe = evaluate_policy_efe(pomdp, belief, current);
            if efe < *best_efe {
                *best_efe = efe;
                *best_policy = current.clone();
            }
            return;
        }
        for &a in valid {
            current.push(a);
            dfs(pomdp, belief, valid, horizon, current, best_policy, best_efe);
            current.pop();
        }
    }

    dfs(
        pomdp,
        belief,
        &valid,
        horizon,
        &mut current,
        &mut best_policy,
        &mut best_efe,
    );

    Ok(PlanResult {
        policy: best_policy,
        efe: best_efe,
        latency_ns: start.elapsed().as_nanos(),
    })
}

/// Bounded beam-search approximate planner keeping top `beam_width` partial policies per step.
pub fn plan_bounded_beam(
    pomdp: &CategoricalPomdp,
    belief: &[f64],
    action_mask: &[bool],
    horizon: usize,
    beam_width: usize,
) -> Result<PlanResult, PlannerError> {
    let start = Instant::now();
    let valid = unmasked_actions(action_mask)?;

    let mut beam: Vec<(Vec<usize>, Vec<f64>, f64)> = vec![(Vec::new(), belief.to_vec(), 0.0)];

    for _ in 0..horizon {
        let mut candidates = Vec::new();
        for (pol, q_s, acc_efe) in &beam {
            for &a in &valid {
                let next_q = predict_state(q_s, &pomdp.b_tensor[a]);
                let step_efe = compute_step_efe(&next_q, &pomdp.a_matrix, &pomdp.c_prefs)
                    .total_risk_ambiguity();
                let mut next_pol = pol.clone();
                next_pol.push(a);
                candidates.push((next_pol, next_q, acc_efe + step_efe));
            }
        }
        candidates.sort_by(|x, y| x.2.partial_cmp(&y.2).unwrap());
        candidates.truncate(beam_width.max(1));
        beam = candidates;
    }

    let (policy, _, efe) = beam.into_iter().next().unwrap();
    Ok(PlanResult {
        policy,
        efe,
        latency_ns: start.elapsed().as_nanos(),
    })
}

/// 1-step greedy baseline: picks the best immediate action at each step of the horizon.
pub fn plan_greedy(
    pomdp: &CategoricalPomdp,
    belief: &[f64],
    action_mask: &[bool],
    horizon: usize,
) -> Result<PlanResult, PlannerError> {
    let start = Instant::now();
    let valid = unmasked_actions(action_mask)?;

    let mut q_s = belief.to_vec();
    let mut policy = Vec::with_capacity(horizon);
    let mut total_efe = 0.0;

    for _ in 0..horizon {
        let mut best_a = valid[0];
        let mut best_step = f64::INFINITY;
        let mut best_q = q_s.clone();

        for &a in &valid {
            let next_q = predict_state(&q_s, &pomdp.b_tensor[a]);
            let step_efe = compute_step_efe(&next_q, &pomdp.a_matrix, &pomdp.c_prefs)
                .total_risk_ambiguity();
            if step_efe < best_step {
                best_step = step_efe;
                best_a = a;
                best_q = next_q;
            }
        }
        policy.push(best_a);
        total_efe += best_step;
        q_s = best_q;
    }

    Ok(PlanResult {
        policy,
        efe: total_efe,
        latency_ns: start.elapsed().as_nanos(),
    })
}
