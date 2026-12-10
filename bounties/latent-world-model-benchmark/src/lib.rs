//! Action-conditioned latent world model benchmark.
//! Compares Persistence, Linear Dynamics, and JEPA-style latent prediction
//! across 1/5/20-step horizons, no-op/intervention controls, OOD, and missing-obs tests.

#[derive(Debug, Clone)]
pub struct Trajectory {
    pub states: Vec<[f64; 2]>,
    pub actions: Vec<[f64; 2]>,
}

/// Generate deterministic synthetic 2D trajectories:
/// s_{t+1} = 0.85 * s_t + 0.35 * a_t + ood_shift
pub fn generate_trajectory(steps: usize, init: [f64; 2], action_scale: f64, ood_shift: f64) -> Trajectory {
    let mut states = Vec::with_capacity(steps + 1);
    let mut actions = Vec::with_capacity(steps);
    let mut s = init;
    states.push(s);

    for t in 0..steps {
        let a = [
            action_scale * ((t as f64) * 0.3).sin(),
            action_scale * ((t as f64) * 0.2).cos(),
        ];
        actions.push(a);
        s = [
            0.85 * s[0] + 0.35 * a[0] + ood_shift,
            0.85 * s[1] + 0.35 * a[1] + ood_shift,
        ];
        states.push(s);
    }

    Trajectory { states, actions }
}

pub trait Predictor {
    fn name(&self) -> &'static str;
    fn step(&self, state: [f64; 2], action: [f64; 2]) -> [f64; 2];
}

pub struct PersistencePredictor;
impl Predictor for PersistencePredictor {
    fn name(&self) -> &'static str {
        "persistence"
    }
    fn step(&self, state: [f64; 2], _action: [f64; 2]) -> [f64; 2] {
        state
    }
}

pub struct LinearDynamicsPredictor {
    pub alpha: f64,
    pub beta: f64,
}
impl Predictor for LinearDynamicsPredictor {
    fn name(&self) -> &'static str {
        "linear_dynamics"
    }
    fn step(&self, state: [f64; 2], action: [f64; 2]) -> [f64; 2] {
        [
            self.alpha * state[0] + self.beta * action[0],
            self.alpha * state[1] + self.beta * action[1],
        ]
    }
}

/// JEPA-style latent predictor: encodes state into 2D latent, predicts next latent, decodes.
pub struct JepaLatentPredictor {
    pub enc_scale: f64,
    pub alpha: f64,
    pub beta: f64,
}
impl Predictor for JepaLatentPredictor {
    fn name(&self) -> &'static str {
        "jepa_latent"
    }
    fn step(&self, state: [f64; 2], action: [f64; 2]) -> [f64; 2] {
        let z = [state[0] * self.enc_scale, state[1] * self.enc_scale];
        let z_next = [
            self.alpha * z[0] + self.beta * self.enc_scale * action[0],
            self.alpha * z[1] + self.beta * self.enc_scale * action[1],
        ];
        [z_next[0] / self.enc_scale, z_next[1] / self.enc_scale]
    }
}

/// Evaluate k-step rollout MSE on a trajectory.
pub fn eval_horizon_mse(pred: &dyn Predictor, traj: &Trajectory, horizon: usize) -> f64 {
    let mut se_sum = 0.0;
    let mut count = 0usize;

    for start in 0..=(traj.actions.len().saturating_sub(horizon)) {
        let mut s_hat = traj.states[start];
        for h in 0..horizon {
            s_hat = pred.step(s_hat, traj.actions[start + h]);
        }
        let target = traj.states[start + horizon];
        let dx = s_hat[0] - target[0];
        let dy = s_hat[1] - target[1];
        se_sum += 0.5 * (dx * dx + dy * dy);
        count += 1;
    }

    if count == 0 {
        0.0
    } else {
        se_sum / count as f64
    }
}
