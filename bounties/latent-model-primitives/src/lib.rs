//! Native Rust latent-model inference and training primitives.

use std::time::Instant;

/// Deterministic xorshift64* PRNG for reproducible stochastic rollouts.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Standard normal sample via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Row-major dense linear layer: y = x * W^T + b.
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Shape: [out_dim * in_dim]
    pub weights: Vec<f64>,
    /// Shape: [out_dim]
    pub bias: Vec<f64>,
}

impl LinearLayer {
    pub fn new(in_dim: usize, out_dim: usize, weights: Vec<f64>, bias: Vec<f64>) -> Self {
        assert_eq!(weights.len(), out_dim * in_dim);
        assert_eq!(bias.len(), out_dim);
        Self {
            in_dim,
            out_dim,
            weights,
            bias,
        }
    }

    /// Forward pass for a single vector x of length `in_dim`.
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.in_dim);
        let mut y = self.bias.clone();
        for o in 0..self.out_dim {
            let row = &self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = y[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
        y
    }

    /// Batched forward pass: `batch` has shape [batch_size][in_dim].
    pub fn forward_batch(&self, batch: &[Vec<f64>]) -> Vec<Vec<f64>> {
        batch.iter().map(|x| self.forward(x)).collect()
    }

    /// Outer-product SGD update: W -= lr * (dy * x^T), b -= lr * dy.
    pub fn sgd_step(&mut self, x: &[f64], dy: &[f64], lr: f64) {
        assert_eq!(x.len(), self.in_dim);
        assert_eq!(dy.len(), self.out_dim);
        for o in 0..self.out_dim {
            let grad_b = dy[o];
            self.bias[o] -= lr * grad_b;
            let row = &mut self.weights[o * self.in_dim..(o + 1) * self.in_dim];
            for i in 0..self.in_dim {
                row[i] -= lr * grad_b * x[i];
            }
        }
    }
}

/// Action-conditioned latent transition:
/// z_{t+1} = tanh(W_z * z_t + W_a * a_t + b) + std * eps
#[derive(Debug, Clone)]
pub struct ActionConditionedTransition {
    pub state_proj: LinearLayer,
    pub action_proj: LinearLayer,
    pub noise_std: f64,
}

impl ActionConditionedTransition {
    pub fn step_deterministic(&self, z: &[f64], action: &[f64]) -> Vec<f64> {
        let hz = self.state_proj.forward(z);
        let ha = self.action_proj.forward(action);
        hz.iter()
            .zip(ha.iter())
            .map(|(&a, &b)| (a + b).tanh())
            .collect()
    }

    pub fn step_stochastic(&self, z: &[f64], action: &[f64], rng: &mut Rng64) -> Vec<f64> {
        let mut next = self.step_deterministic(z, action);
        if self.noise_std > 0.0 {
            for v in &mut next {
                *v += self.noise_std * rng.next_normal();
            }
        }
        next
    }
}

#[derive(Debug, Clone)]
pub struct RolloutBenchmark {
    pub final_states: Vec<Vec<f64>>,
    pub elapsed_ns: u128,
}

/// Execute batched stochastic rollouts over `horizon` steps.
pub fn batched_stochastic_rollout(
    model: &ActionConditionedTransition,
    init_states: &[Vec<f64>],
    actions_per_step: &[Vec<Vec<f64>>],
    seed: u64,
) -> RolloutBenchmark {
    let start = Instant::now();
    let mut rng = Rng64::new(seed);
    let mut states = init_states.to_vec();

    for step_actions in actions_per_step {
        assert_eq!(step_actions.len(), states.len());
        for (i, state) in states.iter_mut().enumerate() {
            *state = model.step_stochastic(state, &step_actions[i], &mut rng);
        }
    }

    RolloutBenchmark {
        final_states: states,
        elapsed_ns: start.elapsed().as_nanos(),
    }
}

/// Mean-squared error loss and gradient w.r.t. prediction.
pub fn mse_loss_and_grad(pred: &[f64], target: &[f64]) -> (f64, Vec<f64>) {
    assert_eq!(pred.len(), target.len());
    let n = pred.len() as f64;
    let mut loss = 0.0;
    let mut grad = Vec::with_capacity(pred.len());
    for (&p, &t) in pred.iter().zip(target.iter()) {
        let diff = p - t;
        loss += diff * diff;
        grad.push(2.0 * diff / n);
    }
    (loss / n, grad)
}
