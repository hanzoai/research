# Action-Conditioned Latent World Model Benchmark (`hanzoai/research#4`)

Reproducible Rust benchmark comparing:
- `PersistencePredictor`
- `LinearDynamicsPredictor`
- `JepaLatentPredictor`

Evaluates 1/5/20-step rollout MSE, no-op controls, OOD shifts, and missing-observation rollouts.

```bash
cd bounties/latent-world-model-benchmark
cargo test -- --nocapture
```
