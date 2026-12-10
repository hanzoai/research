# Native Rust Latent-Model Primitives (`hanzoai/research#8`)

Zero-dependency Rust primitives for small world models and adaptive learning experiments:
- `LinearLayer`: row-major dense projection, batched forward pass, and outer-product SGD step
- `ActionConditionedTransition`: `tanh(W_z z_t + W_a a_t + b) + std * eps`
- `batched_stochastic_rollout`: deterministic PRNG-seeded batched rollouts with latency measurement
- `mse_loss_and_grad`: numerical reference loss & gradient

## Reproducing Results

```bash
cd bounties/latent-model-primitives
cargo test -- --nocapture
```
