# Active Inference & Epistemic Planning Benchmark (`hanzoai/research#5`)

Self-contained Rust reference implementation, tests, and benchmarks for:
- Exact categorical Bayesian belief updates: $q(s \mid o) \propto P(o \mid s) q(s)$
- Expected Free Energy (EFE) decomposition:
  $$G(\pi) = \underbrace{D_{\mathrm{KL}}(q(o \mid \pi) \,\|\, p_{\mathrm{pref}}(o))}_{\text{Risk}} + \underbrace{\mathbb{E}_{q(s \mid \pi)}[H(P(o \mid s))]}_{\text{Ambiguity}} = \underbrace{-\mathbb{E}_{q(o \mid \pi)}[\ln p_{\mathrm{pref}}(o)]}_{\text{Extrinsic Cost}} - \underbrace{I(S; O \mid \pi)}_{\text{Info Gain}}$$
- Planners compared under identical inputs and hard action masks:
  - `plan_exact`: full policy enumeration
  - `plan_bounded_beam`: bounded beam-search approximate planner
  - `plan_greedy`: 1-step greedy baseline
  - All-masked refusal (`PlannerError::AllActionsMasked`)

## Reproducing Results

```bash
cd bounties/active-inference-benchmark
cargo test -- --nocapture
```
