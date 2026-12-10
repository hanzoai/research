use active_inference_benchmark::{
    bayesian_update, compute_step_efe, plan_bounded_beam, plan_exact, plan_greedy,
    CategoricalPomdp, PlannerError,
};

fn build_epistemic_pomdp() -> CategoricalPomdp {
    // 2 hidden states: S0 (reward left), S1 (reward right)
    // 3 observations: O0 (cue left), O1 (cue right), O2 (ambiguous/no-cue)
    // 3 actions:
    //   A0 = stay/observe cue (high info gain, low ambiguity)
    //   A1 = go left (prefers S0)
    //   A2 = go right (prefers S1)
    let a_matrix = vec![
        vec![0.9, 0.1], // O0
        vec![0.1, 0.9], // O1
        vec![0.0, 0.0], // O2
    ];

    let b_stay = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let b_left = vec![vec![0.8, 0.2], vec![0.2, 0.8]];
    let b_right = vec![vec![0.2, 0.8], vec![0.8, 0.2]];

    CategoricalPomdp {
        num_states: 2,
        num_obs: 3,
        num_actions: 3,
        a_matrix,
        b_tensor: vec![b_stay, b_left, b_right],
        c_prefs: vec![0.85, 0.10, 0.05],
    }
}

#[test]
fn test_bayesian_update_parity() {
    let pomdp = build_epistemic_pomdp();
    let prior = vec![0.5, 0.5];
    let post = bayesian_update(&prior, &pomdp.a_matrix, 0);
    assert!((post[0] - 0.9).abs() < 1e-12);
    assert!((post[1] - 0.1).abs() < 1e-12);
}

#[test]
fn test_efe_decomposition_identity() {
    let pomdp = build_epistemic_pomdp();
    for &qs0 in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        let q_s = vec![qs0, 1.0 - qs0];
        let efe = compute_step_efe(&q_s, &pomdp.a_matrix, &pomdp.c_prefs);
        let diff = (efe.total_risk_ambiguity() - efe.total_extrinsic_epistemic()).abs();
        assert!(
            diff < 1e-12,
            "Risk+Ambiguity ({}) != Extrinsic-InfoGain ({})",
            efe.total_risk_ambiguity(),
            efe.total_extrinsic_epistemic()
        );
    }
}

#[test]
fn test_all_masked_refusal() {
    let pomdp = build_epistemic_pomdp();
    let belief = vec![0.5, 0.5];
    let mask = vec![false, false, false];
    assert_eq!(
        plan_exact(&pomdp, &belief, &mask, 2).unwrap_err(),
        PlannerError::AllActionsMasked
    );
    assert_eq!(
        plan_bounded_beam(&pomdp, &belief, &mask, 2, 2).unwrap_err(),
        PlannerError::AllActionsMasked
    );
    assert_eq!(
        plan_greedy(&pomdp, &belief, &mask, 2).unwrap_err(),
        PlannerError::AllActionsMasked
    );
}

#[test]
fn test_exact_vs_beam_vs_greedy_regret_and_latency() {
    let pomdp = build_epistemic_pomdp();
    let belief = vec![0.5, 0.5];
    let mask = vec![true, true, true];
    let horizon = 3;

    let exact = plan_exact(&pomdp, &belief, &mask, horizon).unwrap();
    let beam = plan_bounded_beam(&pomdp, &belief, &mask, horizon, 3).unwrap();
    let greedy = plan_greedy(&pomdp, &belief, &mask, horizon).unwrap();

    let beam_regret = beam.efe - exact.efe;
    let greedy_regret = greedy.efe - exact.efe;

    assert!(beam_regret >= -1e-12);
    assert!(greedy_regret >= -1e-12);
    assert!(beam_regret <= greedy_regret + 1e-12);

    println!(
        "Exact: {:?} (EFE={:.6}, {} ns) | Beam: {:?} (regret={:.6}, {} ns) | Greedy: {:?} (regret={:.6}, {} ns)",
        exact.policy, exact.efe, exact.latency_ns,
        beam.policy, beam_regret, beam.latency_ns,
        greedy.policy, greedy_regret, greedy.latency_ns
    );
}
