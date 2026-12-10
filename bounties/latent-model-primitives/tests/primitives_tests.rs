use latent_model_primitives::{
    batched_stochastic_rollout, mse_loss_and_grad, ActionConditionedTransition, LinearLayer,
};

#[test]
fn test_linear_forward_and_sgd_parity() {
    let mut layer = LinearLayer::new(2, 2, vec![1.0, 2.0, -1.0, 0.5], vec![0.5, -0.5]);
    let x = vec![2.0, 1.0];
    let y = layer.forward(&x);
    assert!((y[0] - 4.5).abs() < 1e-12);
    assert!((y[1] - (-2.0)).abs() < 1e-12);

    let target = vec![4.0, -1.0];
    let (loss_before, dy) = mse_loss_and_grad(&y, &target);
    layer.sgd_step(&x, &dy, 0.1);
    let y_after = layer.forward(&x);
    let (loss_after, _) = mse_loss_and_grad(&y_after, &target);
    assert!(loss_after < loss_before);
}

#[test]
fn test_batched_stochastic_rollout_reproducibility() {
    let model = ActionConditionedTransition {
        state_proj: LinearLayer::new(2, 2, vec![0.5, 0.1, -0.1, 0.5], vec![0.0, 0.0]),
        action_proj: LinearLayer::new(2, 2, vec![0.3, 0.0, 0.0, 0.3], vec![0.0, 0.0]),
        noise_std: 0.05,
    };

    let init = vec![vec![0.1, -0.2], vec![0.4, 0.3]];
    let actions = vec![
        vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        vec![vec![0.5, 0.5], vec![-0.5, 0.5]],
    ];

    let r1 = batched_stochastic_rollout(&model, &init, &actions, 42);
    let r2 = batched_stochastic_rollout(&model, &init, &actions, 42);
    assert_eq!(r1.final_states.len(), 2);
    assert_eq!(r1.final_states, r2.final_states);
    println!(
        "Batched rollout (batch=2, horizon=2) completed in {} ns",
        r1.elapsed_ns
    );
}
