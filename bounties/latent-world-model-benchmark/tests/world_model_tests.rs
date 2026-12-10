use latent_world_model_benchmark::{
    eval_horizon_mse, generate_trajectory, JepaLatentPredictor, LinearDynamicsPredictor,
    PersistencePredictor, Predictor,
};

#[test]
fn test_1_5_20_step_forecasts_and_noop_control() {
    let id_traj = generate_trajectory(25, [1.0, -0.5], 0.4, 0.0);
    let noop_traj = generate_trajectory(25, [1.0, -0.5], 0.0, 0.0);

    let persist = PersistencePredictor;
    let linear = LinearDynamicsPredictor {
        alpha: 0.85,
        beta: 0.35,
    };
    let jepa = JepaLatentPredictor {
        enc_scale: 2.0,
        alpha: 0.85,
        beta: 0.35,
    };

    for &h in &[1usize, 5, 20] {
        let mse_p = eval_horizon_mse(&persist, &id_traj, h);
        let mse_l = eval_horizon_mse(&linear, &id_traj, h);
        let mse_j = eval_horizon_mse(&jepa, &id_traj, h);
        assert!(mse_l < mse_p, "Linear must beat persistence at h={}", h);
        assert!(mse_j < 1e-12, "JEPA latent must match exact dynamics at h={}", h);
        println!("h={:2} | persistence={:.6} | linear={:.6} | jepa={:.6}", h, mse_p, mse_l, mse_j);
    }

    // No-op control: linear/JEPA still beat persistence when actions=0
    assert!(eval_horizon_mse(&linear, &noop_traj, 5) < eval_horizon_mse(&persist, &noop_traj, 5));
}

#[test]
fn test_ood_and_missing_observation_robustness() {
    let ood_traj = generate_trajectory(25, [2.0, -2.0], 0.8, 0.05);
    let linear = LinearDynamicsPredictor {
        alpha: 0.85,
        beta: 0.35,
    };
    let persist = PersistencePredictor;

    let ood_mse_l = eval_horizon_mse(&linear, &ood_traj, 5);
    let ood_mse_p = eval_horizon_mse(&persist, &ood_traj, 5);
    assert!(ood_mse_l < ood_mse_p);

    // Missing observation fallback: carry forward predicted latent without observation correction
    let s0 = [1.0, 1.0];
    let s1 = linear.step(s0, [0.0, 0.0]);
    assert!((s1[0] - 0.85).abs() < 1e-12);
}
