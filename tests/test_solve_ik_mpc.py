"""Tests for solve_ik_mpc.py."""

import numpy as np
from absl.testing import absltest
from numpy.linalg import norm
from robot_descriptions.loaders.mujoco import load_robot_description

import mink
from mink.solve_ik_mpc import (
    IKMPCConfig,
    IKMPCResult,
    _is_constant_limit,
    _is_config_dependent_limit,
)


class TestIKMPCConfig(absltest.TestCase):
    """Tests for the IKMPCConfig dataclass."""

    def test_horizon_steps_calculation(self):
        """horizon_steps is correctly computed from horizon_seconds / dt."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=2.0)
        self.assertEqual(config.horizon_steps, 100)

    def test_horizon_steps_with_different_dt(self):
        """horizon_steps changes with different dt values."""
        config1 = IKMPCConfig(dt=0.01, solver="proxqp", horizon_seconds=1.0)
        config2 = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=1.0)
        config3 = IKMPCConfig(dt=0.05, solver="proxqp", horizon_seconds=1.0)

        self.assertEqual(config1.horizon_steps, 100)
        self.assertEqual(config2.horizon_steps, 50)
        self.assertEqual(config3.horizon_steps, 20)

    def test_default_horizon_seconds(self):
        """Default horizon_seconds is 2.0 seconds."""
        config = IKMPCConfig(dt=0.02, solver="proxqp")
        self.assertEqual(config.horizon_seconds, 2.0)
        self.assertEqual(config.horizon_steps, 100)

    def test_default_values(self):
        """Default values are correctly set."""
        config = IKMPCConfig(dt=0.02, solver="proxqp")
        self.assertEqual(config.damping, 1e-12)
        self.assertEqual(config.safety_break, False)
        self.assertEqual(config.terminal_cost_weight, 1.0)
        self.assertEqual(config.stage_state_cost_weight, 0.1)
        self.assertEqual(config.stage_input_cost_weight, 1e-6)
        self.assertEqual(config.max_sqp_iters, 5)
        self.assertEqual(config.sqp_tol, 1e-4)


class TestLimitClassification(absltest.TestCase):
    """Tests for limit classification helper functions."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_robot_description("ur5e_mj_description")

    def test_velocity_limit_is_constant(self):
        """VelocityLimit is classified as constant."""
        velocities = {"shoulder_pan_joint": np.pi}
        limit = mink.VelocityLimit(self.model, velocities)
        self.assertTrue(_is_constant_limit(limit))
        self.assertFalse(_is_config_dependent_limit(limit))

    def test_configuration_limit_is_config_dependent(self):
        """ConfigurationLimit is classified as config-dependent."""
        limit = mink.ConfigurationLimit(self.model)
        self.assertFalse(_is_constant_limit(limit))
        self.assertTrue(_is_config_dependent_limit(limit))

    def test_collision_avoidance_limit_is_config_dependent(self):
        """CollisionAvoidanceLimit is classified as config-dependent."""
        # Create a simple collision pair using geom IDs
        geom_pairs = [([0], [1])] if self.model.ngeom >= 2 else []
        if geom_pairs:
            limit = mink.CollisionAvoidanceLimit(self.model, geom_pairs)
            self.assertFalse(_is_constant_limit(limit))
            self.assertTrue(_is_config_dependent_limit(limit))


class TestBuildIKMPC(absltest.TestCase):
    """Tests for the build_ik_mpc function."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_robot_description("ur5e_mj_description")

    def setUp(self):
        self.configuration = mink.Configuration(self.model)
        self.configuration.update_from_keyframe("home")

    def test_build_returns_mpc_problem(self):
        """build_ik_mpc returns an MPCProblem instance."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        problem = mink.build_ik_mpc(self.configuration, [], config)
        # Check that the problem has the expected attributes
        self.assertIsNotNone(problem.transition_state_matrix)
        self.assertIsNotNone(problem.transition_input_matrix)
        self.assertEqual(problem.nb_timesteps, config.horizon_steps)

    def test_build_with_tasks(self):
        """build_ik_mpc works with tasks."""
        task = mink.FrameTask(
            "attachment_site",
            "site",
            position_cost=1.0,
            orientation_cost=1.0,
        )
        task.set_target(
            self.configuration.get_transform_frame_to_world("attachment_site", "site")
        )
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        problem = mink.build_ik_mpc(self.configuration, [task], config)
        self.assertIsNotNone(problem.goal_state)


class TestSolveIKMPC(absltest.TestCase):
    """Tests for the solve_ik_mpc function."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_robot_description("ur5e_mj_description")

    def setUp(self):
        self.configuration = mink.Configuration(self.model)
        self.configuration.update_from_keyframe("home")
        velocities = {
            "shoulder_pan_joint": np.pi,
            "shoulder_lift_joint": np.pi,
            "elbow_joint": np.pi,
            "wrist_1_joint": np.pi,
            "wrist_2_joint": np.pi,
            "wrist_3_joint": np.pi,
        }
        self.limits = [
            mink.ConfigurationLimit(self.model),
            mink.VelocityLimit(self.model, velocities),
        ]

    def test_result_attributes(self):
        """IKMPCResult has all expected attributes."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [], config, limits=self.limits
        )
        self.assertIsInstance(result, IKMPCResult)
        self.assertIsNotNone(result.first_velocity)
        self.assertIsNotNone(result.velocities)
        self.assertIsNotNone(result.predicted_configs)
        self.assertIsNotNone(result.plan)
        self.assertIsInstance(result.converged, bool)
        self.assertIsInstance(result.iterations, int)

    def test_result_shapes(self):
        """Result arrays have correct shapes."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [], config, limits=self.limits
        )
        nv = self.model.nv
        nq = self.model.nq
        horizon = config.horizon_steps

        self.assertEqual(result.first_velocity.shape, (nv,))
        self.assertEqual(result.velocities.shape, (horizon, nv))
        self.assertEqual(result.predicted_configs.shape, (horizon + 1, nq))

    def test_trivial_solution(self):
        """No task returns near-zero velocity."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [], config, limits=[]
        )
        np.testing.assert_allclose(
            result.first_velocity, np.zeros((self.model.nv,)), atol=1e-8
        )

    def test_single_task_fulfilled(self):
        """Velocity is near-zero when the only task is already fulfilled."""
        task = mink.FrameTask(
            "attachment_site",
            "site",
            position_cost=1.0,
            orientation_cost=1.0,
        )
        task.set_target(
            self.configuration.get_transform_frame_to_world("attachment_site", "site")
        )
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [task], config, limits=self.limits
        )
        np.testing.assert_allclose(
            result.first_velocity, np.zeros((self.model.nv,)), atol=1e-6
        )

    def test_single_task_convergence(self):
        """Integrating velocities makes a task converge to its target."""
        configuration = mink.Configuration(self.model)
        configuration.update_from_keyframe("home")

        task = mink.FrameTask(
            "attachment_site", "site", position_cost=1.0, orientation_cost=1.0
        )
        transform_init_to_world = configuration.get_transform_frame_to_world(
            "attachment_site", "site"
        )
        transform_target_to_init = mink.SE3.from_translation(np.array([0, 0, 0.05]))
        transform_target_to_world = transform_init_to_world @ transform_target_to_init
        task.set_target(transform_target_to_world)

        dt = 0.02  # [s]
        config = IKMPCConfig(dt=dt, solver="proxqp", horizon_seconds=0.2)

        # Initially we should not be at the target
        initial_error = norm(task.compute_error(configuration))
        self.assertGreater(initial_error, 0.01)

        # Solve and apply first velocity
        result = mink.solve_ik_mpc(
            configuration, [task], config, limits=self.limits
        )

        # Verify first velocity is not zero (we need to move)
        self.assertFalse(np.allclose(result.first_velocity, 0.0))

        # Integrate and check error decreases
        for _ in range(20):
            configuration.integrate_inplace(result.first_velocity, dt)
            result = mink.solve_ik_mpc(
                configuration, [task], config, limits=self.limits
            )
            new_error = norm(task.compute_error(configuration))
            if new_error < 1e-4:
                break

        # After iterations, error should be small
        final_error = norm(task.compute_error(configuration))
        self.assertLess(final_error, initial_error)

    def test_exceeding_limits_with_safety_break_throws(self):
        """IK checks for configuration limits if safety_break is True."""
        q = self.model.key("home").qpos.copy()
        q[0] = self.model.jnt_range[0, 1] + 0.1
        self.configuration.update(q)

        config = IKMPCConfig(
            dt=0.02, solver="proxqp", horizon_seconds=0.1, safety_break=True
        )
        with self.assertRaises(mink.NotWithinConfigurationLimits):
            mink.solve_ik_mpc(
                self.configuration, [], config, limits=self.limits
            )

    def test_exceeding_limits_without_safety_break_does_not_throw(self):
        """IK skips limit pre-check if safety_break is False.

        Note: We use empty limits here because MPC with violated configuration
        limits can still produce infeasible QPs (unlike single-step IK). The
        safety_break flag only controls the pre-check, not QP feasibility.
        """
        q = self.model.key("home").qpos.copy()
        q[0] = self.model.jnt_range[0, 1] + 0.1
        self.configuration.update(q)

        config = IKMPCConfig(
            dt=0.02, solver="proxqp", horizon_seconds=0.1, safety_break=False
        )
        # Should not raise NotWithinConfigurationLimits (pre-check is skipped)
        # Use empty limits to avoid infeasible QP from violated constraints
        mink.solve_ik_mpc(self.configuration, [], config, limits=[])

    def test_default_limits(self):
        """If no limits are provided, configuration limits are set."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        # Should not raise - default limits should be applied
        result = mink.solve_ik_mpc(self.configuration, [], config)
        self.assertIsNotNone(result)

    def test_no_limits(self):
        """Model with no limits works correctly."""
        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [], config, limits=[]
        )
        self.assertIsNotNone(result)

    def test_sqp_convergence(self):
        """SQP iterations converge for simple tasks."""
        task = mink.FrameTask(
            "attachment_site",
            "site",
            position_cost=1.0,
            orientation_cost=1.0,
        )
        task.set_target(
            self.configuration.get_transform_frame_to_world("attachment_site", "site")
        )

        config = IKMPCConfig(
            dt=0.02, solver="proxqp", horizon_seconds=0.2, max_sqp_iters=5
        )
        result = mink.solve_ik_mpc(
            self.configuration, [task], config, limits=self.limits
        )
        # When task is already fulfilled, should converge quickly
        self.assertTrue(result.converged)
        self.assertLessEqual(result.iterations, config.max_sqp_iters)

    def test_predicted_configs_trajectory(self):
        """Predicted configs form a valid trajectory from initial config."""
        task = mink.FrameTask(
            "attachment_site", "site", position_cost=1.0, orientation_cost=0.0
        )
        transform_target = self.configuration.get_transform_frame_to_world(
            "attachment_site", "site"
        )
        transform_target = transform_target @ mink.SE3.from_translation(
            np.array([0.02, 0, 0])
        )
        task.set_target(transform_target)

        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [task], config, limits=self.limits
        )

        # First predicted config should be initial config
        np.testing.assert_allclose(
            result.predicted_configs[0], self.configuration.q, atol=1e-10
        )

    def test_with_posture_task(self):
        """Works with PostureTask."""
        posture_task = mink.PostureTask(self.model, cost=1e-2)
        posture_task.set_target_from_configuration(self.configuration)

        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [posture_task], config, limits=self.limits
        )
        # Posture task is fulfilled, should return near-zero velocity
        np.testing.assert_allclose(
            result.first_velocity, np.zeros((self.model.nv,)), atol=1e-6
        )

    def test_with_damping_task(self):
        """Works with DampingTask."""
        damping_task = mink.DampingTask(self.model, cost=1e-3)

        config = IKMPCConfig(dt=0.02, solver="proxqp", horizon_seconds=0.1)
        result = mink.solve_ik_mpc(
            self.configuration, [damping_task], config, limits=[]
        )
        # Damping task alone should result in zero velocity
        np.testing.assert_allclose(
            result.first_velocity, np.zeros((self.model.nv,)), atol=1e-8
        )


class TestSolveIKMPCVsSolveIK(absltest.TestCase):
    """Tests comparing solve_ik_mpc with solve_ik for consistency."""

    @classmethod
    def setUpClass(cls):
        cls.model = load_robot_description("ur5e_mj_description")

    def setUp(self):
        self.configuration = mink.Configuration(self.model)
        self.configuration.update_from_keyframe("home")
        self.limits = [mink.ConfigurationLimit(self.model)]

    def test_similar_first_velocity_direction(self):
        """First velocity from MPC should have similar direction to single-step IK."""
        task = mink.FrameTask(
            "attachment_site", "site", position_cost=1.0, orientation_cost=1.0
        )
        transform_target = self.configuration.get_transform_frame_to_world(
            "attachment_site", "site"
        )
        transform_target = transform_target @ mink.SE3.from_translation(
            np.array([0.05, 0, 0])
        )
        task.set_target(transform_target)

        dt = 0.02

        # Single-step IK
        v_single = mink.solve_ik(
            self.configuration, [task], limits=self.limits, dt=dt, solver="daqp"
        )

        # MPC IK
        config = IKMPCConfig(dt=dt, solver="proxqp", horizon_seconds=0.2)
        result = mink.solve_ik_mpc(
            self.configuration, [task], config, limits=self.limits
        )

        # Both should be moving in roughly the same direction
        # (allowing for different magnitudes due to MPC horizon optimization)
        if norm(v_single) > 1e-6 and norm(result.first_velocity) > 1e-6:
            v_single_normalized = v_single / norm(v_single)
            v_mpc_normalized = result.first_velocity / norm(result.first_velocity)
            cosine_similarity = np.dot(v_single_normalized, v_mpc_normalized)
            self.assertGreater(cosine_similarity, 0.5)  # Reasonably similar direction


if __name__ == "__main__":
    absltest.main()
