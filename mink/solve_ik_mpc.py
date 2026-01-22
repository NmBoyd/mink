"""Build and solve inverse kinematics over a prediction horizon using MPC."""

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

try:
    from qpmpc import MPCProblem, Plan, solve_mpc
except ImportError as e:
    raise ImportError(
        "qpmpc is required for solve_ik_mpc. Install it with: "
        "uv pip install -e third_party/qpmpc"
    ) from e

from .configuration import Configuration
from .exceptions import NoSolutionFound
from .limits import CollisionAvoidanceLimit, ConfigurationLimit, Limit, VelocityLimit
from .tasks import BaseTask, Task


# =============================================================================
# Task and Limit Handling Notes
# =============================================================================
#
# TASKS:
# All mink tasks (FrameTask, PostureTask, ComTask, DampingTask, RelativeFrameTask,
# EqualityConstraintTask, KineticEnergyRegularizationTask) share a common interface:
#
#     task.compute_qp_objective(configuration) -> Objective(H, c)
#
# This returns the Hessian H and linear term c for the QP cost:
#     (1/2) * dq^T @ H @ dq + c^T @ dq
#
# The MPC solver aggregates all task objectives by summing H and c matrices.
# No per-task conversion functions are needed because of this unified interface.
#
# LIMITS:
# All mink limits (VelocityLimit, ConfigurationLimit, CollisionAvoidanceLimit)
# share a common interface:
#
#     limit.compute_qp_inequalities(configuration, dt) -> Constraint(G, h)
#
# This returns the constraint matrix G and vector h for: G @ dq <= h
#
# Limits are categorized by their dependency on configuration:
#
# 1. CONSTANT LIMITS (VelocityLimit):
#    - Don't depend on configuration, only on dt
#    - Same constraint (G, h) applies at every timestep in the horizon
#    - More efficient to compute once and reuse
#
# 2. CONFIGURATION-DEPENDENT LIMITS (ConfigurationLimit, CollisionAvoidanceLimit):
#    - Constraints depend on the current configuration q
#    - Must be re-evaluated at each predicted waypoint in the trajectory
#    - Results in time-varying constraints over the horizon
#
# =============================================================================


def _is_constant_limit(limit: Limit) -> bool:
    """Check if a limit produces constant constraints over the horizon.

    Constant limits don't depend on configuration and can be computed once
    and reused at each timestep.

    Args:
        limit: A mink Limit instance.

    Returns:
        True if the limit is constant (VelocityLimit), False otherwise.
    """
    return isinstance(limit, VelocityLimit)


def _is_config_dependent_limit(limit: Limit) -> bool:
    """Check if a limit depends on configuration.

    Configuration-dependent limits must be re-evaluated at each predicted
    waypoint in the trajectory.

    Args:
        limit: A mink Limit instance.

    Returns:
        True if the limit depends on configuration (ConfigurationLimit,
        CollisionAvoidanceLimit), False otherwise.
    """
    return isinstance(limit, (ConfigurationLimit, CollisionAvoidanceLimit))


@dataclass
class IKMPCConfig:
    """Configuration for MPC-based IK solver.

    Attributes:
        dt: Integration timestep in seconds.
        solver: QP solver name (e.g., "proxqp", "osqp", "clarabel").
        horizon_seconds: Prediction horizon in seconds. Default is 2.0 seconds.
        damping: Levenberg-Marquardt damping for numerical stability.
        safety_break: If True, raise exception when outside limits.
        terminal_cost_weight: Weight on terminal task error.
        stage_state_cost_weight: Weight on tracking error at each stage.
        stage_input_cost_weight: Weight on velocity effort (regularization).
        max_sqp_iters: Maximum SQP re-linearization iterations.
        sqp_tol: Convergence tolerance for SQP (change in trajectory).

    Properties:
        horizon_steps: Computed number of timesteps (horizon_seconds / dt).
    """

    dt: float
    solver: str
    horizon_seconds: float = 2.0
    damping: float = 1e-12
    safety_break: bool = False
    terminal_cost_weight: float = 1.0
    stage_state_cost_weight: Optional[float] = 0.1
    stage_input_cost_weight: float = 1e-6
    max_sqp_iters: int = 5
    sqp_tol: float = 1e-4

    @property
    def horizon_steps(self) -> int:
        """Number of timesteps in the prediction horizon (horizon_seconds / dt)."""
        return int(self.horizon_seconds / self.dt)


@dataclass
class IKMPCResult:
    """Result from MPC-based IK solver.

    Attributes:
        first_velocity: Velocity to apply at current timestep, shape (nv,).
        velocities: Full velocity trajectory, shape (horizon, nv).
        predicted_configs: Predicted configuration trajectory, shape (horizon+1, nq).
        plan: Underlying qpmpc Plan object.
        converged: Whether the SQP iterations converged.
        iterations: Number of SQP iterations taken.
    """

    first_velocity: np.ndarray
    velocities: np.ndarray
    predicted_configs: np.ndarray
    plan: Plan
    converged: bool
    iterations: int


def _build_dynamics_matrices(
    nv: int, dt: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Build state transition matrices for velocity integrator.

    The state is cumulative displacement in tangent space.
    Dynamics: x_{k+1} = x_k + u_k where u_k = v_k * dt

    Args:
        nv: Dimension of tangent space (velocity).
        dt: Integration timestep.

    Returns:
        A: State transition matrix (identity), shape (nv, nv).
        B: Input matrix (identity), shape (nv, nv).
    """
    A = np.eye(nv)
    B = np.eye(nv)  # u_k = v_k * dt, so B = I (displacement per step)
    return A, B


def _integrate_trajectory(
    model: mujoco.MjModel,
    q0: np.ndarray,
    velocities: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Integrate velocity trajectory to get configuration trajectory.

    Uses mj_integratePos for proper quaternion handling.

    Args:
        model: MuJoCo model.
        q0: Initial configuration, shape (nq,).
        velocities: Velocity trajectory, shape (horizon, nv).
        dt: Integration timestep.

    Returns:
        Configuration trajectory, shape (horizon+1, nq).
    """
    horizon = velocities.shape[0]
    nq = model.nq
    configs = np.zeros((horizon + 1, nq))
    configs[0] = q0.copy()

    for k in range(horizon):
        q_next = configs[k].copy()
        mujoco.mj_integratePos(model, q_next, velocities[k], dt)
        configs[k + 1] = q_next

    return configs


def _compute_goal_displacement(
    configuration: Configuration,
    tasks: Sequence[BaseTask],
    damping: float,
) -> np.ndarray:
    """Compute goal displacement from task objectives.

    Solves for the displacement that minimizes all task objectives
    in a single step (unconstrained).

    Args:
        configuration: Current robot configuration.
        tasks: Sequence of kinematic tasks.
        damping: Levenberg-Marquardt damping.

    Returns:
        Goal displacement in tangent space, shape (nv,).
    """
    nv = configuration.model.nv
    H = np.eye(nv) * damping
    c = np.zeros(nv)

    for task in tasks:
        H_task, c_task = task.compute_qp_objective(configuration)
        H += H_task
        c += c_task

    # Goal displacement minimizes: (1/2) dq^T H dq + c^T dq
    # Solution: dq* = -H^{-1} c
    goal_dq = -np.linalg.solve(H, c)
    return goal_dq


def _compute_time_varying_goals(
    model: mujoco.MjModel,
    tasks: Sequence[BaseTask],
    predicted_configs: np.ndarray,
    damping: float,
    set_targets_at_step: Callable[[int], None],
) -> np.ndarray:
    """Compute goal displacements for each timestep with time-varying targets.

    For each timestep k, this function:
    1. Calls set_targets_at_step(k) to update task targets for that future time
    2. Computes the goal displacement at predicted_configs[k] with those targets

    The goal displacement at step k represents the optimal direction to move
    from the predicted configuration at that step to satisfy the k-th targets.

    Args:
        model: MuJoCo model.
        tasks: Sequence of kinematic tasks (their targets will be modified).
        predicted_configs: Predicted configuration trajectory, shape (N+1, nq).
        damping: Levenberg-Marquardt damping.
        set_targets_at_step: Callback that sets task targets for timestep k.
            Called with k=0 for current targets, k=1..N for future targets.

    Returns:
        Goal displacements for each timestep, shape (N, nv).
        goal_dqs[k] is the displacement from predicted_configs[k] to satisfy
        task targets at step k.
    """
    temp_config = Configuration(model)
    horizon = len(predicted_configs) - 1
    nv = model.nv

    goal_dqs = np.zeros((horizon, nv))

    for k in range(horizon):
        # Set task targets for this timestep
        set_targets_at_step(k)

        # Update configuration to predicted position at step k
        temp_config.update(q=predicted_configs[k])

        # Compute goal displacement from this configuration with these targets
        goal_dqs[k] = _compute_goal_displacement(temp_config, tasks, damping)

    return goal_dqs


def _linearize_tasks_at_configs(
    model: mujoco.MjModel,
    tasks: Sequence[BaseTask],
    configs: np.ndarray,
    damping: float,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Linearize tasks at each configuration in trajectory.

    Args:
        model: MuJoCo model.
        tasks: Sequence of kinematic tasks.
        configs: Configuration trajectory, shape (N+1, nq).
        damping: Levenberg-Marquardt damping.

    Returns:
        List of (H_k, c_k) pairs for each timestep k=0..N-1.
    """
    # Create temporary configuration for kinematics
    temp_config = Configuration(model)

    objectives = []
    # We compute objectives for k=0..N-1 (N = horizon)
    for k in range(len(configs) - 1):
        temp_config.update(q=configs[k])

        nv = model.nv
        H = np.eye(nv) * damping
        c = np.zeros(nv)

        for task in tasks:
            H_task, c_task = task.compute_qp_objective(temp_config)
            H += H_task
            c += c_task

        objectives.append((H, c))

    return objectives


def _build_constant_limit_constraints(
    configuration: Configuration,
    limits: Sequence[Limit],
    dt: float,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Extract constant limit constraints (same at every timestep in horizon).

    Constant limits (like VelocityLimit) don't depend on configuration,
    so they can be computed once and applied at every timestep.

    Args:
        configuration: Current robot configuration.
        limits: Sequence of limits.
        dt: Integration timestep.

    Returns:
        D: Input constraint matrix, shape (m, nv) or None.
        e: Input constraint vector, shape (m,) or None.
    """
    D_list: List[np.ndarray] = []
    e_list: List[np.ndarray] = []

    for limit in limits:
        if _is_constant_limit(limit):
            constraint = limit.compute_qp_inequalities(configuration, dt)
            if not constraint.inactive:
                assert constraint.G is not None and constraint.h is not None
                # Mink velocity limits: G @ (v*dt) <= h
                # For MPC with u = v*dt: G @ u <= h
                D_list.append(constraint.G)
                e_list.append(constraint.h)

    if not D_list:
        return None, None

    return np.vstack(D_list), np.hstack(e_list)


def _build_config_dependent_limit_constraints(
    model: mujoco.MjModel,
    limits: Sequence[Limit],
    configs: np.ndarray,
    dt: float,
) -> List[Tuple[Optional[np.ndarray], np.ndarray]]:
    """Build configuration-dependent limit constraints at each predicted config.

    Configuration-dependent limits (ConfigurationLimit, CollisionAvoidanceLimit)
    must be re-evaluated at each waypoint in the predicted trajectory because
    their constraints change based on robot configuration.

    Args:
        model: MuJoCo model.
        limits: Sequence of limits.
        configs: Configuration trajectory, shape (N+1, nq).
        dt: Integration timestep.

    Returns:
        List of (G_k, h_k) pairs for k=0..N-1.
    """
    temp_config = Configuration(model)

    # Filter to only configuration-dependent limits
    config_dep_limits = [l for l in limits if _is_config_dependent_limit(l)]
    if not config_dep_limits:
        # No config-dependent limits, return empty constraints
        horizon = len(configs) - 1
        return [(None, np.array([1e10]))] * horizon

    constraints = []
    for k in range(len(configs) - 1):
        temp_config.update(q=configs[k])

        G_list: List[np.ndarray] = []
        h_list: List[np.ndarray] = []

        for limit in config_dep_limits:
            constraint = limit.compute_qp_inequalities(temp_config, dt)
            if not constraint.inactive:
                assert constraint.G is not None and constraint.h is not None
                G_list.append(constraint.G)
                h_list.append(constraint.h)

        if G_list:
            constraints.append((np.vstack(G_list), np.hstack(h_list)))
        else:
            constraints.append((None, np.array([1e10])))

    return constraints


def _build_mpc_problem(
    configuration: Configuration,
    tasks: Sequence[BaseTask],
    limits: Sequence[Limit],
    predicted_configs: np.ndarray,
    config: IKMPCConfig,
    set_targets_at_step: Optional[Callable[[int], None]] = None,
) -> MPCProblem:
    """Build MPCProblem from current linearization.

    Args:
        configuration: Current robot configuration.
        tasks: Sequence of kinematic tasks.
        limits: Sequence of limits.
        predicted_configs: Predicted configuration trajectory.
        config: MPC solver configuration.
        set_targets_at_step: Optional callback to set task targets for each
            timestep in the horizon. If provided, enables time-varying target
            tracking. Called with k=0 for current targets, k=1..N-1 for future.
            If None, uses constant targets (original behavior).

    Returns:
        Configured MPCProblem instance.
    """
    model = configuration.model
    nv = model.nv
    horizon = config.horizon_steps
    dt = config.dt

    # Build dynamics matrices
    A, B = _build_dynamics_matrices(nv, dt)

    # Initial state is zero (no displacement yet)
    initial_state = np.zeros(nv)

    # Compute goal displacements - either time-varying or constant
    if set_targets_at_step is not None:
        # Time-varying targets: compute goal for each timestep
        goal_dqs = _compute_time_varying_goals(
            model, tasks, predicted_configs, config.damping, set_targets_at_step
        )
        # Restore targets to current (step 0) after computing all goals
        set_targets_at_step(0)

        # Terminal goal is the goal at the last step
        goal_state = goal_dqs[-1]

        # Build target states for time-varying tracking
        # At step k, the target state is goal_dqs[k] - the displacement from q0
        # that would satisfy task targets at step k
        target_states = np.zeros(horizon * nv)
        for k in range(horizon):
            target_states[k * nv:(k + 1) * nv] = goal_dqs[k]
    else:
        # Original behavior: constant target (current task targets only)
        goal_dq = _compute_goal_displacement(configuration, tasks, config.damping)
        goal_state = goal_dq

        # Linear interpolation to goal for stage costs
        target_states = None
        if config.stage_state_cost_weight is not None and config.stage_state_cost_weight > 0:
            target_states = np.zeros(horizon * nv)
            for k in range(horizon):
                alpha = (k + 1) / horizon
                target_states[k * nv:(k + 1) * nv] = alpha * goal_dq

    # Build constant limit constraints (e.g., VelocityLimit - same at every timestep)
    D_const, e_const = _build_constant_limit_constraints(configuration, limits, dt)

    # Build config-dependent limit constraints (time-varying over horizon)
    config_constraints = _build_config_dependent_limit_constraints(
        model, limits, predicted_configs, dt
    )

    # Combine constraints
    # Constant limits (VelocityLimit) are input constraints that apply at every step
    # Config-dependent limits (ConfigurationLimit, CollisionAvoidanceLimit) are
    # time-varying and evaluated at each predicted waypoint

    if D_const is not None:
        # Combine constant and config-dependent constraints
        D_list = []
        e_list = []
        for k in range(horizon):
            # Constant constraint (same at each step)
            D_k = D_const
            e_k = e_const.copy()

            # Add configuration-dependent constraint if available
            G_cfg, h_cfg = config_constraints[k]
            if G_cfg is not None:
                D_k = np.vstack([D_k, G_cfg])
                e_k = np.hstack([e_k, h_cfg])

            D_list.append(D_k)
            e_list.append(e_k)

        ineq_input_matrix = D_list
        ineq_vector = e_list
    else:
        # Only configuration-dependent constraints
        has_config_constraints = any(c[0] is not None for c in config_constraints)
        if has_config_constraints:
            ineq_input_matrix = [c[0] if c[0] is not None else np.zeros((1, nv))
                                  for c in config_constraints]
            ineq_vector = [c[1] for c in config_constraints]
        else:
            # No constraints - use dummy large bound
            ineq_input_matrix = None
            ineq_vector = np.array([1e10])

    # Determine stage state cost weight
    stage_state_cost = config.stage_state_cost_weight

    return MPCProblem(
        transition_state_matrix=A,
        transition_input_matrix=B,
        ineq_state_matrix=None,  # We use input constraints only
        ineq_input_matrix=ineq_input_matrix,
        ineq_vector=ineq_vector,
        nb_timesteps=horizon,
        terminal_cost_weight=config.terminal_cost_weight,
        stage_state_cost_weight=stage_state_cost,
        stage_input_cost_weight=config.stage_input_cost_weight,
        initial_state=initial_state,
        goal_state=goal_state,
        target_states=target_states,
    )


def solve_ik_mpc(
    configuration: Configuration,
    tasks: Sequence[BaseTask],
    config: IKMPCConfig,
    limits: Optional[Sequence[Limit]] = None,
    set_targets_at_step: Optional[Callable[[int], None]] = None,
) -> IKMPCResult:
    """Solve differential IK over a prediction horizon using MPC.

    This function extends mink's single-step IK to optimize velocity
    trajectories over multiple timesteps, enabling smoother motion
    and better constraint handling. Uses Sequential Quadratic Programming
    (SQP) with iterative re-linearization for long horizons.

    Args:
        configuration: Current robot configuration.
        tasks: Sequence of kinematic tasks to satisfy.
        config: MPC solver configuration.
        limits: Sequence of limits to enforce. Defaults to ConfigurationLimit.
        set_targets_at_step: Optional callback to set task targets for each
            timestep in the horizon. This enables time-varying target tracking,
            allowing the MPC to anticipate where targets are heading.

            The callback is called with k=0 for current targets, k=1..N-1 for
            future targets at time t + k*dt. Example usage:

                def set_targets(k: int) -> None:
                    future_frame = motion_data.get_frame(current_idx + k)
                    for task in tasks:
                        task.set_target(future_frame.get_target(task.name))

                result = solve_ik_mpc(config, tasks, mpc_config,
                                      set_targets_at_step=set_targets)

            If None (default), uses constant targets (original behavior where
            MPC only sees current task targets, not future trajectory).

    Returns:
        IKMPCResult containing velocity trajectory and predicted states.

    Raises:
        NotWithinConfigurationLimits: If configuration is outside limits
            and safety_break is True.
        NoSolutionFound: If the QP solver fails to find a solution.
    """
    # Check current configuration limits
    configuration.check_limits(safety_break=config.safety_break)

    # Default limits
    if limits is None:
        limits = [ConfigurationLimit(configuration.model)]

    model = configuration.model
    nv = model.nv
    nq = model.nq
    q0 = configuration.q.copy()
    horizon = config.horizon_steps
    dt = config.dt

    # Initialize predicted trajectory (all at current config)
    predicted_configs = np.tile(q0, (horizon + 1, 1))

    # SQP iterations
    converged = False
    plan = None

    for sqp_iter in range(config.max_sqp_iters):
        # Build MPC problem with current linearization
        problem = _build_mpc_problem(
            configuration=configuration,
            tasks=tasks,
            limits=limits,
            predicted_configs=predicted_configs,
            config=config,
            set_targets_at_step=set_targets_at_step,
        )

        # Solve QP
        plan = solve_mpc(problem, solver=config.solver)

        if plan.is_empty:
            raise NoSolutionFound(config.solver)

        # Extract velocities from plan
        # MPC decision variable u_k is displacement per step (v_k * dt)
        inputs = plan.inputs  # Shape: (horizon, nv)
        velocities = inputs / dt  # Convert to velocity

        # Integrate to get new predicted trajectory
        new_predicted_configs = _integrate_trajectory(model, q0, velocities, dt)

        # Check convergence
        config_change = np.linalg.norm(
            new_predicted_configs - predicted_configs
        ) / (horizon + 1)

        predicted_configs = new_predicted_configs

        if config_change < config.sqp_tol:
            converged = True
            break

    # Final result
    assert plan is not None
    inputs = plan.inputs
    velocities = inputs / dt
    first_velocity = velocities[0]

    return IKMPCResult(
        first_velocity=first_velocity,
        velocities=velocities,
        predicted_configs=predicted_configs,
        plan=plan,
        converged=converged,
        iterations=sqp_iter + 1,
    )


def build_ik_mpc(
    configuration: Configuration,
    tasks: Sequence[BaseTask],
    config: IKMPCConfig,
    limits: Optional[Sequence[Limit]] = None,
    set_targets_at_step: Optional[Callable[[int], None]] = None,
) -> MPCProblem:
    """Build the MPC problem without solving it.

    Useful for inspection or custom solving strategies.

    Args:
        configuration: Current robot configuration.
        tasks: Sequence of kinematic tasks.
        config: MPC solver configuration.
        limits: Sequence of limits. Defaults to ConfigurationLimit.
        set_targets_at_step: Optional callback to set task targets for each
            timestep. See solve_ik_mpc for details.

    Returns:
        MPCProblem ready for solving.
    """
    if limits is None:
        limits = [ConfigurationLimit(configuration.model)]

    # Initialize predicted trajectory at current config
    q0 = configuration.q.copy()
    predicted_configs = np.tile(q0, (config.horizon_steps + 1, 1))

    return _build_mpc_problem(
        configuration=configuration,
        tasks=tasks,
        limits=limits,
        predicted_configs=predicted_configs,
        config=config,
        set_targets_at_step=set_targets_at_step,
    )
