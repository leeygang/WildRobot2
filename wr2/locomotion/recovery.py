"""Finite WR2 torso perturbations, in newtons and 50 Hz control ticks."""

import jax
import jax.numpy as jp
import mujoco
import numpy as np


PULSE_TICKS = 4  # 80 ms
FIRST_TICK = 15
PHASE_TICKS = 30  # one 0.60 s gait cycle


def sole_corners_in_torso(model, qpos):
    """Both foot boxes in torso coordinates, for tilt-only reset perturbations."""
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    torso = data.body("torso")
    signs = np.array(list(np.ndindex(2, 2, 2))) * 2 - 1
    points = []
    for side in ("left", "right"):
        geom = model.geom(f"{side}_foot_collision")
        frame = data.geom(geom.id)
        points.append(frame.xpos + (signs * geom.size) @ frame.xmat.reshape(3, 3).T)
    return jp.asarray((np.vstack(points) - torso.xpos) @ torso.xmat.reshape(3, 3))


def initial_recovery():
    return dict(age=jp.int32(0), onset=jp.int32(0), force=jp.zeros(2))


def disturbance(config, info, key):
    """Sample one pulse per window. The strength clock spans auto-resets."""
    clock = info["recovery"]
    age = clock["age"]
    tick = info["step_count"] % config.push_interval_steps
    a, b, d, e = jax.random.uniform(key, (4,))
    # Half the nonzero pushes are rearward. The rest cover all directions.
    theta = info["reference_heading"] + jp.where(
        b < 0.5, jp.pi, 2 * jp.pi * (2 * b - 1)
    )
    ramp = config.recovery_ramp_steps
    progress = jp.minimum(1.0, age / ramp) if ramp else 1.0
    limit = config.recovery_force_n * (0.25 + 0.75 * progress)
    magnitude = jp.where(d < 0.25, 0.0, limit * (0.25 + 0.75 * e))
    force = jp.where(
        tick == 0, magnitude * jp.array([jp.cos(theta), jp.sin(theta)]), clock["force"]
    )
    onset = jp.where(
        tick == 0, FIRST_TICK + (a * PHASE_TICKS).astype(jp.int32), clock["onset"]
    )
    elapsed = tick - onset
    applied = jp.where((elapsed >= 0) & (elapsed < PULSE_TICKS), force, 0.0)
    recovering = (
        (elapsed >= PULSE_TICKS)
        & (elapsed < PULSE_TICKS + PHASE_TICKS)
        & jp.any(force != 0)
    )
    return dict(age=age + 1, onset=onset, force=force), applied, recovering


def delayed_encoders(frame, previous, current, age_fraction):
    """Interpolate only the actor's 21 encoder angles and 21 velocities."""
    return frame.at[5:47].add((previous - current) * jp.tile(age_fraction, 2))


def challenge(env, policy, keys, policy_key, torso, scale, force_n):
    """One early rearward pulse. Score 4.8 s survival and two final gait cycles."""
    n = keys.shape[0]
    speed = 0.06 * scale
    initial = env.reset(keys, jp.broadcast_to(jp.array([speed, 0.0, 0.0]), (n, 3)))
    # Balance start phases over the batch, independently of the model draws.
    onset = FIRST_TICK + jp.arange(n) % PHASE_TICKS
    yaw = initial.info["reference_heading"]
    forward = jp.stack((jp.cos(yaw), jp.sin(yaw)), axis=1)

    def step(carry, i):
        state, alive = carry
        action, _ = policy(state.obs, policy_key)
        active = (i >= onset) & (i < onset + PULSE_TICKS)
        pipeline = state.pipeline_state
        wrench = pipeline.xfrc_applied.at[:, torso + 1, :2].set(
            -force_n * forward * active[:, None]
        )
        state = env.step(
            state.replace(pipeline_state=pipeline.replace(xfrc_applied=wrench)), action
        )
        p = state.pipeline_state
        finite = (
            jp.isfinite(p.q).all(axis=1)
            & jp.isfinite(p.qd).all(axis=1)
            & jp.isfinite(state.reward)
            & jp.isfinite(action).all(axis=1)
        )
        tilt = state.metrics["torso_tilt_rad_per_step"]
        velocity = jp.sum(forward * p.xd.vel[:, torso, :2], axis=1)
        finite &= jp.isfinite(tilt) & jp.isfinite(velocity)
        finite &= jp.isfinite(state.obs["state"]).all(axis=1)
        invalid = alive & ~finite
        alive &= (state.done == 0) & (tilt < 0.5) & finite
        # Freeze failed episodes at a finite pose. They cannot qualify later.
        state = jax.tree.map(
            lambda fresh, reset: jp.where(
                alive.reshape((n,) + (1,) * (fresh.ndim - 1)), fresh, reset
            ),
            state,
            initial,
        )
        return (state, alive), (invalid, velocity)

    (_, completed), (invalid, velocities) = jax.lax.scan(
        step, (initial, jp.ones(n, dtype=jp.bool_)), jp.arange(240)
    )
    final_speed = jp.mean(velocities[-2 * PHASE_TICKS :], axis=0)
    return onset, completed, jp.any(invalid, axis=0), final_speed


def challenge_summary(outcomes, scale, force_n):
    onset, completed, invalid, final_speed = map(np.asarray, outcomes)
    recovered = completed & (final_speed >= 0.5 * 0.06 * scale)
    return {
        "episodes": len(onset),
        "force_n": force_n,
        "duration_steps": PULSE_TICKS,
        "horizon_steps": 240,
        "command_m_s": 0.06 * scale,
        "completed_count": int(completed.sum()),
        "nonfinite_count": int(invalid.sum()),
        "recovered_count": int(recovered.sum()),
        "onset_steps": onset.tolist(),
        "recovered": recovered.tolist(),
        "final_two_cycles_m_s": [
            float(v) if ok else None
            for ok, v in zip(completed, final_speed, strict=True)
        ],
    }
