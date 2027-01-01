"""Batched MJX dynamics randomization for WR2."""

from __future__ import annotations

import copy
from functools import partial

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax import base

from wr2.locomotion.configs import DynamicsRandomization


def make_domain_randomizer(
    config: DynamicsRandomization,
):
    """Create a Brax-compatible relative randomization function.

    These broad ranges are suitable for simulation development. They must be
    replaced by distributions fitted from WR2 measurements before deployment.
    """

    def domain_randomize(
        system: base.System, rng: jax.Array
    ) -> tuple[base.System, base.System]:
        vary_com = config.torso_com_x_offset_m != (0.0, 0.0)
        if vary_com:
            torso = system.mj_model.body("torso").id

        @partial(jax.vmap)
        def randomize_one(key: jax.Array):
            keys = jax.random.split(key, 5)
            friction_scale = jax.random.uniform(
                keys[0],
                minval=config.friction_scale[0],
                maxval=config.friction_scale[1],
            )
            damping_scale = jax.random.uniform(
                keys[1],
                (system.nv - 6,),
                minval=config.damping_scale[0],
                maxval=config.damping_scale[1],
            )
            armature_scale = jax.random.uniform(
                keys[2],
                (system.nv - 6,),
                minval=config.armature_scale[0],
                maxval=config.armature_scale[1],
            )
            frictionloss_scale = jax.random.uniform(
                keys[3],
                (system.nv - 6,),
                minval=config.frictionloss_scale[0],
                maxval=config.frictionloss_scale[1],
            )
            body_mass_scale = jax.random.uniform(
                keys[4],
                (system.body_mass.shape[0],),
                minval=config.body_mass_scale[0],
                maxval=config.body_mass_scale[1],
            )
            body_mass_scale = body_mass_scale.at[0].set(1.0)

            geom_friction = system.geom_friction.at[:, 0].multiply(friction_scale)
            dof_damping = system.dof_damping.at[6:].multiply(damping_scale)
            dof_armature = system.dof_armature.at[6:].multiply(armature_scale)
            dof_frictionloss = system.dof_frictionloss.at[6:].multiply(
                frictionloss_scale
            )
            body_mass = system.body_mass * body_mass_scale
            body_inertia = system.body_inertia * body_mass_scale[:, None]
            link_scale = body_mass_scale[1:]
            link_mass = system.link.inertia.mass * link_scale
            link_inertia = system.link.inertia.i * link_scale[:, None, None]
            return (
                geom_friction,
                dof_damping,
                dof_armature,
                dof_frictionloss,
                body_mass,
                body_inertia,
                link_mass,
                link_inertia,
            )

        (
            geom_friction,
            dof_damping,
            dof_armature,
            dof_frictionloss,
            body_mass,
            body_inertia,
            link_mass,
            link_inertia,
        ) = randomize_one(rng)

        replacements = {
            "geom_friction": geom_friction,
            "dof_damping": dof_damping,
            "dof_armature": dof_armature,
            "dof_frictionloss": dof_frictionloss,
            "body_mass": body_mass,
            "body_inertia": body_inertia,
            "link.inertia.mass": link_mass,
            "link.inertia.i": link_inertia,
        }
        if vary_com:
            # Local forward axis. Translate the inertial frame at fixed central
            # inertia, preserving every other random draw for paired controls.
            offsets = jax.vmap(
                lambda key: jax.random.uniform(
                    jax.random.fold_in(key, 51),
                    (),
                    minval=config.torso_com_x_offset_m[0],
                    maxval=config.torso_com_x_offset_m[1],
                )
            )(rng)
            positions = jp.broadcast_to(
                system.body_ipos, (rng.shape[0], *system.body_ipos.shape)
            )
            positions = positions.at[:, torso, 0].add(offsets)
            replacements["body_ipos"] = positions
            replacements["link.inertia.transform.pos"] = positions[:, 1:]
        # Match TB's host-side preparation. MJX consumes these constants in
        # constraint rows; changing mass/inertia/armature alone leaves them stale.
        model = copy.copy(system.mj_model)
        data = mujoco.MjData(model)
        constant_fields = (
            "body_invweight0", "dof_invweight0", "body_subtreemass",
            "dof_M0", "actuator_acc0", "tendon_invweight0",
        )
        constants = {name: [] for name in constant_fields}
        samples = jax.device_get((body_mass, body_inertia, dof_armature))
        if vary_com:
            centers = jax.device_get(positions)
        for i, (mass, inertia, armature) in enumerate(zip(*samples, strict=True)):
            if vary_com:
                model.body_ipos[:] = centers[i]
            model.body_mass[:] = mass
            model.body_inertia[:] = inertia
            model.dof_armature[:] = armature
            mujoco.mj_setConst(model, data)
            for name in constant_fields:
                constants[name].append(getattr(model, name).copy())
        replacements.update({
            name: jp.asarray(np.stack(values), dtype=getattr(system, name).dtype)
            for name, values in constants.items()
        })
        in_axes = jax.tree.map(lambda _: None, system).tree_replace(
            {name: 0 for name in replacements}
        )
        return system.tree_replace(replacements), in_axes

    return domain_randomize
