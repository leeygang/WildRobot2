//! Paper actor. Stateful preprocessing is shared by live execution and replay.
use crate::config::{Action, Contract, Joints, LEGS, PERIOD};
use anyhow::{Result, ensure};
use ort::{session::Session, tensor::TensorElementType, value::TensorRef};
use serde::{Deserialize, Serialize};
use std::f32::consts::{PI, TAU};

fn actor_phase(c: &Contract, cmd: [f32; 3], phase: f64) -> [f32; 2] {
    if c.zero_phase_at_rest() && cmd.iter().map(|x| x * x).sum::<f32>().sqrt() < 1e-6 {
        [0., 0.]
    } else {
        [phase.sin() as f32, phase.cos() as f32]
    }
}

#[test]
fn phase_masks_only_stationary_v2_frames() {
    let mut contract = crate::config::fixture();
    assert_eq!(actor_phase(&contract, [0.; 3], 0.), [0., 1.]);
    contract.layout_id = "wr2_paper_euler_v2".into();
    assert_eq!(actor_phase(&contract, [0.; 3], 1.), [0., 0.]);
    for cmd in [[0.04, 0., 0.], [0., -0.01, 0.], [0., 0., -0.25]] {
        assert_eq!(
            actor_phase(&contract, cmd, 1.),
            [1f64.sin() as f32, 1f64.cos() as f32]
        );
    }
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct Observation {
    pub joint_position_rad: Joints,
    pub joint_velocity_rad_s: Joints,
    pub torso_quat_wxyz: [f32; 4],
    pub gyro_rad_s: [f32; 3],
}

impl Observation {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.joint_position_rad
                .iter()
                .chain(&self.joint_velocity_rad_s)
                .chain(&self.gyro_rad_s)
                .all(|x| x.is_finite()),
            "non-finite observation"
        );
        normalize(self.torso_quat_wxyz)?;
        Ok(())
    }

    pub fn tilt(&self) -> Result<f32> {
        let [_, x, y, _] = normalize(self.torso_quat_wxyz)?;
        Ok((1. - 2. * (x * x + y * y)).clamp(-1., 1.).acos())
    }
}

pub fn normalize(q: [f32; 4]) -> Result<[f32; 4]> {
    let n = q.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    ensure!(n.is_finite() && n >= 1e-12, "invalid torso quaternion");
    let d = if q[0] < 0. { -n } else { n };
    Ok(q.map(|v| (v as f64 / d) as f32))
}

pub fn euler(q: [f32; 4]) -> Result<[f32; 3]> {
    let [w, x, y, z] = normalize(q)?;
    Ok([
        (2. * (w * x + y * z)).atan2(1. - 2. * (x * x + y * y)),
        (2. * (w * y - z * x)).clamp(-1., 1.).asin(),
        (2. * (w * z + x * y)).atan2(1. - 2. * (y * y + z * z)),
    ])
}

pub struct Onnx(Session);

impl Onnx {
    fn load(model: &[u8], size: usize) -> Result<Self> {
        let session = Session::builder()?
            .with_parallel_execution(false)?
            .with_intra_threads(1)?
            .with_inter_threads(1)?
            .commit_from_memory(model)?;
        ensure!(
            session.inputs.len() == 1 && session.outputs.len() == 1,
            "expected one actor input and output"
        );
        for (t, n) in [
            (&session.inputs[0].input_type, size),
            (&session.outputs[0].output_type, 12),
        ] {
            ensure!(
                t.tensor_type() == Some(TensorElementType::Float32)
                    && t.tensor_shape().is_some_and(|s| s[..] == [1, n as i64]),
                "expected float32 [1,{n}] tensor"
            );
        }
        let mut actor = Self(session);
        actor.predict(&vec![0.; size])?;
        Ok(actor)
    }

    fn predict(&mut self, input: &[f32]) -> Result<Action> {
        ensure!(
            input.iter().all(|v| v.is_finite()),
            "non-finite actor input"
        );
        let tensor = TensorRef::from_array_view(([1usize, input.len()], input))?;
        let out = self.0.run(ort::inputs![tensor])?;
        let (_, values) = out[0].try_extract_tensor::<f32>()?;
        ensure!(
            values.len() == 12 && values.iter().all(|v| v.is_finite()),
            "invalid actor output"
        );
        Ok(values.try_into().unwrap())
    }
}

#[derive(Debug, Serialize, Clone)]
pub struct Output {
    pub actor_input: Vec<f32>,
    pub action: Action,
    pub applied_action: Action,
    pub requested_rad: Joints,
    pub target_rad: Joints,
}

pub struct Walk {
    pub c: Contract,
    actor: Onnx,
    pub delay: usize,
    pub tempo: usize,
    pub max_step: f32,
    frames: Vec<f32>,
    actions: [Action; 3],
    last_euler: Option<[f32; 3]>,
    reference_heading: f64,
    index: usize,
    pub previous: Joints,
}

impl Walk {
    pub fn new(c: Contract, model: &[u8], delay: usize, tempo: usize) -> Result<Self> {
        ensure!(
            delay <= 1 && matches!(tempo, 1 | 2),
            "invalid delay or tempo"
        );
        let frame = 65 + 2 * c.heading_observation as usize;
        let actor = Onnx::load(model, frame * 15)?;
        let res = c.command_resolution_rad;
        let max_step = if tempo == 2 {
            (c.max_target_step_rad / res / 2.).floor() * res
        } else {
            c.max_target_step_rad
        };
        Ok(Self {
            previous: c.quantize(c.observation_home_rad),
            c,
            actor,
            delay,
            tempo,
            max_step: max_step as f32,
            frames: vec![0.; frame * (1 + 14 * tempo)],
            actions: [[0.; 12]; 3],
            last_euler: None,
            reference_heading: 0.,
            index: 0,
        })
    }

    pub fn reset(&mut self, initial: Joints) {
        self.frames.fill(0.);
        self.actions.fill([0.; 12]);
        self.last_euler = None;
        self.reference_heading = 0.;
        self.index = 0;
        self.previous = initial;
    }

    pub fn step(&mut self, obs: &Observation, cmd: [f32; 3]) -> Result<Output> {
        let c = &self.c;
        c.command(cmd)?;
        obs.validate()?;
        let mut angles = euler(obs.torso_quat_wxyz)?;
        if let Some(last) = self.last_euler {
            for i in 0..3 {
                angles[i] = last[i] + (angles[i] - last[i] + PI).rem_euclid(TAU) - PI;
            }
        }
        self.last_euler = Some(angles);
        // Paper reset and first post-physics observation both have zero phase.
        let phase = std::f64::consts::TAU * self.index.saturating_sub(1) as f64 * PERIOD
            / (c.gait_cycle_s * self.tempo as f64);
        let [sin, cos] = actor_phase(c, cmd, phase);
        let s = c.normalization_scale;
        let n = 65 + 2 * c.heading_observation as usize;
        self.frames.rotate_right(n);
        let f = &mut self.frames[..n];
        f[..5].copy_from_slice(&[
            sin,
            cos,
            (cmd[0] as f64 / s) as f32,
            (cmd[1] as f64 / s) as f32,
            (cmd[2] as f64 * s) as f32,
        ]);
        for i in 0..21 {
            f[5 + i] = obs.joint_position_rad[i] - c.observation_home_rad[i];
            f[26 + i] = obs.joint_velocity_rad_s[i] * (0.05 * s) as f32;
        }
        // Training reads the OLD last_applied_action. Hardware delay is independent.
        f[47..59].copy_from_slice(&self.actions[1 + c.training_action_delay_steps]);
        f[59..62].copy_from_slice(&obs.gyro_rad_s.map(|x| x * s as f32));
        f[62..65].copy_from_slice(&angles);
        if c.heading_observation {
            let error = angles[2] - self.reference_heading as f32;
            f[65] = error.sin();
            f[66] = error.cos();
        }
        let mut input = Vec::with_capacity(n * 15);
        for frame in self.frames.chunks_exact(n).step_by(self.tempo) {
            input.extend_from_slice(frame);
        }
        let action = self.actor.predict(&input)?;
        let applied = if self.delay == 1 {
            self.actions[0]
        } else {
            action
        };
        let mut requested = c.observation_home_rad;
        for (j, &i) in LEGS.iter().enumerate() {
            requested[i] = c.action_center_rad[i] + c.action_scale_rad * applied[j];
        }
        let clipped = std::array::from_fn(|i| requested[i].clamp(c.lower_rad[i], c.upper_rad[i]));
        let q = c.quantize(clipped);
        self.previous = std::array::from_fn(|i| {
            let step = (q[i] - self.previous[i]).clamp(-self.max_step, self.max_step);
            (self.previous[i] + step).clamp(c.lower_rad[i], c.upper_rad[i])
        });
        self.actions.rotate_right(1);
        self.actions[0] = action;
        self.reference_heading += cmd[2] as f64 * PERIOD;
        self.index += 1;
        Ok(Output {
            actor_input: input,
            action,
            applied_action: applied,
            requested_rad: requested,
            target_rad: self.previous,
        })
    }
}
