use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
};

pub type Joints = [f32; 21];
pub type Action = [f32; 12];
pub type Units = [u16; 19];
pub const ROLES: [&str; 3] = ["left_leg", "right_leg", "upper_body"];
pub const PERIOD: f64 = 0.02;
const ZERO_PHASE_LAYOUT: &str = "wr2_paper_euler_v2";
pub const LEGS: [usize; 12] = [4, 5, 6, 7, 8, 9, 13, 14, 15, 16, 17, 18];

#[derive(Deserialize, Clone)]
pub struct Contract {
    pub layout_id: String,
    pub actuator_names: [String; 21],
    active_indices: [usize; 12],
    pub observation_home_rad: Joints,
    pub action_center_rad: Joints,
    pub lower_rad: Joints,
    pub upper_rad: Joints,
    control_period_s: f64,
    pub normalization_scale: f64,
    pub gait_cycle_s: f64,
    history_frames: usize,
    pub heading_observation: bool,
    pub training_action_delay_steps: usize,
    pub action_scale_rad: f32,
    pub command_lower: [f64; 3],
    pub command_upper: [f64; 3],
    pub command_resolution_rad: f64,
    pub max_target_step_rad: f64,
    pub sensor_to_torso_quat_wxyz: [f32; 4],
    pub temperature_shutdown_c: f32,
    pub voltage_range_v: [f32; 2],
    pub model_sha256: String,
}

pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

impl Contract {
    pub fn zero_phase_at_rest(&self) -> bool {
        self.layout_id == ZERO_PHASE_LAYOUT
    }

    pub fn load(root: &Path) -> Result<(Self, Vec<u8>)> {
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join("manifest.json"))?)?;
        ensure!(manifest["schema_version"] == 1, "unsupported bundle schema");
        let checked = |name: &str| -> Result<Vec<u8>> {
            let bytes = fs::read(root.join(name)).with_context(|| format!("loading {name}"))?;
            ensure!(
                manifest["sha256"][name] == digest(&bytes),
                "checksum mismatch for {name}"
            );
            Ok(bytes)
        };
        checked("training_config.yaml")?;
        checked("run_config.json")?;
        let c: Self = serde_json::from_slice(&checked("contract.json")?)?;
        c.validate()?;
        Ok((c, checked("policy.onnx")?))
    }

    pub fn validate(&self) -> Result<()> {
        let order = include_str!("../../wr2/descriptions/wr2/actuator_order.txt")
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        ensure!(
            (self.layout_id == "wr2_paper_euler_v1" || self.zero_phase_at_rest())
                && self.active_indices == LEGS
                && order.eq(self.actuator_names.iter().map(String::as_str)),
            "wrong WR2 layout or actuator order"
        );
        ensure!(
            digest(include_bytes!("../../wr2/descriptions/wr2/wr2_mjx.xml")) == self.model_sha256,
            "bundle was exported for a different WR2 model"
        );
        let model = roxmltree::Document::parse(include_str!("../../wr2/descriptions/wr2/wr2.xml"))?;
        for (i, name) in self.actuator_names.iter().enumerate() {
            let range = model
                .descendants()
                .find(|n| n.has_tag_name("joint") && n.attribute("name") == Some(name))
                .and_then(|n| n.attribute("range"))
                .context("missing WR2 joint range")?;
            let bounds = range
                .split_whitespace()
                .map(str::parse::<f32>)
                .collect::<Result<Vec<_>, _>>()?;
            let (lo, hi) = (self.lower_rad[i], self.upper_rad[i]);
            ensure!(
                bounds[0] <= lo
                    && lo < hi
                    && hi <= bounds[1]
                    && (lo..=hi).contains(&self.observation_home_rad[i])
                    && (lo..=hi).contains(&self.action_center_rad[i]),
                "invalid joint bounds or pose for {name}"
            );
        }
        ensure!(
            self.control_period_s == PERIOD
                && self.history_frames == 15
                && self.training_action_delay_steps <= 1
                && self.normalization_scale > 0.
                && self.gait_cycle_s > 0.
                && self.action_scale_rad == 0.25
                && self.sensor_to_torso_quat_wxyz == [1., 0., 0., 0.],
            "invalid policy timing, scale or mounting"
        );
        let res = self.command_resolution_rad;
        ensure!(
            res == 0.0041887902
                && self.max_target_step_rad > 0.
                && self.max_target_step_rad <= (5.8177642 * PERIOD / res).floor() * res + 1e-9
                && self.voltage_range_v[0] >= 9.6
                && self.voltage_range_v[1] <= 12.6
                && self.voltage_range_v[0] < self.voltage_range_v[1]
                && self.temperature_shutdown_c > 0.
                && self.temperature_shutdown_c <= 80.,
            "invalid HTD-45H limits"
        );
        self.command([0.; 3])
    }

    pub fn command(&self, command: [f32; 3]) -> Result<()> {
        for (i, v) in command.into_iter().enumerate() {
            ensure!(
                (self.command_lower[i]..=self.command_upper[i]).contains(&(v as f64)),
                "velocity command outside trained range"
            );
        }
        Ok(())
    }

    pub fn quantize(&self, q: Joints) -> Joints {
        let res = self.command_resolution_rad as f32;
        std::array::from_fn(|i| {
            ((q[i] / res).round_ties_even() * res).clamp(self.lower_rad[i], self.upper_rad[i])
        })
    }
}

#[derive(Deserialize, Clone, Debug)]
pub struct Timing {
    pub qualified: bool,
    pub command_timeout_s: f64,
    pub max_position_age_s: HashMap<String, f64>,
    pub max_imu_age_s: f64,
    pub health_poll_interval_s: f64,
    pub max_health_age_s: f64,
    pub max_cycle_overrun_s: f64,
    pub max_tilt_rad: f64,
}

#[derive(Deserialize)]
struct FileConfig {
    schema_version: u8,
    direction: i8,
    boards: HashMap<String, Board>,
    motors: HashMap<String, serde_yaml::Value>,
    timing: Timing,
    #[serde(default)]
    imu: crate::imu::Config,
    spi: crate::imu::SpiConfig,
}
#[derive(Deserialize)]
struct Board {
    port: String,
    joints: Vec<String>,
}
#[derive(Deserialize)]
struct Pose {
    version: u8,
    model_sha256: String,
    joint_rad: HashMap<String, f64>,
}

#[derive(Debug, Copy, Clone)]
pub struct Motor {
    pub id: u8,
    pub index: usize,
    pub zero: f64,
    pub scale: f64,
    pub low: u16,
    pub high: u16,
}
impl Motor {
    pub fn units(&self, q: f32) -> Result<u16> {
        let u = (self.zero + q as f64 / self.scale).round_ties_even();
        ensure!(
            (0.0..=1000.0).contains(&u),
            "servo {} outside electrical travel",
            self.id
        );
        Ok((u as u16).clamp(self.low, self.high))
    }
    pub fn radians(&self, units: u16) -> f32 {
        ((units as f64 - self.zero) * self.scale) as f32
    }
}

pub struct Hardware {
    pub ports: [String; 3],
    pub buses: [Vec<Motor>; 3],
    pub timing: Timing,
    pub imu: crate::imu::Config,
    pub spi: crate::imu::SpiConfig,
    pub standing: Joints,
}

impl Hardware {
    pub fn load(path: &Path, c: &Contract) -> Result<Self> {
        let f: FileConfig = serde_yaml::from_slice(&fs::read(path)?)?;
        ensure!(
            f.schema_version == 1 && matches!(f.direction, -1 | 1) && f.boards.len() == 3,
            "expected three WR2 boards and measured shared direction"
        );
        let mut ids = HashSet::new();
        let mut ports = HashSet::new();
        let mut seen = HashSet::new();
        let mut buses: [Vec<Motor>; 3] = Default::default();
        for name in f.motors.keys() {
            ensure!(c.actuator_names.contains(name), "unknown servo {name}");
        }
        for name in &c.actuator_names[19..] {
            if let Some(id) = f.motors.get(name).and_then(|v| v["id"].as_u64()) {
                ids.insert(id);
            }
        }
        let scale = f.direction as f64 * c.command_resolution_rad;
        for (b, role) in ROLES.iter().enumerate() {
            let board = f.boards.get(*role).context("missing board")?;
            ensure!(
                board.port.starts_with("/dev/") && ports.insert(&board.port),
                "invalid or duplicate port"
            );
            for name in &board.joints {
                let i = c
                    .actuator_names
                    .iter()
                    .position(|x| x == name)
                    .context("unknown joint")?;
                if i >= 19 {
                    continue;
                }
                let bus = match i {
                    4..=9 => 0,
                    13..=18 => 1,
                    _ => 2,
                };
                ensure!(
                    bus == b && seen.insert(i),
                    "misplaced or duplicate joint {name}"
                );
                let entry = f.motors.get(name).context("missing servo")?;
                let id = entry["id"].as_u64().context("missing servo id")?;
                let zero = entry["zero_unit"]
                    .as_f64()
                    .context("missing measured zero")?;
                ensure!(
                    entry.get("direction").is_none()
                        && id <= 253
                        && ids.insert(id)
                        && (0.0..=1000.).contains(&zero),
                    "invalid calibration for {name}"
                );
                let a = zero + c.lower_rad[i] as f64 / scale;
                let z = zero + c.upper_rad[i] as f64 / scale;
                let low = a.min(z).ceil().max(0.);
                let high = a.max(z).floor().min(1000.);
                ensure!(low <= high, "no safe range for {name}");
                let motor = Motor {
                    id: id as u8,
                    index: i,
                    zero,
                    scale,
                    low: low as u16,
                    high: high as u16,
                };
                if !matches!(i, 1 | 10) {
                    motor.units(c.lower_rad[i])?;
                    motor.units(c.upper_rad[i])?;
                }
                motor.units(c.observation_home_rad[i])?;
                buses[b].push(motor);
            }
        }
        ensure!(seen.len() == 19, "missing HTD servo");
        let t = &f.timing;
        let positive = |v: f64| v.is_finite() && v > 0.;
        ensure!(
            ROLES
                .iter()
                .all(|r| t.max_position_age_s.get(*r).is_some_and(|v| positive(*v)))
                && [
                    t.max_imu_age_s,
                    t.command_timeout_s,
                    t.max_cycle_overrun_s,
                    t.max_health_age_s,
                    t.health_poll_interval_s,
                    t.max_tilt_rad
                ]
                .into_iter()
                .all(positive)
                && t.command_timeout_s > PERIOD
                && t.max_tilt_rad < std::f64::consts::FRAC_PI_2,
            "invalid timing configuration"
        );
        f.imu.validate(&f.spi)?;
        let mut standing = c.observation_home_rad;
        let pose_path = path.with_file_name("standing_pose.json");
        if pose_path.try_exists()? {
            let p: Pose = serde_json::from_slice(&fs::read(pose_path)?)?;
            ensure!(
                p.version == 1 && p.model_sha256 == c.model_sha256 && p.joint_rad.len() == 21,
                "wrong standing pose model"
            );
            for (i, name) in c.actuator_names.iter().enumerate() {
                let value = *p.joint_rad.get(name).context("missing standing joint")?;
                ensure!(
                    (c.lower_rad[i] as f64..=c.upper_rad[i] as f64).contains(&value),
                    "standing pose out of range"
                );
                standing[i] = value as f32;
            }
        }
        let hardware = Self {
            ports: ROLES.map(|r| f.boards[r].port.clone()),
            buses,
            timing: f.timing,
            imu: f.imu,
            spi: f.spi,
            standing,
        };
        hardware.units(standing)?;
        Ok(hardware)
    }

    pub fn units(&self, target: Joints) -> Result<Units> {
        let mut units = [0; 19];
        for m in self.buses.iter().flatten() {
            units[m.index] = m.units(target[m.index])?;
        }
        Ok(units)
    }
}

#[cfg(test)]
pub(crate) fn fixture() -> Contract {
    let names = include_str!("../../wr2/descriptions/wr2/actuator_order.txt")
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
        .map(String::from)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let xml =
        roxmltree::Document::parse(include_str!("../../wr2/descriptions/wr2/wr2.xml")).unwrap();
    let mut c = Contract {
        layout_id: "wr2_paper_euler_v1".into(),
        actuator_names: names,
        active_indices: LEGS,
        observation_home_rad: [0.; 21],
        action_center_rad: [0.; 21],
        lower_rad: [0.; 21],
        upper_rad: [0.; 21],
        control_period_s: PERIOD,
        normalization_scale: 0.83060336,
        gait_cycle_s: 0.6,
        history_frames: 15,
        heading_observation: true,
        training_action_delay_steps: 1,
        action_scale_rad: 0.25,
        command_lower: [-0.08, -0.08, -0.6],
        command_upper: [0.16, 0.08, 0.6],
        command_resolution_rad: 0.0041887902,
        max_target_step_rad: 27. * 0.0041887902,
        sensor_to_torso_quat_wxyz: [1., 0., 0., 0.],
        temperature_shutdown_c: 80.,
        voltage_range_v: [9.6, 12.6],
        model_sha256: digest(include_bytes!("../../wr2/descriptions/wr2/wr2_mjx.xml")),
    };
    for (i, name) in c.actuator_names.iter().enumerate() {
        let mut q = xml
            .descendants()
            .find(|n| n.has_tag_name("joint") && n.attribute("name") == Some(name))
            .unwrap()
            .attribute("range")
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap());
        c.lower_rad[i] = q.next().unwrap();
        c.upper_rad[i] = q.next().unwrap();
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contract_rejects_drift_and_nonfinite_commands() -> Result<()> {
        let mut c = fixture();
        c.validate()?;
        assert!(c.command([0., f32::NAN, 0.]).is_err());
        assert!(c.command([0.17, 0., 0.]).is_err());
        c.active_indices.swap(0, 1);
        assert!(c.validate().is_err());
        c.active_indices = LEGS;
        c.lower_rad[4] -= 0.001;
        assert!(c.validate().is_err());
        c = fixture();
        c.model_sha256.clear();
        assert!(c.validate().is_err());
        Ok(())
    }
    #[test]
    fn shared_direction_and_numpy_rounding() -> Result<()> {
        let motor = Motor {
            id: 4,
            index: 4,
            zero: 500.,
            scale: -0.125,
            low: 101,
            high: 899,
        };
        assert_eq!(motor.units(0.0625)?, 500);
        assert_eq!(motor.units(0.1875)?, 498);
        assert_eq!(motor.units(motor.radians(123))?, 123);
        assert_eq!(motor.units(50.)?, 101);
        assert!(motor.units(f32::NAN).is_err());
        Ok(())
    }
}
