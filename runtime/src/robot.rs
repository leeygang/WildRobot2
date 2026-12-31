//! Hardware observation, command validation and the ideal-following mock.
pub mod delivery;
pub mod supported;
use crate::{
    config::{Contract, Hardware, Joints, PERIOD, ROLES, Units},
    imu::{Imu, Sample, multiply},
    policy::{Observation, euler},
    worker::{Delivery, Feedback, Startup, WalkLimits, Workers},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    sync::{Arc, atomic::AtomicBool},
    time::Instant,
};

#[derive(Clone, Copy, Serialize)]
pub struct Diagnostics {
    #[serde(skip)]
    startup: Startup,
    pub servos: [Feedback; 19],
    pub imu: Sample,
    pub delivery: [Option<Delivery>; 3],
}

#[derive(Clone, Copy, Serialize)]
pub struct Snapshot {
    pub observation_time_s: f64,
    #[serde(flatten)]
    pub observation: Observation,
    #[serde(skip)]
    pub hardware: Option<Diagnostics>,
}

pub struct ValidatedCommand {
    target: Joints,
    units: Option<Units>,
    expires: f64,
    walk: Option<WalkLimits>,
}

impl ValidatedCommand {
    pub fn target(&self) -> Joints {
        self.target
    }
    pub fn units(&self) -> Option<Units> {
        self.units
    }
}

pub trait RobotBackend {
    fn snapshot(&mut self) -> Result<Snapshot>;
    fn arm_requested(&self) -> bool;
    fn arm(&mut self, hold: ValidatedCommand) -> Result<()>;
    fn submit(&mut self, command: ValidatedCommand) -> Result<Option<u64>>;
    fn close(&mut self, drain: bool) -> Result<()>;
}

pub struct Mock {
    current: Snapshot,
    armed: bool,
}
impl Mock {
    pub fn new(home: Joints) -> Self {
        Self {
            armed: false,
            current: Snapshot {
                observation_time_s: 0.,
                hardware: None,
                observation: Observation {
                    joint_position_rad: home,
                    joint_velocity_rad_s: [0.; 21],
                    torso_quat_wxyz: [1., 0., 0., 0.],
                    gyro_rad_s: [0.; 3],
                },
            },
        }
    }
}
impl RobotBackend for Mock {
    fn arm_requested(&self) -> bool {
        self.armed
    }
    fn snapshot(&mut self) -> Result<Snapshot> {
        Ok(self.current)
    }
    fn arm(&mut self, hold: ValidatedCommand) -> Result<()> {
        self.current.observation.joint_position_rad = hold.target;
        self.armed = true;
        Ok(())
    }
    fn submit(&mut self, command: ValidatedCommand) -> Result<Option<u64>> {
        ensure!(self.armed, "mock not armed");
        let q = &mut self.current.observation;
        q.joint_velocity_rad_s =
            std::array::from_fn(|i| (command.target[i] - q.joint_position_rad[i]) / PERIOD as f32);
        q.joint_position_rad = command.target;
        self.current.observation_time_s += PERIOD;
        Ok(None)
    }
    fn close(&mut self, _: bool) -> Result<()> {
        self.armed = false;
        Ok(())
    }
}

pub struct Real<'a> {
    h: &'a Hardware,
    home: Joints,
    origin: Instant,
    zero_yaw: Option<f32>,
    imu: Imu,
    buses: Workers,
    startup: Startup,
    walk_ready: bool,
    imu_fault: Option<String>,
}

impl<'a> Real<'a> {
    pub fn open(
        h: &'a Hardware,
        c: &Contract,
        origin: Instant,
        stop: Arc<AtomicBool>,
        read_only: bool,
    ) -> Result<Self> {
        ensure!(
            read_only || h.timing.qualified && h.imu.calibrated(h.spi),
            "hardware timing or IMU unqualified"
        );
        let startup = if read_only {
            Startup::ReadOnly
        } else {
            Startup::RequireOff
        };
        Self::connect(h, c, origin, stop, startup)
    }

    // The delivery fixture must establish the timing evidence before general
    // arming is possible. Keep access private to this module and its test.
    fn connect(
        h: &'a Hardware,
        c: &Contract,
        origin: Instant,
        stop: Arc<AtomicBool>,
        startup: Startup,
    ) -> Result<Self> {
        let imu = Imu::open(h.imu.clone(), h.spi, origin, stop.clone())?;
        let buses = Workers::open(h, origin, stop, startup)?;
        Ok(Self {
            h,
            origin,
            home: c.observation_home_rad,
            zero_yaw: None,
            imu,
            buses,
            startup,
            walk_ready: false,
            imu_fault: None,
        })
    }
}

impl RobotBackend for Real<'_> {
    fn arm_requested(&self) -> bool {
        self.buses.arm_requested()
    }
    fn snapshot(&mut self) -> Result<Snapshot> {
        let (servos, delivery) = self.buses.snapshot()?;
        let imu = self.imu.sample()?;
        let now = self.origin.elapsed().as_secs_f64();
        let yaw = *self.zero_yaw.get_or_insert(euler(imu.quaternion)?[2]);
        let (sin, cos) = (-0.5 * yaw).sin_cos();
        let mut observation = Observation {
            joint_position_rad: self.home,
            joint_velocity_rad_s: [0.; 21],
            torso_quat_wxyz: multiply([cos, 0., 0., sin], imu.quaternion)?,
            gyro_rad_s: imu.gyro,
        };
        for (role, motors) in ROLES.iter().zip(&self.h.buses) {
            for m in motors {
                let v = servos[m.index];
                if let Some(value) = v.position {
                    observation.joint_position_rad[m.index] = m.radians(value);
                    if !self.walk_ready
                        || now - v.position_s <= self.h.timing.max_position_age_s[*role]
                    {
                        observation.joint_velocity_rad_s[m.index] =
                            (m.scale * v.velocity_units_s) as f32;
                    }
                } else {
                    ensure!(
                        self.startup == Startup::ReadOnly
                            || !self.buses.startup_findings.is_empty(),
                        "waiting for position from ID {}",
                        m.id
                    );
                }
            }
        }
        Ok(Snapshot {
            observation_time_s: now,
            observation,
            hardware: Some(Diagnostics {
                startup: self.startup,
                servos,
                delivery,
                imu,
            }),
        })
    }
    fn arm(&mut self, hold: ValidatedCommand) -> Result<()> {
        ensure!(
            self.startup != Startup::ReadOnly
                && (self.h.timing.qualified || self.walk_ready)
                && self.h.imu.calibrated(self.h.spi),
            "read-only or unqualified hardware"
        );
        ensure!(
            self.origin.elapsed().as_secs_f64() < hold.expires,
            "stale arming snapshot"
        );
        self.buses.arm(hold.units.context("missing hold")?)
    }
    fn submit(&mut self, cmd: ValidatedCommand) -> Result<Option<u64>> {
        ensure!(self.startup != Startup::ReadOnly, "read-only session");
        Ok(Some(self.buses.submit(
            cmd.units.context("missing calibrated target")?,
            cmd.expires,
            cmd.walk,
        )?))
    }
    fn close(&mut self, drain: bool) -> Result<()> {
        let final_delivery = if drain { self.buses.drain() } else { Ok(()) };
        let release = self.buses.close();
        if self.walk_ready && release.is_ok() && self.buses.verified_off().iter().all(|x| *x) {
            std::thread::sleep(std::time::Duration::from_secs(1));
        }
        let imu = self.imu.close();
        // Preserve the acquisition error even when the bus release also failed.
        self.imu_fault = imu.as_ref().err().map(|e| format!("{e:#}"));
        release?;
        imu?;
        final_delivery
    }
}

pub fn check_snapshot(
    snapshot: &Snapshot,
    h: Option<&Hardware>,
    c: &Contract,
    armed: bool,
    read_only: bool,
) -> Result<()> {
    if let Some(reason) = feedback_delay(snapshot, h, c, armed, read_only, false)? {
        anyhow::bail!(reason);
    }
    Ok(())
}

// A late sample can be replaced. Still check every motor for faults on this
// snapshot so waiting on one encoder cannot hide a loss of torque elsewhere.
fn feedback_delay(
    snapshot: &Snapshot,
    h: Option<&Hardware>,
    c: &Contract,
    armed: bool,
    read_only: bool,
    isolate: bool,
) -> Result<Option<String>> {
    let obs = &snapshot.observation;
    obs.validate()?;
    let Some(d) = snapshot.hardware else {
        return Ok(None);
    };
    let h = h.context("no calibration for hardware feedback")?;
    let t = &h.timing;
    let now = snapshot.observation_time_s;
    let fresh = |stamp: f64, limit: f64| (0.0..=limit).contains(&(now - stamp));
    let imu_limit = t.max_imu_age_s.min(0.05);
    let mut delay = None;
    for stamp in [d.imu.gyro_s, d.imu.quaternion_s] {
        ensure!(stamp.is_finite() && stamp <= now, "invalid IMU timestamp");
        if !fresh(stamp, imu_limit) {
            delay = Some(format!(
                "stale IMU feedback, age {:.2} ms, limit {:.0} ms",
                (now - stamp) * 1000.,
                imu_limit * 1000.
            ));
            break;
        }
    }
    if read_only {
        return Ok(delay);
    }
    ensure!((obs.tilt()? as f64) < t.max_tilt_rad, "torso tilt exceeded");
    for (b, motors) in h.buses.iter().enumerate() {
        let mut late = 0;
        for m in motors {
            let f = d.servos[m.index];
            ensure!(
                f.position.is_some() && f.position_s.is_finite() && f.position_s <= now,
                "missing or invalid encoder on ID {}",
                m.id
            );
            let limit = t.max_position_age_s[ROLES[b]];
            if !fresh(f.position_s, limit) {
                late += 1;
                ensure!(
                    !isolate || now < f.position_s + limit + t.command_timeout_s,
                    "sustained encoder loss on {} ID {}",
                    ROLES[b],
                    m.id
                );
            }
            if delay.is_none() && !fresh(f.position_s, limit) && (!isolate || late > 1) {
                delay = Some(format!(
                    "stale encoder on ID {} ({} / {}), age {:.2} ms, limit {:.0} ms, total missed reads {}, last completed bus sequence {}",
                    m.id,
                    c.actuator_names[m.index],
                    ROLES[b],
                    (now - f.position_s) * 1000.,
                    limit * 1000.,
                    f.misses,
                    d.delivery[b]
                        .map_or_else(|| "none".to_string(), |batch| batch.sequence.to_string())
                ));
            }
            ensure!(
                [f.health_s[0], f.health_s[2]]
                    .iter()
                    .all(|&stamp| fresh(stamp, t.max_health_age_s)),
                "stale health on ID {}",
                m.id
            );
            let [Some(temp), voltage, Some(torque)] = f.health else {
                anyhow::bail!("missing health on ID {}", m.id)
            };
            ensure!(
                (temp as f32) < c.temperature_shutdown_c,
                "overtemperature ID {} ({}), {temp} C at limit {} C or higher",
                m.id,
                c.actuator_names[m.index],
                c.temperature_shutdown_c
            );
            // The separate general runner retains its original qualification contract.
            if d.startup == Startup::RequireOff {
                ensure!(
                    fresh(f.health_s[1], t.max_health_age_s),
                    "stale voltage on ID {}",
                    m.id
                );
                let mv = voltage.context("missing voltage")?;
                ensure!(
                    (c.voltage_range_v[0]..=c.voltage_range_v[1]).contains(&(mv as f32 / 1000.)),
                    "voltage out of range on ID {}: {mv} mV",
                    m.id
                );
            }
            ensure!(
                torque == u16::from(armed),
                "unexpected torque on ID {} ({}), expected {}, observed {torque}",
                m.id,
                c.actuator_names[m.index],
                u16::from(armed)
            );
        }
    }
    Ok(delay)
}

pub fn validate_command(
    c: &Contract,
    h: Option<&Hardware>,
    snapshot: &Snapshot,
    previous: Joints,
    target: Joints,
    start: f64,
    supported: bool,
) -> Result<ValidatedCommand> {
    for i in 0..21 {
        ensure!(
            (c.lower_rad[i]..=c.upper_rad[i]).contains(&target[i])
                && (previous[i] - target[i]).abs() <= c.max_target_step_rad as f32 + 1e-7,
            "target or slew outside limits on {}",
            c.actuator_names[i]
        );
    }
    let units = if let Some(build) = h {
        let u = build.units(target)?;
        let prev = build.units(previous)?;
        for i in 0..19 {
            ensure!(
                u[i].abs_diff(prev[i]) as f64 * c.command_resolution_rad
                    <= c.max_target_step_rad + 1e-7,
                "unsafe servo delta for {}",
                c.actuator_names[i]
            );
        }
        Some(u)
    } else {
        None
    };
    Ok(timed_command(
        h,
        snapshot,
        target,
        units,
        start,
        supported,
        (c.max_target_step_rad / c.command_resolution_rad).round() as u16,
    ))
}

// Both normal joint targets and the encoder-space zero ramp use the same
// sensor freshness, command watchdog and per-bus dispatch limits.
fn timed_command(
    h: Option<&Hardware>,
    snapshot: &Snapshot,
    target: Joints,
    units: Option<Units>,
    start: f64,
    supported: bool,
    step: u16,
) -> ValidatedCommand {
    let mut expires = start + PERIOD + 0.005;
    let mut walk = None;
    if let Some(build) = h {
        if let Some(d) = snapshot.hardware {
            let t = &build.timing;
            let imu_expiry = d.imu.gyro_s.min(d.imu.quaternion_s) + t.max_imu_age_s.min(0.05);
            if supported {
                // IMU and health are common to a decision. Each encoder only
                // authorizes movement of its own joint until its deadline.
                expires = imu_expiry.min(start + t.command_timeout_s);
                let mut fresh_until = [0.; 19];
                for (role, motors) in ROLES.iter().zip(&build.buses) {
                    let limit = t.max_position_age_s[*role];
                    for m in motors {
                        let f = d.servos[m.index];
                        fresh_until[m.index] = f.position_s + limit;
                        expires = expires
                            .min(fresh_until[m.index] + t.command_timeout_s)
                            .min(f.health_s[0].min(f.health_s[2]) + t.max_health_age_s);
                    }
                }
                walk = Some(WalkLimits {
                    fresh_until,
                    expires,
                    step,
                });
            } else {
                expires = (start + PERIOD + t.max_cycle_overrun_s).min(imu_expiry);
            }
        }
    }
    ValidatedCommand {
        target,
        units,
        expires,
        walk,
    }
}

/// Guarded output for the attended walking profile, shared with trace replay.
pub struct WalkGuard {
    pub last: Units,
    resuming: [bool; 19],
}
impl WalkGuard {
    pub fn new(last: Units) -> Self {
        Self {
            last,
            resuming: [false; 19],
        }
    }
    pub fn guard(&mut self, requested: Units, stale: [bool; 19], step: u16) -> Result<Units> {
        for i in 0..19 {
            if stale[i] {
                self.resuming[i] = true;
                continue;
            }
            let delta = requested[i].abs_diff(self.last[i]);
            if self.resuming[i] && delta > step {
                self.last[i] = if self.last[i] < requested[i] {
                    self.last[i] + step
                } else {
                    self.last[i] - step
                };
            } else {
                ensure!(delta <= step, "unsafe walking command step at joint {i}");
                self.resuming[i] = false;
                self.last[i] = requested[i];
            }
        }
        Ok(self.last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn late_joint_holds_then_resumes_with_limited_steps() -> Result<()> {
        let mut guard = WalkGuard::new([500; 19]);
        let mut stale = [false; 19];
        stale[4] = true;
        let mut requested = [508; 19];
        requested[4] = 536;
        let u = guard.guard(requested, stale, 13)?;
        assert_eq!(u[4], 500);
        assert_eq!(u[5], 508);
        assert_eq!(guard.guard(requested, [false; 19], 13)?[4], 513);
        assert_eq!(guard.guard(requested, [false; 19], 13)?[4], 526);
        assert_eq!(guard.guard(requested, [false; 19], 13)?[4], 536);
        requested[4] = 501;
        assert!(guard.guard(requested, [false; 19], 13).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod safety_tests {
    use super::*;
    use crate::config::{Motor, Timing, fixture};

    pub(super) fn setup() -> (Contract, Hardware, Snapshot) {
        let c = fixture();
        let mut buses: [Vec<Motor>; 3] = Default::default();
        for i in 0..19 {
            let b = match i {
                4..=9 => 0,
                13..=18 => 1,
                _ => 2,
            };
            buses[b].push(Motor {
                index: i,
                id: i as u8,
                zero: 500.,
                scale: c.command_resolution_rad,
                low: 0,
                high: 1000,
            });
        }
        let hardware = Hardware {
            buses,
            ports: Default::default(),
            standing: [0.; 21],
            timing: Timing {
                qualified: false,
                command_timeout_s: 0.1,
                max_imu_age_s: 0.05,
                max_health_age_s: 5.,
                max_position_age_s: ROLES.map(|r| (r.to_string(), 0.1)).into(),
                health_poll_interval_s: 1.,
                max_cycle_overrun_s: 0.005,
                max_tilt_rad: 0.5,
            },
            imu: Default::default(),
            spi: crate::imu::SpiConfig::Icm {
                bus: 0,
                device: 0,
                mode: 3,
                baudrate: 1000000,
                int_pin: None,
            },
        };
        let mut snapshot = Mock::new([0.; 21]).current;
        snapshot.observation_time_s = 10.;
        snapshot.hardware = Some(Diagnostics {
            startup: Startup::RequireOff,
            imu: Sample {
                quaternion: [1., 0., 0., 0.],
                gyro: [0.; 3],
                accel_m_s2: None,
                quaternion_s: 9.99,
                gyro_s: 9.99,
                count: 1,
                max_sample_gap_s: 0.005,
            },
            servos: [Feedback {
                position: Some(500),
                position_s: 9.99,
                health: [Some(30), Some(11800), Some(1)],
                health_s: [9.; 3],
                ..Default::default()
            }; 19],
            delivery: [None; 3],
        });
        (c, hardware, snapshot)
    }
    #[test]
    fn rejects_stale_feedback_faults_and_tilt() -> Result<()> {
        let (c, h, s) = setup();
        let check = |sample: &Snapshot| check_snapshot(sample, Some(&h), &c, true, false);
        check(&s)?;
        for (i, value) in [(0, 80), (1, 9300), (1, 12700), (2, 0)] {
            let mut bad = s;
            bad.hardware.as_mut().unwrap().servos[13].health[i] = Some(value);
            assert!(check(&bad).is_err());
        }
        let mut stale = s;
        stale.hardware.as_mut().unwrap().servos[4].position_s = 9.89;
        let reason = check(&stale).unwrap_err().to_string();
        assert!(reason.contains("ID 4") && reason.contains("left_leg"));
        assert!(reason.contains("age 110.00 ms, limit 100 ms"));
        assert!(reason.contains("last completed bus sequence none"));
        check_snapshot(&stale, Some(&h), &c, false, true)?;
        let mut stale = s;
        stale.hardware.as_mut().unwrap().imu.gyro_s = 9.949;
        assert!(check(&stale).is_err());
        let mut tilted = s;
        tilted.observation.torso_quat_wxyz = [0.9, 0.4, 0., 0.];
        assert!(check(&tilted).is_err());
        assert!(check_snapshot(&s, Some(&h), &c, false, false).is_err());
        Ok(())
    }

    #[test]
    fn supported_budget_allows_a_late_tick_only_with_valid_inputs() -> Result<()> {
        let (c, h, mut s) = setup();
        let expiry = |s: &Snapshot| {
            validate_command(&c, Some(&h), s, [0.; 21], [0.; 21], 10., true).map(|cmd| cmd.expires)
        };
        assert!((expiry(&s)? - 10.04).abs() < 1e-8);
        s.hardware.as_mut().unwrap().servos[17].position_s = 9.91;
        assert!((expiry(&s)? - 10.04).abs() < 1e-8);
        let bounds = validate_command(&c, Some(&h), &s, [0.; 21], [0.; 21], 10., true)?
            .walk
            .unwrap();
        assert!((bounds.fresh_until[17] - 10.01).abs() < 1e-8);
        s.hardware.as_mut().unwrap().imu.quaternion_s = 9.955;
        assert!((expiry(&s)? - 10.005).abs() < 1e-8);
        let mut bad = [0.; 21];
        bad[4] = 0.12;
        assert!(validate_command(&c, Some(&h), &s, [0.; 21], bad, 10., true).is_err());
        Ok(())
    }

    #[test]
    fn bounds_and_expiration_before_dispatch() -> Result<()> {
        let (c, h, s) = setup();
        let validate = |q| validate_command(&c, Some(&h), &s, [0.; 21], q, 10., false);
        assert_eq!(validate([0.; 21])?.units(), Some([500; 19]));
        let mut bad = [0.; 21];
        bad[4] = 0.12;
        assert!(validate(bad).is_err());
        bad[4] = f32::NAN;
        assert!(validate(bad).is_err());
        bad[4] = 0.;
        bad[7] = 0.001;
        assert!(validate(bad).is_err());
        let mut old = s;
        old.hardware.as_mut().unwrap().imu.gyro_s = 9.955;
        let cmd = validate_command(&c, Some(&h), &old, [0.; 21], [0.; 21], 10., false)?;
        assert!((cmd.expires - 10.005).abs() < 1e-8);
        Ok(())
    }
}
