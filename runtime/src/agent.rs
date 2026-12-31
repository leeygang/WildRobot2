use crate::{
    config::{Contract, Hardware, Joints, PERIOD},
    policy::Walk,
    robot::{RobotBackend, Snapshot, check_snapshot, supported, validate_command},
    telemetry::{Log, Tick},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Stand,
    Walk,
    ReadOnly,
    PreviewWalk,
    PreviewStand,
    SupportedWalk,
}

pub struct Agent<'a> {
    pub policy: Walk,
    pub command: [f32; 3],
    pub mode: Mode,
    pub steps: usize,
    pub home: Joints,
    pub hardware: Option<&'a Hardware>,
    pub realtime: bool,
    pub origin: Instant,
    pub stop: &'a AtomicBool,
    pub log: &'a Log,
}

impl Agent<'_> {
    pub fn run(&mut self, robot: &mut impl RobotBackend) -> Result<()> {
        let read_only = self.mode == Mode::ReadOnly;
        let result = self.execute(robot);
        let end = self.now();
        if result.is_err() && self.mode == Mode::SupportedWalk && self.realtime {
            // Request release first. A stalled USB driver may delay close() for
            // seconds, so alert the operator before waiting for the workers.
            self.stop.store(true, Ordering::Release);
            if robot.arm_requested() {
                let _ = self.log.event(json!({
                    "event":"walk_warning", "kind":"release_pending", "time_s":end,
                    "reason":"Trial stopped. Support WR2 and cut servo power. Torque release is not yet confirmed."
                }));
            }
        }
        let shutdown = robot.close(result.is_ok() && !read_only);
        if let Err(e) = &result {
            let _ = self
                .log
                .event(json!({"event":"fault","time_s":end,"reason":e.to_string()}));
        }
        if let Err(e) = shutdown {
            let _ = self.log.event(
                json!({"event":"shutdown_fault","time_s":self.now(),"reason":e.to_string()}),
            );
            if let Err(fault) = result {
                anyhow::bail!("Trial stopped: {fault:#}\nShutdown also failed: {e:#}");
            }
            anyhow::bail!("Control sequence finished. Shutdown failed: {e:#}");
        }
        if result.is_ok() {
            self.log.event(json!({"event":"complete","time_s":end}))?;
        }
        self.log
            .event(json!({"event":"disabled","time_s":self.now()}))?;
        result
    }

    fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    pub(crate) fn ready(&self, robot: &mut impl RobotBackend) -> Result<Snapshot> {
        let start = Instant::now();
        loop {
            ensure!(!self.stop.load(Ordering::Acquire), "startup stopped");
            let result = robot.snapshot().and_then(|s| {
                check_snapshot(
                    &s,
                    self.hardware,
                    &self.policy.c,
                    false,
                    self.mode == Mode::ReadOnly,
                )?;
                Ok(s)
            });
            if result.is_ok() || start.elapsed() >= Duration::from_secs(5) {
                return result;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn execute(&mut self, robot: &mut impl RobotBackend) -> Result<()> {
        let read_only = self.mode == Mode::ReadOnly;
        let preview = matches!(self.mode, Mode::PreviewWalk | Mode::PreviewStand);
        let supported = self.mode == Mode::SupportedWalk;
        let stand = matches!(self.mode, Mode::Stand | Mode::PreviewStand);
        let c = &self.policy.c;
        c.command(self.command)?;
        ensure!(
            self.steps > 0 && (!stand || self.command == [0.; 3]),
            "invalid trial length or standing command"
        );
        let initial = self.ready(robot)?;
        let measured = initial.observation.joint_position_rad;
        let zero = if supported {
            Some(supported::ZeroRamp::from_snapshot(
                self.hardware.context("missing hardware")?,
                c,
                &initial,
            )?)
        } else {
            None
        };
        let start_pose = match &zero {
            Some(ramp) => ramp.point(0).0,
            None => std::array::from_fn(|i| measured[i].clamp(c.lower_rad[i], c.upper_rad[i])),
        };
        let ramp = (2. * c.normalization_scale / PERIOD).ceil() as usize;
        let hold = (5. * c.normalization_scale / PERIOD).ceil() as usize;
        let prep = if supported {
            supported::PREP
        } else if read_only || preview {
            0
        } else if stand {
            ramp
        } else {
            ramp.checked_add(hold)
                .context("preparation duration overflow")?
        };
        let post = if self.mode == Mode::PreviewWalk || supported {
            125
        } else {
            0
        };
        let mut previous = start_pose;
        let mut previous_start: Option<f64> = None;
        let total = prep
            .checked_add(self.steps)
            .and_then(|n| n.checked_add(post))
            .context("trial length overflow")?;
        self.log.event(
            json!({"event":"start","read_only":read_only,"stand_only":stand,
            "contract":c.layout_id,"action_delay_steps":self.policy.delay,
            "supported_walk":supported,"physical":self.realtime,
            "control_period_s":PERIOD,"actuator_names":c.actuator_names,
            "tempo_divisor":self.policy.tempo,"max_steps":self.steps,
            "zero_start_units":zero.as_ref().map(|r| r.point(0).1),
            "initial_position_units":initial.hardware.map(|d| d.servos.map(|s| s.position)),
            "model_sha256":c.model_sha256,"preview":preview,"standing_target":self.home,"initial_target":start_pose,"total_ticks":total}),
        )?;
        if !read_only {
            let hold = match &zero {
                Some(ramp) => ramp.command(0, &initial, initial.observation_time_s),
                None => validate_command(
                    c,
                    self.hardware,
                    &initial,
                    measured,
                    start_pose,
                    initial.observation_time_s,
                    false,
                )?,
            };
            ensure!(
                !self.stop.load(Ordering::Acquire),
                "cancelled before arming"
            );
            robot.arm(hold)?;
        }
        let mut stability = supported::Stationary::default();
        let mut monitor = supported::WalkMonitor::default();
        let mut index = 0;
        while index < total {
            ensure!(!self.stop.load(Ordering::Acquire), "session interrupted");
            let start = self.now();
            let interval = previous_start.replace(start).map(|prior| start - prior);
            if self.realtime
                && !supported
                && let (Some(h), Some(dt)) = (self.hardware, interval)
            {
                ensure!(dt < h.timing.command_timeout_s, "control loop stalled");
            }
            let feedback = if supported && self.realtime {
                let h = self.hardware.context("missing hardware")?;
                let fresh = robot.snapshot()?;
                if !monitor.check(&fresh, h, &self.policy.c, |event| self.log.event(event))? {
                    // No usable attitude or no coherent leg state. Keep sampling
                    // on schedule without advancing the actor or refreshing a command.
                    let remaining = PERIOD - (self.now() - start);
                    if remaining > 0. {
                        thread::sleep(Duration::from_secs_f64(remaining));
                    }
                    continue;
                }
                // The bus owners check elapsed time since submission. A long
                // tick interval alone does not mean a command expired.
                if let Some(dt) = interval
                    && dt >= h.timing.command_timeout_s
                {
                    self.log.event(json!({"event":"walk_warning","kind":"tick_interval",
                        "time_s":start,"tick":index,"elapsed_s":dt,
                        "reason":format!("Tick {index} started {:.2} ms after the previous tick. Feedback refreshed.", dt * 1000.)}))?;
                }
                fresh
            } else {
                let feedback = robot.snapshot()?;
                check_snapshot(
                    &feedback,
                    self.hardware,
                    &self.policy.c,
                    !read_only,
                    read_only,
                )?;
                feedback
            };
            let after_read = self.now();
            if supported && self.realtime {
                stability.check(index, &feedback, self.hardware.context("missing hardware")?)?;
            }
            let homing = zero
                .as_ref()
                .filter(|_| index < supported::ZERO_TICKS)
                .map(|r| r.command(index + 1, &feedback, start));
            let (state, target, output) = if let Some(cmd) = &homing {
                ("zero", cmd.target(), None)
            } else if supported && index < prep {
                let (stage, q) = supported::prepare(&self.policy.c, start_pose, self.home, index);
                (stage, q, None)
            } else if index < prep || stand {
                let q = prepare(&self.policy.c, start_pose, self.home, previous, index);
                (if index < prep { "prepare" } else { "stand" }, q, None)
            } else if index < prep + self.steps {
                if index == prep {
                    let q = if read_only || preview {
                        self.policy.c.quantize(self.home)
                    } else {
                        previous
                    };
                    self.policy.reset(q);
                }
                let out = self.policy.step(&feedback.observation, self.command)?;
                (
                    if read_only {
                        "disabled"
                    } else if preview || supported {
                        "walk"
                    } else {
                        "active"
                    },
                    out.target_rad,
                    Some(out),
                )
            } else {
                let n = index - prep - self.steps;
                if n < 25 {
                    ("return_stand", returning(&self.policy, self.home, n), None)
                } else {
                    ("hold_stand", self.policy.c.quantize(self.home), None)
                }
            };
            let inferred = self.now();
            let mut sequence = None;
            let mut target_units = None;
            if !read_only {
                let cmd = match homing {
                    Some(cmd) => cmd,
                    None => validate_command(
                        &self.policy.c,
                        self.hardware,
                        &feedback,
                        previous,
                        target,
                        start,
                        supported,
                    )?,
                };
                if supported
                    && self.realtime
                    && let Some(out) = &output
                {
                    monitor.report_limits(
                        &self.policy.c,
                        index,
                        out.requested_rad,
                        target,
                        |event| self.log.event(event),
                    )?;
                }
                target_units = cmd.units();
                ensure!(
                    !self.stop.load(Ordering::Acquire),
                    "interrupted before submission"
                );
                sequence = robot.submit(cmd)?;
                previous = target;
            }
            let submitted = self.now();
            self.log.tick(Tick {
                event: "tick",
                index,
                state,
                command: if supported && output.is_none() {
                    [0.; 3]
                } else {
                    self.command
                },
                time_s: start,
                feedback,
                read_s: after_read - start,
                inference_s: inferred - after_read,
                submit_s: submitted - inferred,
                sequence,
                target_units,
                target_rad: output.is_none().then_some(target),
                output,
            })?;
            if self.realtime {
                let h = self.hardware.context("missing timing configuration")?;
                let elapsed = self.now() - start;
                let budget = PERIOD + h.timing.max_cycle_overrun_s;
                if !read_only && elapsed > budget {
                    ensure!(supported, "control deadline exceeded");
                    self.log
                        .event(json!({"event":"walk_warning","kind":"control_period",
                        "time_s":start,"tick":index,"elapsed_s":elapsed,"budget_s":budget,
                        "reason":format!("Tick {index} took {:.2} ms (budget {:.0} ms).",
                            elapsed * 1000., budget * 1000.)}))?;
                }
                if elapsed < PERIOD {
                    thread::sleep(Duration::from_secs_f64(PERIOD - elapsed));
                }
            }
            index += 1;
        }
        Ok(())
    }
}

pub fn prepare(
    c: &Contract,
    start: Joints,
    home: Joints,
    previous: Joints,
    index: usize,
) -> Joints {
    let ramp = (2. * c.normalization_scale / PERIOD).ceil();
    let fraction = ((index + 1) as f64 / ramp).min(1.) as f32;
    let limit = c.max_target_step_rad as f32;
    std::array::from_fn(|i| {
        let request = start[i] + fraction * (home[i] - start[i]);
        let step = (request - previous[i]).clamp(-limit, limit);
        (previous[i] + step).clamp(c.lower_rad[i], c.upper_rad[i])
    })
}

pub fn returning(w: &Walk, home: Joints, index: usize) -> Joints {
    let u = ((index + 1) as f64 / 25.).min(1.);
    let a = (u * u * (3. - 2. * u)) as f32;
    w.c.quantize(std::array::from_fn(|i| {
        w.previous[i] + a * (home[i] - w.previous[i])
    }))
}
