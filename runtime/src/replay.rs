//! Offline parity check. This module never opens a device or grants permission to arm.
use crate::{
    agent::{prepare, returning},
    config::{Contract, Hardware, Joints, ROLES, Units},
    policy::{Observation, Output, Walk},
    robot::{WalkGuard, supported},
};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
};

fn compare(tick: &Value, key: &str, actual: &[f32]) -> Result<f32> {
    let expected = tick[key]
        .as_array()
        .with_context(|| format!("missing {key}"))?;
    ensure!(actual.len() == expected.len(), "{key} dimension mismatch");
    let mut max = 0.0f32;
    for (i, (&v, x)) in actual.iter().zip(expected).enumerate() {
        let delta = (v - x.as_f64().context("invalid recorded float")? as f32).abs();
        ensure!(delta <= 1e-5, "{key}[{i}] error {delta} exceeds 1e-5");
        max = max.max(delta);
    }
    Ok(max)
}

fn policy_tick(w: &mut Walk, tick: &Value) -> Result<Output> {
    let obs: Observation = serde_json::from_value(tick.clone())?;
    let cmd = serde_json::from_value(tick["command"].clone())?;
    let out = w.step(&obs, cmd)?;
    compare(tick, "actor_input", &out.actor_input)?;
    compare(tick, "action", &out.action)?;
    compare(tick, "applied_action", &out.applied_action)?;
    compare(tick, "requested_rad", &out.requested_rad)?;
    compare(tick, "target_rad", &out.target_rad)?;
    Ok(out)
}

fn jsonl(path: &Path, c: Contract, model: &[u8]) -> Result<()> {
    let mut lines = BufReader::new(File::open(path)?).lines();
    let header: Value = serde_json::from_str(&lines.next().context("empty recording")??)?;
    ensure!(
        header["event"] == "start" && header["contract"] == c.layout_id,
        "invalid recording"
    );
    let delay = header["action_delay_steps"]
        .as_u64()
        .context("missing action delay")? as usize;
    let mut w = Walk::new(
        c,
        model,
        delay,
        header["tempo_divisor"].as_u64().unwrap_or(1) as usize,
    )?;
    let bounded = header["supported_walk"] == true;
    let config = path.with_file_name("motors.yml");
    let hw = if bounded {
        Some(Hardware::load(&config, &w.c)?)
    } else {
        None
    };
    let home = if let Some(home) = header.get("standing_target") {
        serde_json::from_value(home.clone())?
    } else if config.try_exists()? {
        Hardware::load(&config, &w.c)?.standing
    } else {
        w.c.observation_home_rad
    };
    w.reset(w.c.quantize(home));
    let mut start: Option<Joints> = header
        .get("initial_target")
        .cloned()
        .map(serde_json::from_value)
        .transpose()?;
    // Legacy recordings used model-clipped preparation targets.
    let zero = if bounded && !header["zero_start_units"].is_null() {
        let raw: Units = serde_json::from_value(header["zero_start_units"].clone())?;
        if header["physical"] == true {
            ensure!(
                header["initial_position_units"] == header["zero_start_units"],
                "initial hold differs from measured encoders"
            );
        }
        let ramp = supported::ZeroRamp::new(hw.as_ref().context("missing hardware")?, &w.c, raw)?;
        compare(&header, "initial_target", &ramp.point(0).0)?;
        Some(ramp)
    } else {
        None
    };
    let mut returns = 0usize;
    let mut standing = 0usize;
    let mut count: usize = 0;
    let mut index: usize = 0;
    let mut complete = false;
    let mut previous = None;
    for line in lines {
        let tick: Value = serde_json::from_str(&line?)?;
        match tick["event"].as_str() {
            Some("tick") => {
                ensure!(
                    !complete && tick["index"] == index,
                    "out-of-order tick {index}"
                );
                if bounded {
                    let (stage, command) = supported::expected(index, &w.c);
                    ensure!(tick["state"] == stage, "wrong stage at tick {index}");
                    compare(&tick, "command", &command)?;
                    ensure!(
                        tick.get("actor_input").is_some() == (stage == "walk"),
                        "unexpected actor use at {index}"
                    );
                }
                let homing = zero
                    .as_ref()
                    .filter(|_| index < supported::ZERO_TICKS)
                    .map(|r| r.point(index + 1));
                if let Some((q, _)) = homing {
                    compare(&tick, "target_rad", &q)
                        .with_context(|| format!("zero ramp tick {index}"))?;
                    previous = Some(q);
                } else if tick.get("actor_input").is_some() {
                    if count == 0
                        && let Some(initial) = previous
                    {
                        w.reset(initial);
                    }
                    policy_tick(&mut w, &tick).with_context(|| format!("tick {index}"))?;
                    count += 1;
                } else {
                    let target = match tick["state"].as_str() {
                        _ if bounded && index < supported::PREP => {
                            supported::prepare(
                                &w.c,
                                start.context("missing starting pose")?,
                                home,
                                index,
                            )
                            .1
                        }
                        Some("prepare" | "stand") if count == 0 => {
                            if tick["state"] == "stand" {
                                standing += 1;
                            }
                            let initial = *start.get_or_insert(serde_json::from_value(
                                tick["joint_position_rad"].clone(),
                            )?);
                            prepare(&w.c, initial, home, previous.unwrap_or(initial), index)
                        }
                        Some("return_stand") if count > 0 && returns < 25 => {
                            let q = returning(&w, home, returns);
                            returns += 1;
                            q
                        }
                        Some("hold_stand") if returns == 25 => w.c.quantize(home),
                        _ => anyhow::bail!("missing actor input or invalid phase at {index}"),
                    };
                    compare(&tick, "target_rad", &target)
                        .with_context(|| format!("tick {index}"))?;
                    previous = Some(target);
                }
                if let Some(h) = &hw {
                    let target = if count > 0 && returns == 0 {
                        w.previous
                    } else {
                        previous.context("missing target")?
                    };
                    let units = match homing {
                        Some((_, units)) => units,
                        None => h.units(target)?,
                    };
                    ensure!(
                        tick["target_units"] == serde_json::json!(units),
                        "integer target mismatch at tick {index}"
                    );
                }
                index += 1;
            }
            Some("complete") => complete = true,
            Some("delivery_warning" | "voltage_warning" | "walk_warning") if bounded => (),
            Some("fault" | "shutdown_fault") => anyhow::bail!("recorded fault: {}", tick["reason"]),
            Some("active" | "disabled") => (),
            _ => anyhow::bail!("invalid recording event"),
        }
    }
    ensure!(index > 0 && complete, "incomplete recording");
    if bounded {
        ensure!(
            index == supported::TOTAL && returns == 25 && count == supported::WALK,
            "incomplete supported walk"
        );
    }
    if let Some(expected) = header.get("total_ticks") {
        ensure!(*expected == index, "truncated recording");
    }
    if header["stand_only"] == true {
        ensure!(
            header["max_steps"] == standing && count == 0,
            "incomplete stand"
        );
    } else {
        ensure!(
            header["max_steps"] == count && count > 0,
            "incomplete action sequence"
        );
    }
    println!("Replay matched {count} policy steps across {index} ticks");
    Ok(())
}

fn units(tick: &Value, h: &Hardware) -> Result<Units> {
    let mut u = [0; 19];
    for (b, role) in ROLES.iter().enumerate() {
        let board = tick["target_units"][*role]
            .as_array()
            .context("missing board targets")?;
        ensure!(
            board.len() == h.buses[b].len(),
            "invalid board target count"
        );
        for (v, m) in board.iter().zip(&h.buses[b]) {
            u[m.index] = v
                .as_u64()
                .filter(|x| *x <= 1000)
                .context("invalid servo target")? as u16;
        }
    }
    Ok(u)
}

fn walk(path: &Path, c: Contract, model: &[u8]) -> Result<()> {
    let report: Value = serde_json::from_reader(BufReader::new(File::open(path)?))?;
    let h = Hardware::load(&path.with_file_name("motors.yml"), &c)?;
    let ticks = report["ticks"].as_array().context("missing ticks")?;
    let begin = ticks
        .iter()
        .position(|v| v["phase"] == "walk")
        .context("no walking ticks")?;
    ensure!(
        begin > 0 && ticks[begin - 1]["phase"] == "stand",
        "missing standing handoff"
    );
    let mut guard = WalkGuard::new(units(&ticks[begin - 1], &h)?);
    let tempo = report["tempo_divisor"].as_u64().unwrap_or(1);
    let delay = report["action_delay_steps"]
        .as_u64()
        .context("missing delay")?;
    ensure!(delay == 0, "unexpected transport delay");
    let mut w = Walk::new(c, model, delay as usize, tempo as usize)?;
    w.reset(w.c.quantize(h.standing));
    let mut steps = 0;
    let mut returns = 0;
    let mut hold = 0;
    for (i, tick) in ticks.iter().enumerate().skip(begin) {
        let target = match tick["phase"].as_str() {
            Some("walk") if returns == 0 => {
                steps += 1;
                policy_tick(&mut w, tick)
                    .with_context(|| format!("walk tick {i}"))?
                    .target_rad
            }
            Some("return_stand") if hold == 0 && returns < 25 => {
                let target = returning(&w, h.standing, returns);
                returns += 1;
                target
            }
            Some("hold_stand") if returns == 25 => {
                hold += 1;
                w.c.quantize(h.standing)
            }
            _ => anyhow::bail!("invalid phase at tick {i}"),
        };
        compare(tick, "target_rad", &target).with_context(|| format!("target tick {i}"))?;
        let mut stale = [false; 19];
        for (b, role) in ROLES.iter().enumerate() {
            for (j, m) in h.buses[b].iter().enumerate() {
                let age = tick["buses"][*role]["position_age_s"][j]
                    .as_f64()
                    .context("missing encoder age")?;
                ensure!(age >= 0., "invalid age");
                stale[m.index] = age > h.timing.max_position_age_s[*role];
            }
            ensure!(
                h.buses[b].iter().any(|m| !stale[m.index]),
                "stale {role} at {i}"
            );
        }
        let max = (w.max_step as f64 / w.c.command_resolution_rad).round() as u16;
        let actual = guard.guard(h.units(target)?, stale, max)?;
        let expected = units(tick, &h)?;
        ensure!(
            actual == expected,
            "servo mismatch at tick {i}: {actual:?} vs {expected:?}"
        );
    }
    ensure!(
        steps > 0 && returns == 25 && hold > 0 && report["release_verified"] == true,
        "incomplete walk or unverified release"
    );
    if let Some(n) = report["walk_metrics"]["ticks"].as_u64() {
        ensure!(n == steps, "walking tick count mismatch");
    }
    println!(
        "Replay matched {steps} actor steps and {} sets of 19 integer targets. Recorded stance pass = {}",
        ticks.len() - begin,
        report["stability"]["passed"]
    );
    Ok(())
}

pub fn run(path: &Path, c: Contract, model: &[u8]) -> Result<()> {
    let path = if path.is_dir() {
        let walk = path.join("walk.json");
        if walk.try_exists()? {
            walk
        } else {
            path.join("ticks.jsonl")
        }
    } else {
        path.to_path_buf()
    };
    if path.extension().is_some_and(|e| e == "json") {
        walk(&path, c, model)
    } else {
        jsonl(&path, c, model)
    }
}
