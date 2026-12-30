//! Bounded WR2 deployment runner. The default CLI never enables motors implicitly.
mod agent;
mod config;
mod htd;
mod imu;
mod policy;
mod replay;
mod robot;
mod telemetry;
mod worker;

fn transient_io(error: &anyhow::Error) -> bool {
    use std::io::ErrorKind::{Interrupted, TimedOut, WouldBlock};
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|e| matches!(e.kind(), Interrupted | TimedOut | WouldBlock))
}

use agent::{Agent, Mode};
use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use config::{Contract, Hardware};
use policy::Walk;
use robot::{Mock, Real};
use std::{
    io::{self, IsTerminal, Write},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Parser)]
#[command(name = "wr2", about = "Run or replay a bounded WR2 Paper ONNX policy")]
struct Cli {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// One fixed normal-tempo, harness-supported trial of the reviewed actor.
    SupportedWalk {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        hardware_config: PathBuf,
        #[arg(long)]
        log: PathBuf,
        #[arg(long, conflicts_with = "armed", required_unless_present = "armed")]
        dry_run: bool,
        /// Request one harness-supported zero, stand and walk sequence. Requires WALK.
        #[arg(long)]
        armed: bool,
    },
    /// Attended 19-servo fixture test. Performs its own 1,500-tick preflight.
    Delivery {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        hardware_config: PathBuf,
        #[arg(long)]
        report: PathBuf,
        /// Start the fixed, powered stroke after preflight and a cancellable countdown.
        #[arg(long, required = true)]
        armed: bool,
    },
    /// Run one bounded trial. Select exactly one of --dry-run, --read-only or --armed.
    Run {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long,conflicts_with_all=["read_only","armed"])]
        dry_run: bool,
        #[arg(long,requires="hardware_config",conflicts_with_all=["armed","stand_only"])]
        read_only: bool,
        /// Requires qualified timing, calibrated hardware and attended confirmation.
        #[arg(long, requires = "hardware_config")]
        armed: bool,
        #[arg(long)]
        hardware_config: Option<PathBuf>,
        #[arg(long)]
        stand_only: bool,
        #[arg(long, default_value_t = 500)]
        max_steps: usize,
        #[arg(long)]
        action_delay_steps: Option<usize>,
        #[arg(long,num_args=3,allow_negative_numbers=true,default_values=["0","0","0"])]
        command: Vec<f32>,
        #[arg(long)]
        log: Option<PathBuf>,
    },
    /// Preview a qualification profile offline, or run its read-only timing workload.
    Qualify {
        #[arg(value_enum)]
        profile: Profile,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        hardware_config: Option<PathBuf>,
        #[arg(long, conflicts_with = "read_only")]
        dry_run: bool,
        #[arg(long, requires = "hardware_config")]
        read_only: bool,
        #[arg(long)]
        speed: Option<f32>,
        #[arg(long, value_enum)]
        tempo: Option<Tempo>,
        #[arg(long)]
        log: Option<PathBuf>,
    },
    /// Verify a Python or Rust JSONL log, walk.json or qualification directory offline.
    Replay {
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        session: PathBuf,
    },
}

#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Profile {
    Stand,
    Walk,
}
#[derive(Clone, Copy, ValueEnum, PartialEq)]
enum Tempo {
    Normal,
    Half,
}

#[test]
fn supported_walk_needs_one_explicit_mode_and_no_fixture_report() {
    let args = [
        "wr2",
        "supported-walk",
        "--bundle",
        "bundle",
        "--hardware-config",
        "motors.yml",
        "--log",
        "walk.jsonl",
    ];
    assert!(Cli::try_parse_from(args).is_err());
    assert!(Cli::try_parse_from(args.into_iter().chain(["--armed"])).is_ok());
    assert!(Cli::try_parse_from(args.into_iter().chain(["--dry-run"])).is_ok());
    assert!(Cli::try_parse_from(args.into_iter().chain(["--dry-run", "--armed"])).is_err());
}

fn main() -> Result<()> {
    let task = Cli::parse().task;
    let bundle = match &task {
        Task::Run { bundle, .. }
        | Task::SupportedWalk { bundle, .. }
        | Task::Qualify { bundle, .. }
        | Task::Replay { bundle, .. }
        | Task::Delivery { bundle, .. } => bundle,
    };
    let (contract, model) = Contract::load(bundle)?;
    let stop = Arc::new(AtomicBool::new(false));
    #[cfg(target_os = "linux")]
    {
        let signal = stop.clone();
        ctrlc::set_handler(move || signal.store(true, Ordering::Release))?;
    }
    let (config, live, mode, command, steps, tempo, delay, log) = match task {
        Task::SupportedWalk {
            bundle,
            hardware_config,
            log,
            dry_run,
            armed,
        } => {
            ensure!(
                dry_run || (armed && io::stdin().is_terminal()),
                "choose --dry-run or use an attended terminal with --armed"
            );
            return robot::supported::run(
                contract,
                &model,
                &bundle,
                &hardware_config,
                &log,
                armed,
                stop,
            );
        }
        Task::Delivery {
            hardware_config,
            report,
            armed,
            ..
        } => {
            ensure!(
                armed && io::stdin().is_terminal(),
                "delivery requires --armed and an attended terminal"
            );
            let hardware = Hardware::load(&hardware_config, &contract)?;
            let policy = Walk::new(contract, &model, 0, 1)?;
            return robot::delivery::run(&hardware, policy, stop, &report);
        }
        Task::Replay { session, .. } => return replay::run(&session, contract, &model),
        Task::Run {
            dry_run,
            read_only,
            armed,
            hardware_config,
            stand_only,
            max_steps,
            action_delay_steps,
            command,
            log,
            ..
        } => {
            ensure!(
                dry_run || read_only || armed,
                "choose --dry-run, --read-only or --armed"
            );
            ensure!(
                !armed || stand_only || action_delay_steps.is_some(),
                "select a measured hardware action delay"
            );
            let command: [f32; 3] = command.try_into().unwrap();
            ensure!(
                !stand_only || command == [0.; 3],
                "standing requires zero command"
            );
            let mode = if stand_only {
                Mode::Stand
            } else if read_only {
                Mode::ReadOnly
            } else {
                Mode::Walk
            };
            (
                hardware_config,
                !dry_run,
                mode,
                command,
                max_steps,
                1,
                action_delay_steps.unwrap_or(contract.training_action_delay_steps),
                log,
            )
        }
        Task::Qualify {
            dry_run,
            read_only,
            profile,
            hardware_config,
            speed,
            tempo,
            log,
            ..
        } => {
            ensure!(
                dry_run || read_only,
                "qualification needs --dry-run or --read-only. Powered qualification uses wr2.tools.qualify_runtime"
            );
            let walking = profile == Profile::Walk;
            ensure!(
                walking || speed.is_none() && tempo.is_none(),
                "speed and tempo require walk"
            );
            let forward = if walking {
                speed.unwrap_or((0.06 * contract.normalization_scale) as f32)
            } else {
                0.
            };
            ensure!(
                !walking || forward > 1e-6,
                "expected positive walking speed"
            );
            let mode = if read_only {
                Mode::ReadOnly
            } else if walking {
                Mode::PreviewWalk
            } else {
                Mode::PreviewStand
            };
            let tempo = if walking && tempo.unwrap_or(Tempo::Half) == Tempo::Half {
                2
            } else {
                1
            };
            (
                hardware_config,
                read_only,
                mode,
                [forward, 0., 0.],
                if read_only {
                    1500
                } else if walking {
                    240
                } else {
                    250
                },
                tempo,
                0,
                log,
            )
        }
    };
    ensure!(steps > 0, "invalid trial length");
    contract.command(command)?;
    let build = config
        .as_deref()
        .map(|path| Hardware::load(path, &contract))
        .transpose()?;
    let home = build
        .as_ref()
        .map(|h| h.standing)
        .unwrap_or(contract.observation_home_rad);
    let hardware = if live {
        Some(build.as_ref().context("hardware config required")?)
    } else {
        None
    };
    let policy = Walk::new(contract, &model, delay, tempo)?;
    if let Some(h) = hardware
        && mode != Mode::ReadOnly
    {
        ensure!(
            h.timing.qualified && h.imu.calibrated(h.spi),
            "qualify timing and IMU before arming"
        );
        ensure!(
            io::stdin().is_terminal(),
            "powered trials require an attended terminal"
        );
        eprint!(
            "Support WR2 in a harness with cutoff accessible. Torque will enable for {steps} active ticks, command {command:?}, delay {delay}. Type ARM to continue: "
        );
        io::stderr().flush()?;
        let mut confirm = String::new();
        io::stdin().read_line(&mut confirm)?;
        ensure!(
            confirm.trim() == "ARM" && !stop.load(Ordering::Acquire),
            "cancelled before arming"
        );
    }
    let path = log.unwrap_or_else(|| {
        PathBuf::from(format!(
            "results/runtime/rust_{}.jsonl",
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_micros()
        ))
    });
    let log = telemetry::Log::open(&path, hardware)?;
    let origin = Instant::now();
    let mut agent = Agent {
        policy,
        command,
        mode,
        steps,
        home,
        hardware: build.as_ref(),
        realtime: live,
        origin,
        stop: &stop,
        log: &log,
    };
    let result = if let Some(h) = hardware {
        let mut real = Real::open(
            h,
            &agent.policy.c,
            origin,
            stop.clone(),
            mode == Mode::ReadOnly,
        )?;
        agent.run(&mut real)
    } else {
        let mut mock = Mock::new(if mode == Mode::PreviewWalk {
            agent.policy.c.quantize(home)
        } else {
            agent.policy.c.observation_home_rad
        });
        agent.run(&mut mock)
    };
    let written = log.finish();
    result?;
    written?;
    println!("Session written to {}", path.display());
    Ok(())
}
