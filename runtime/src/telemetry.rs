//! A bounded writer keeps formatting and disk IO off the control thread.
use crate::{
    config::{Hardware, Joints, Motor, ROLES, Units},
    policy::Output,
    robot::Snapshot,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    sync::mpsc::{self, SyncSender},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

#[derive(Serialize)]
pub struct Tick {
    pub event: &'static str,
    pub index: usize,
    pub state: &'static str,
    pub command: [f32; 3],
    pub time_s: f64,
    #[serde(flatten)]
    pub feedback: Snapshot,
    pub read_s: f64,
    pub inference_s: f64,
    pub submit_s: f64,
    pub sequence: Option<u64>,
    #[serde(flatten)]
    pub output: Option<Output>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_rad: Option<Joints>,
    pub target_units: Option<Units>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Record {
    Tick(Box<Tick>),
    Event(Value),
}

pub struct Log {
    tx: SyncSender<Record>,
    writer: JoinHandle<Result<()>>,
    blocking: bool,
    warnings: Arc<Warnings>,
}

const WARNING_CAPACITY: usize = 256;

#[derive(Default)]
struct Warnings {
    queued: AtomicUsize,
    dropped: AtomicUsize,
}

impl Warnings {
    fn advisory(e: &Value) -> bool {
        matches!(
            e["event"].as_str(),
            Some("voltage_warning" | "delivery_warning" | "walk_warning")
        ) && e["kind"] != "release_pending"
    }

    fn send(&self, tx: &SyncSender<Record>, value: Value) -> Result<()> {
        if self.queued.fetch_add(1, Ordering::Relaxed) < WARNING_CAPACITY
            && tx.try_send(Record::Event(value)).is_ok()
        {
            return Ok(());
        }
        self.queued.fetch_sub(1, Ordering::Relaxed);
        self.dropped.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

pub type EventSink = Box<dyn Fn(Value) -> Result<()> + Send>;

impl Log {
    pub fn open(path: &Path, hardware: Option<&Hardware>) -> Result<Self> {
        let blocking = hardware.is_none();
        let boards = hardware.map(|h| h.buses.clone());
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = BufWriter::with_capacity(65536, File::create_new(path)?);
        // Reserve room for every tick in the bounded walk and lifecycle records,
        // even if the terminal cannot consume diagnostic output during motion.
        let (tx, rx) = mpsc::sync_channel(WARNING_CAPACITY + crate::robot::supported::TOTAL + 8);
        let warnings = Arc::new(Warnings::default());
        let counts = warnings.clone();
        let writer = thread::Builder::new()
            .name("wr2-log".into())
            .spawn(move || {
                let mut stage = "";
                let mut supported_walk = false;
                for record in rx {
                    if let Record::Event(e) = &record && Warnings::advisory(e) {
                        counts.queued.fetch_sub(1, Ordering::Relaxed);
                    }
                    if let Record::Event(e) = &record && e["event"] == "start" {
                        supported_walk = e["supported_walk"] == true;
                    }
                    if let Record::Event(e) = &record && e["event"] == "walk_warning" {
                        eprintln!("\x1b[33mWARNING {}\x1b[0m", e["reason"].as_str().unwrap_or("Walk timing"));
                    }
                    if let Record::Event(e) = &record && e["event"] == "voltage_warning" {
                        let voltage = e["millivolts"].as_f64()
                            .map_or_else(|| "unavailable".to_string(), |mv| format!("{:.3} V",mv/1000.));
                        let reason = if e["stale_or_missing"] == true { "stale or missing" }
                            else if e["outside_eeprom"] == true { "outside EEPROM range" }
                            else { "outside nominal range" };
                        eprintln!("\x1b[33mWARNING {} ID {} voltage {voltage} ({reason}). Diagnostic only.\x1b[0m",
                            e["joint"].as_str().unwrap_or("servo"),e["id"]);
                    }
                    if let Record::Event(e) = &record && e["event"] == "delivery_warning" {
                        eprintln!("\x1b[33mWARNING {} sequence {} reached {:.2} ms (40 ms delivery target). {}\x1b[0m",
                            e["bus"].as_str().unwrap_or("bus"), e["sequence"], e["age_ms"].as_f64().unwrap_or_default(),
                            if e["completed"] == true { "Delivered." } else { "Waiting for completion." });
                    }
                    if let (Record::Tick(tick), Some(boards)) = (&record, &boards) {
                        if tick.state != stage {
                            stage = tick.state;
                            match (supported_walk, stage) {
                                (true, "zero") => eprintln!("[2/4] Moving to calibrated zero."),
                                (true, "prepare") => eprintln!("[3/4] Moving to the saved standing pose."),
                                (true, "walk") => eprintln!("[4/4] Walking."),
                                _ => eprintln!("[{stage}] tick {} at {:.3} s", tick.index, tick.time_s),
                            }
                        }
                        let mut row = serde_json::to_value(tick)?;
                        row["hardware"] = hardware_record(tick, boards)?;
                        serde_json::to_writer(&mut file, &row)?;
                    } else {
                        serde_json::to_writer(&mut file, &record)?;
                    }
                    file.write_all(b"\n")?;
                }
                file.flush()?;
                Ok(())
            })?;
        Ok(Self {
            tx,
            writer,
            blocking,
            warnings,
        })
    }
    fn write(&self, r: Record) -> Result<()> {
        if self.blocking {
            ensure!(self.tx.send(r).is_ok(), "logger failed");
        } else {
            ensure!(self.tx.try_send(r).is_ok(), "logger failed or fell behind");
        }
        Ok(())
    }
    pub fn tick(&self, tick: Tick) -> Result<()> {
        self.write(Record::Tick(Box::new(tick)))
    }
    pub fn event(&self, value: Value) -> Result<()> {
        if Warnings::advisory(&value) {
            return self.warnings.send(&self.tx, value);
        }
        self.write(Record::Event(value))
    }
    pub fn dropped_warnings(&self) -> usize {
        self.warnings.dropped.load(Ordering::Relaxed)
    }
    // Bus owners must never wait for console output while a transfer is pending.
    pub fn event_sink(&self) -> EventSink {
        let tx = self.tx.clone();
        let warnings = self.warnings.clone();
        Box::new(move |event| warnings.send(&tx, event))
    }
    pub fn finish(self) -> Result<()> {
        drop(self.tx);
        self.writer.join().ok().context("logger panicked")?
    }
}

// Retain the Python qualify_runtime.summarize input, including nulls for missing
// replies. All collection and conversion below runs on the log thread.
fn hardware_record(tick: &Tick, boards: &[Vec<Motor>; 3]) -> Result<Value> {
    let data = tick.feedback.hardware.context("missing hardware record")?;
    let now = tick.feedback.observation_time_s;
    let imu = data.imu;
    let mut result = json!({"imu":imu,"imu_age_s":[now-imu.quaternion_s,now-imu.gyro_s],
        "unobserved_joints":["head_pitch","neck_yaw"],"buses":{}});
    for (b, role) in ROLES.iter().enumerate() {
        let f = boards[b]
            .iter()
            .map(|m| data.servos[m.index])
            .collect::<Vec<_>>();
        let positions = f.iter().map(|v| v.position).collect::<Vec<_>>();
        let times = f
            .iter()
            .map(|v| v.position.map(|_| v.position_s))
            .collect::<Vec<_>>();
        let ages = times.iter().map(|v| v.map(|t| now - t)).collect::<Vec<_>>();
        let health = f
            .iter()
            .map(|v| {
                [
                    v.health[0].map(f64::from),
                    v.health[1].map(|mv| mv as f64 / 1000.),
                    v.health[2].map(f64::from),
                ]
            })
            .collect::<Vec<_>>();
        let stamps = f
            .iter()
            .map(|v| std::array::from_fn::<_, 3, _>(|k| v.health[k].map(|_| v.health_s[k])))
            .collect::<Vec<_>>();
        let health_age = stamps
            .iter()
            .map(|a| a.map(|t| t.map(|t| now - t)))
            .collect::<Vec<_>>();
        result["buses"][*role] = json!({
            "position_units":positions,"position_time_s":times,"position_age_s":ages,
            "velocity_units_s":f.iter().map(|v|v.position.map(|_|v.velocity_units_s)).collect::<Vec<_>>(),
            "health":health,"health_time_s":stamps,"health_age_s":health_age,
            "position_misses":f.iter().map(|v|v.misses).collect::<Vec<_>>(),
            "position_recoveries":f.iter().map(|v|v.recoveries).collect::<Vec<_>>(),
            "max_position_read_s":f.iter().map(|v|v.max_read_s).fold(0.,f64::max),
            "health_misses":f.iter().map(|v|v.health_misses).collect::<Vec<_>>(),
            "write_commands":f.iter().map(|v|v.writes).sum::<u64>(),
            "last_submit_s":data.delivery[b].map(|d|d.submit_s),"completed":data.delivery[b]
        });
        if let Some(units) = tick.target_units {
            result["target_units"][*role] =
                json!(boards[b].iter().map(|m| units[m.index]).collect::<Vec<_>>());
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advisory_flood_leaves_room_for_every_walk_tick_and_shutdown() -> Result<()> {
        let (tx, _rx) = mpsc::sync_channel(WARNING_CAPACITY + crate::robot::supported::TOTAL + 8);
        let warnings = Warnings::default();
        for _ in 0..WARNING_CAPACITY + 3 {
            warnings.send(&tx, json!({"event":"walk_warning"}))?;
        }
        assert_eq!(warnings.dropped.load(Ordering::Relaxed), 3);
        for _ in 0..crate::robot::supported::TOTAL + 8 {
            assert!(
                tx.try_send(Record::Event(json!({"event":"reserved"})))
                    .is_ok()
            );
        }
        Ok(())
    }
}
