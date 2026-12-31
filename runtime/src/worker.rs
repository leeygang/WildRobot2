//! Three independent bus owners. The shared lock covers only snapshot and queue copies.
use crate::{
    config::{Hardware, Motor, PERIOD, ROLES, Units},
    htd::{Bus, HEALTH, ID_READ, POSITION, TxDelay},
    telemetry::EventSink,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::{
    sync::{
        Arc, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Feedback {
    pub position: Option<u16>,
    pub position_s: f64,
    pub velocity_units_s: f64,
    pub misses: u32,
    pub recoveries: u32,
    #[serde(skip)]
    pub consecutive_misses: u32,
    pub max_read_s: f64,
    pub writes: u64,
    pub health: [Option<u16>; 3],
    #[serde(skip)]
    pub travel_units: Option<[u16; 2]>,
    pub voltage_limits_mv: Option<[u16; 2]>,
    pub health_s: [f64; 3],
    pub health_misses: [u32; 3],
}
impl Feedback {
    fn position(&mut self, value: Option<u16>, now: f64) -> Result<()> {
        if let Some(units) = value {
            ensure!(units <= 1000, "bad encoder");
            if let Some(prev) = self.position {
                ensure!(now > self.position_s, "non-monotonic encoder time");
                self.velocity_units_s = (units as f64 - prev as f64) / (now - self.position_s);
            }
            self.position = Some(units);
            self.position_s = now;
            self.recoveries += u32::from(self.consecutive_misses != 0);
            self.consecutive_misses = 0;
        } else {
            self.misses += 1;
            self.consecutive_misses += 1;
        }
        Ok(())
    }
    fn health(&mut self, k: usize, value: Option<u16>, now: f64) {
        if value.is_some() {
            self.health[k] = value;
            self.health_s[k] = now;
        } else {
            self.health_misses[k] += 1;
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Delivery {
    pub sequence: u64,
    pub submit_s: f64,
    pub start_s: f64,
    pub finish_s: f64,
    pub writes: u8,
}

#[derive(Clone, Copy)]
pub struct WalkLimits {
    pub fresh_until: [f64; 19],
    pub expires: f64,
    pub step: u16,
}

#[derive(Clone, Copy, Serialize)]
struct EncoderCheck {
    index: usize,
    checked_s: f64,
    position_s: f64,
    position: u16,
    consecutive_misses: u32,
    peer_s: f64,
    grace: bool,
}

impl WalkLimits {
    fn target(&self, i: usize, now: f64, requested: u16, sent: u16) -> (u16, bool) {
        if now >= self.expires {
            return (sent, true);
        }
        (
            requested.clamp(
                sent.saturating_sub(self.step),
                sent.saturating_add(self.step),
            ),
            now >= self.fresh_until[i],
        )
    }
}

// Called only when the controller's encoder sample expired before dispatch.
// A worker may have received a newer reply during inference. Otherwise permit
// at most one bounded write for one missed poll, without refreshing the stamp.
fn recheck_encoder(
    i: usize,
    now: f64,
    age_limit: f64,
    target: u16,
    step: u16,
    motors: &[Motor],
    readings: &[Feedback; 19],
    used: &mut Option<f64>,
) -> Option<EncoderCheck> {
    let f = readings[i];
    let position = f.position?;
    let age = now - f.position_s;
    if !(0.0..age_limit + PERIOD).contains(&age) {
        return None;
    }
    let mut peer_s = 0_f64;
    let grace = age >= age_limit;
    if grace {
        for other in motors.iter().filter(|m| m.index != i) {
            let peer = readings[other.index];
            if peer.position.is_none() || !(0.0..age_limit).contains(&(now - peer.position_s)) {
                return None;
            }
            peer_s = peer_s.max(peer.position_s);
        }
        if f.consecutive_misses > 1
            || *used == Some(f.position_s)
            || peer_s == 0.
            || now - peer_s > PERIOD
            || position.abs_diff(target) > step
        {
            return None;
        }
        *used = Some(f.position_s);
    }
    Some(EncoderCheck {
        index: i,
        checked_s: now,
        position_s: f.position_s,
        position,
        consecutive_misses: f.consecutive_misses,
        peer_s,
        grace,
    })
}

// A skipped sequence or a held joint can make the actual bus target differ
// from the actor request. Keep the original tick intact for policy replay.
#[derive(Serialize)]
struct WalkDelivery {
    #[serde(flatten)]
    delivery: Delivery,
    sent_units: [Option<u16>; 19],
    held: [bool; 19],
    #[serde(skip_serializing_if = "Vec::is_empty")]
    encoder_checks: Vec<EncoderCheck>,
}

#[derive(Clone, Copy)]
struct Batch {
    units: Units,
    sequence: u64,
    submitted: f64,
    arm: bool,
    walk: Option<WalkLimits>,
    // Only the fixture test can request a resend of an unchanged hold.
    retry: Option<[bool; 19]>,
}
#[derive(Default)]
struct Slot {
    pending: Option<Batch>,
    started: Option<f64>,
    supported_walk: bool,
    completed: Option<Delivery>,
    trace: Vec<(WalkDelivery, [Option<f64>; 19])>,
    skipped: Vec<u64>,
    busy_warned: bool,
    armed_at: Option<f64>,
    last_submit: Option<f64>,
}
impl Slot {
    fn time_for_optional_read(&self, now: f64) -> bool {
        if !self.supported_walk {
            return true;
        }
        self.last_submit.is_none_or(|last| {
            let remaining = last + PERIOD - now;
            remaining <= 0. || remaining >= crate::htd::REPLY_WINDOW.as_secs_f64()
        })
    }

    // Never replay a backlog. Replace an unstarted target, but leave an
    // in-flight batch alone and take the next control tick after it finishes.
    fn offer(&mut self, batch: Batch) -> Option<u64> {
        let skipped = if self.started.is_some() {
            Some(batch.sequence)
        } else {
            self.pending.replace(batch).map(|old| old.sequence)
        };
        if let Some(sequence) = skipped {
            self.skipped.push(sequence);
            // A replacement must not refresh the oldest outstanding deadline.
            if !self.busy_warned {
                self.busy_warned = true;
                return Some(sequence);
            }
        } else {
            self.last_submit = Some(batch.submitted);
            self.busy_warned = false;
        }
        None
    }

    fn check(&self, now: f64, timeout: f64) -> Result<()> {
        if let Some(t) = self
            .started
            .or_else(|| self.pending.filter(|b| !b.arm).map(|b| b.submitted))
        {
            // Superseding an unsent walk target never extends last_submit.
            if self.supported_walk {
                ensure!(
                    now < t + timeout,
                    "command watchdog expired during delivery"
                );
            } else {
                ensure!(
                    now - t < (2. * PERIOD).min(timeout),
                    "oldest command exceeded delivery deadline"
                );
            }
        }
        if let Some(t) = self.last_submit.or(self.armed_at) {
            ensure!(now - t < timeout, "command watchdog expired");
        }
        Ok(())
    }
}

#[derive(Default)]
struct Hub {
    usb: [crate::htd::UsbReport; 3],
    readings: [Feedback; 19],
    initial_units: Option<Units>,
    released: [bool; 19],
    off_s: [Option<f64>; 19],
    slots: [Slot; 3],
    fault: Option<String>,
    walk_events: Option<EventSink>,
    sequence: u64,
}
impl Hub {
    fn check(&self, now: f64, timeout: f64) -> Result<()> {
        ensure!(self.fault.is_none(), "worker fault: {:?}", self.fault);
        for (role, slot) in ROLES.iter().zip(&self.slots) {
            slot.check(now, timeout)
                .map_err(|e| anyhow::anyhow!("{role}: {e}"))?;
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Shared {
    hub: Arc<Mutex<Hub>>,
    stop: Arc<AtomicBool>,
    origin: Instant,
    timeout: f64,
}
impl Shared {
    fn lock(&self) -> MutexGuard<'_, Hub> {
        self.hub.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
    fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
    fn fail(&self, msg: String) {
        self.stop.store(true, Ordering::Release);
        self.lock().fault.get_or_insert(msg);
    }
    fn check_tx(&self, b: usize, delay: TxDelay, first: bool) -> Result<()> {
        let h = self.lock();
        let slot = &h.slots[b];
        let now = self.now();
        let TxDelay {
            id,
            command,
            pending,
            elapsed,
        } = delay;
        let ms = elapsed.as_secs_f64() * 1000.;
        // Keep the short bound while arming, shutting down or outside a walk.
        ensure!(
            slot.supported_walk && slot.armed_at.is_some() && !self.stopped(),
            "HTD transmit queue stalled on ID {id}, command {command}: {pending} bytes still pending after {ms:.2} ms"
        );
        if first {
            let emit = h.walk_events.as_ref().context("missing walk logger")?;
            emit(serde_json::json!({
                "event":"walk_warning", "kind":"tx_delay", "bus":ROLES[b], "id":id,
                "command":command, "pending":pending, "elapsed_ms":ms, "time_s":now,
                "reason":format!("{} ID {id} command {command} still pending after {ms:.2} ms (driver queue {pending}). Waiting for the same transfer.", ROLES[b])
            }))?;
        }
        slot.check(now, self.timeout)?;
        ensure!(
            elapsed.as_secs_f64() < self.timeout,
            "command watchdog expired waiting for ID {id} command {command}"
        );
        Ok(())
    }
}

pub struct Workers {
    shared: Shared,
    threads: Vec<JoinHandle<Result<()>>>,
    // An incomplete startup scan can collect diagnostics but cannot accept a hold.
    pub(crate) startup_findings: Vec<String>,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Startup {
    ReadOnly,
    RequireOff,
    Attended,
    Fixture,
}

impl Startup {
    fn attended(self) -> bool {
        matches!(self, Self::Attended | Self::Fixture)
    }
}

// Leave time for the operator to switch power on. One reply anywhere is
// enough to start the full scan, never sufficient to enable torque.
#[cfg(any(target_os = "linux", test))]
fn all_silent(ports: &mut [impl Bus], groups: &[Vec<Motor>], stop: &AtomicBool) -> Result<bool> {
    for (bus, motors) in ports.iter_mut().zip(groups) {
        for m in motors {
            ensure!(!stop.load(Ordering::Acquire), "startup interrupted");
            // The full scan reports protocol errors with role and ID.
            if !matches!(bus.read_field(m.id, ID_READ), Ok(None)) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

// A silent first ID is not evidence that the entire bus is off. Probe every
// configured ID, including the other buses, before deciding what is reachable.
#[cfg(any(target_os = "linux", test))]
fn scan_bus(
    role: &str,
    motors: &[Motor],
    stop: &AtomicBool,
    mut probe: impl FnMut(&Motor) -> Result<()>,
) -> Result<Vec<String>> {
    let mut findings = Vec::new();
    for m in motors {
        ensure!(!stop.load(Ordering::Acquire), "startup interrupted");
        if let Err(e) = probe(m) {
            findings.push(format!("{role} ID {}: {e:#}", m.id));
        }
    }
    println!(
        "[init] {role} checked {}/{} servos successfully.",
        motors.len() - findings.len(),
        motors.len()
    );
    Ok(findings)
}

// Retry the walk's read-only survey on the same descriptors. Starting pollers and
// joining them between attempts can block in tty close before the first retry.
#[cfg(any(target_os = "linux", test))]
fn scan_startup(
    startup: Startup,
    stop: &AtomicBool,
    mut probe: impl FnMut() -> Result<Vec<String>>,
) -> Result<Vec<String>> {
    ensure!(!stop.load(Ordering::Acquire), "startup interrupted");
    let mut issues = probe()?;
    if startup != Startup::Attended || issues.is_empty() {
        return Ok(issues);
    }
    for issue in &issues {
        eprintln!("\x1b[33mWARNING {issue}. Rechecking before motion.\x1b[0m");
    }
    for attempt in 1..=4 {
        if attempt > 1 {
            thread::sleep(Duration::from_millis(250));
        }
        ensure!(!stop.load(Ordering::Acquire), "startup interrupted");
        println!("[init] Live servo scan {attempt}/4 on open ports.");
        issues = probe()?;
        if issues.is_empty() {
            println!("[init] All 19 servos verified. Continuing with fresh feedback.");
            break;
        }
    }
    Ok(issues)
}

impl Workers {
    #[cfg(not(target_os = "linux"))]
    pub fn open(_: &Hardware, _: Instant, _: Arc<AtomicBool>, _: Startup) -> Result<Self> {
        anyhow::bail!("physical serial ports require Linux")
    }
    #[cfg(target_os = "linux")]
    pub fn open(
        h: &Hardware,
        origin: Instant,
        stop: Arc<AtomicBool>,
        startup: Startup,
    ) -> Result<Self> {
        let shared = Shared {
            hub: Default::default(),
            stop,
            origin,
            timeout: h.timing.command_timeout_s,
        };
        let mut workers = Self {
            shared,
            threads: vec![],
            startup_findings: vec![],
        };
        let mut ports = Vec::new();
        for (b, role) in ROLES.iter().enumerate() {
            let mut bus =
                crate::htd::Htd::open(&h.ports[b]).with_context(|| format!("opening {role}"))?;
            if startup == Startup::Attended {
                bus.record_usb(origin, workers.shared.lock().usb[b].clone());
            }
            ports.push(bus);
        }
        // Only the standalone fixture allows time to turn on the supply.
        // Walking starts with servo power already on, including any rescans.
        if startup == Startup::Fixture {
            let mut next_notice = 0;
            while origin.elapsed() < Duration::from_secs(120)
                && all_silent(&mut ports, &h.buses, &workers.shared.stop)?
            {
                let elapsed = origin.elapsed().as_secs();
                if elapsed >= next_notice {
                    println!(
                        "No replies from any of the 19 servos ({elapsed}/120 s). Support WR2 before powering up. Waiting for any bus. Ctrl-C cancels."
                    );
                    next_notice = elapsed + 10;
                }
                thread::sleep(Duration::from_millis(250));
            }
        }
        // Validate every installed device before issuing any startup releases.
        let mut loaded: [Vec<Motor>; 3] = Default::default();
        if startup != Startup::ReadOnly {
            workers.startup_findings = scan_startup(startup, &workers.shared.stop, || {
                let mut issues = Vec::new();
                // A previous scan's torque state must never trigger a later release.
                loaded.iter_mut().for_each(Vec::clear);
                for (b, bus) in ports.iter_mut().enumerate() {
                    let findings = scan_bus(
                        ROLES[b],
                        &h.buses[b],
                        &workers.shared.stop,
                        |motor| {
                            let (travel, voltage) = bus.preflight(motor)?;
                            let limits = voltage.filter(|[low, high]| *low > 0 && low < high);
                            if !limits.is_some_and(|[low, high]| low <= 9600 && high >= 12600) {
                                ensure!(
                                    startup.attended(),
                                    "EEPROM voltage limits incompatible with ID {}",
                                    motor.id
                                );
                                eprintln!(
                                    "\x1b[33mWARNING ID {} EEPROM voltage limits in mV: {limits:?}. Diagnostic only.\x1b[0m",
                                    motor.id
                                );
                            }
                            {
                                let mut hub = workers.shared.lock();
                                hub.readings[motor.index].travel_units = Some(travel);
                                hub.readings[motor.index].voltage_limits_mv = limits;
                            }
                            if startup_loaded(bus, motor, startup)? {
                                loaded[b].push(*motor);
                            }
                            Ok(())
                        },
                    )?;
                    issues.extend(findings);
                }
                Ok(issues)
            })?;
            if !workers.startup_findings.is_empty() {
                ensure!(
                    startup.attended(),
                    "{}",
                    workers.startup_findings.join(", ")
                );
                // Closing these read-only owners must not cancel the IMU or
                // clear the operator's stop signal during a fresh connection.
                workers.shared.stop = Arc::new(AtomicBool::new(false));
            }
        }
        for (b, mut bus) in ports.into_iter().enumerate() {
            let role = ROLES[b];
            ensure!(!workers.shared.stopped(), "startup interrupted");
            if workers.startup_findings.is_empty() {
                release_initial(&mut bus, &loaded[b], role)?;
            } else if startup == Startup::Attended {
                // All rescans finished. No further requests on a failed walk.
                // Close each descriptor under the diagnostic shutdown bound.
                workers
                    .threads
                    .push(
                        thread::Builder::new()
                            .name(role.to_string())
                            .spawn(move || {
                                drop(bus);
                                Ok(())
                            })?,
                    );
                continue;
            }
            let s = workers.shared.clone();
            if startup == Startup::Attended {
                let monitor = s.clone();
                bus.monitor_tx(move |delay, first| monitor.check_tx(b, delay, first));
            }
            let motors = h.buses[b].clone();
            let health = h.timing.health_poll_interval_s;
            let age_limit = h.timing.max_position_age_s[role];
            workers.threads.push(
                thread::Builder::new()
                    .name(role.to_string())
                    .spawn(move || owner(bus, &s, b, &motors, health, age_limit))?,
            );
        }
        Ok(workers)
    }

    pub fn require_ready(&self) -> Result<()> {
        ensure!(
            self.startup_findings.is_empty(),
            "Cannot arm with unresolved live feedback. No movement sent. {}",
            self.startup_findings.join(", ")
        );
        Ok(())
    }

    // The standalone fixture can run its diagnostic recording with incomplete
    // hardware. Its readers must be fully closed before opening a live session.
    pub fn recheck_before_motion(&mut self, h: &Hardware, stop: &Arc<AtomicBool>) -> Result<()> {
        if !self.startup_findings.is_empty() {
            let origin = self.shared.origin;
            self.close()?;
            ensure!(!stop.load(Ordering::Acquire), "startup interrupted");
            *self = Self::open(h, origin, stop.clone(), Startup::Attended)?;
        }
        self.require_ready()
    }

    pub fn snapshot(&self) -> Result<([Feedback; 19], [Option<Delivery>; 3])> {
        let s = &self.shared;
        let h = s.lock();
        h.check(s.now(), s.timeout)?;
        ensure!(!s.stopped(), "servo workers stopped");
        Ok((h.readings, std::array::from_fn(|i| h.slots[i].completed)))
    }
    // Latched when the initial hold is queued, including partial arm failures.
    pub fn arm_requested(&self) -> bool {
        self.shared.lock().initial_units.is_some()
    }

    pub fn arm(&self, units: Units) -> Result<()> {
        self.require_ready()?;
        let s = &self.shared;
        {
            let mut h = s.lock();
            h.check(s.now(), s.timeout)?;
            ensure!(
                !s.stopped()
                    && h.slots
                        .iter()
                        .all(|v| v.armed_at.is_none() && v.pending.is_none()),
                "already armed or stopped"
            );
            let batch = Batch {
                units,
                sequence: 0,
                submitted: s.now(),
                arm: true,
                walk: None,
                retry: None,
            };
            h.initial_units = Some(units);
            for slot in &mut h.slots {
                slot.pending = Some(batch);
            }
        }
        let end = s.now() + 2.;
        loop {
            {
                let h = s.lock();
                h.check(s.now(), s.timeout)?;
                ensure!(
                    !s.stopped() && s.now() < end,
                    "arm interrupted or timed out"
                );
                if h.slots.iter().all(|v| v.armed_at.is_some()) {
                    return Ok(());
                }
            }
            thread::sleep(Duration::from_micros(200));
        }
    }

    pub fn submit(&self, units: Units, expires: f64, walk: Option<WalkLimits>) -> Result<u64> {
        self.post(units, expires, None, walk)
    }

    pub fn fixture_batch(
        &self,
        units: Units,
        expires: f64,
        retry: [bool; 19],
    ) -> Result<[Delivery; 3]> {
        let sequence = self.post(units, expires, Some(retry), None)?;
        // Wait before the next submission so even a skipped write has one
        // unambiguous completion record. Never hold the lock during I/O.
        self.drain()?;
        let (_, completed) = self.snapshot()?;
        let [Some(a), Some(b), Some(c)] = completed else {
            anyhow::bail!("missing completion on batch {sequence}")
        };
        let records = [a, b, c];
        ensure!(
            records.iter().all(|d| d.sequence == sequence),
            "unexpected delivery sequence"
        );
        Ok(records)
    }

    pub fn verified_off(&self) -> [bool; 19] {
        self.shared.lock().released
    }

    pub fn begin_supported_walk(&self, ticks: usize, events: EventSink) {
        let mut h = self.shared.lock();
        h.walk_events = Some(events);
        for slot in &mut h.slots {
            slot.supported_walk = true;
            slot.trace = Vec::with_capacity(ticks);
            slot.skipped = Vec::with_capacity(ticks);
        }
    }

    pub fn trace(&self) -> serde_json::Value {
        let h = self.shared.lock();
        serde_json::json!({
            "worker_fault":h.fault,
            "usb":std::array::from_fn::<_,3,_>(|b| h.usb[b].get()),
            "initial_units":h.initial_units,
            "skipped":std::array::from_fn::<_,3,_>(|b| &h.slots[b].skipped),
            "verified_off_s":h.off_s,
            "boards":std::array::from_fn::<_,3,_>(|b| &h.slots[b].trace)
        })
    }

    fn post(
        &self,
        units: Units,
        expires: f64,
        retry: Option<[bool; 19]>,
        walk: Option<WalkLimits>,
    ) -> Result<u64> {
        let s = &self.shared;
        loop {
            {
                let mut h = s.lock();
                let now = s.now();
                h.check(now, s.timeout)?;
                ensure!(!s.stopped(), "submission deadline expired or stopped");
                ensure!(
                    h.slots.iter().all(|v| v.armed_at.is_some()),
                    "cannot submit before arming"
                );
                if walk.is_some() && now >= expires {
                    // Inference finished after the shared observation expired.
                    // Retire this policy output without publishing or renewing a watchdog.
                    let sequence = h.sequence;
                    for slot in &mut h.slots {
                        slot.skipped.push(sequence);
                    }
                    h.sequence += 1;
                    if let Some(emit) = &h.walk_events {
                        emit(
                            serde_json::json!({"event":"walk_warning","kind":"expired_input",
                            "sequence":sequence,"time_s":now,
                            "reason":format!("Skipped sequence {sequence}. Observation expired during inference.")}),
                        )?;
                    }
                    return Ok(sequence);
                }
                ensure!(now < expires, "submission deadline expired or stopped");
                // Publish all three slots together. No owner can see a partially posted tick.
                if walk.is_some() || h.slots.iter().all(|v| v.pending.is_none()) {
                    let batch = Batch {
                        units,
                        submitted: now,
                        sequence: h.sequence,
                        arm: false,
                        retry,
                        walk,
                    };
                    for b in 0..3 {
                        if walk.is_some() {
                            if let Some(sequence) = h.slots[b].offer(batch)
                                && let Some(emit) = &h.walk_events
                            {
                                emit(serde_json::json!({"event":"walk_warning","kind":"bus_busy",
                                    "bus":ROLES[b],"sequence":sequence,"time_s":now,
                                    "reason":format!("{} busy. Skipped sequence {sequence} on this bus only.", ROLES[b])}))?;
                            }
                        } else {
                            h.slots[b].pending = Some(batch);
                            h.slots[b].last_submit = Some(now);
                        }
                    }
                    h.sequence += 1;
                    return Ok(batch.sequence);
                }
            }
            thread::sleep(Duration::from_micros(100));
        }
    }

    pub fn drain(&self) -> Result<()> {
        loop {
            {
                let h = self.shared.lock();
                h.check(self.shared.now(), self.shared.timeout)?;
                ensure!(!self.shared.stopped(), "stopped before final delivery");
                if h.slots
                    .iter()
                    .all(|v| v.pending.is_none() && v.started.is_none())
                {
                    return Ok(());
                }
            }
            thread::sleep(Duration::from_micros(200));
        }
    }

    pub fn close(&mut self) -> Result<()> {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.lock().walk_events = None;
        // Only incomplete startup scans have private, read-only owners. Do not
        // reopen any port while an old owner could still be stuck in the driver.
        let diagnostic = !self.startup_findings.is_empty();
        if diagnostic {
            let deadline = Instant::now() + Duration::from_secs(1);
            while self.threads.iter().any(|t| !t.is_finished()) {
                if Instant::now() >= deadline {
                    let pending: Vec<_> = self
                        .threads
                        .iter()
                        .filter(|t| !t.is_finished())
                        .map(|t| t.thread().name().unwrap_or("unknown").to_owned())
                        .collect();
                    if pending.is_empty() {
                        break;
                    }
                    self.threads.clear();
                    anyhow::bail!(
                        "Diagnostic USB port cleanup still blocked after 1 s: {pending:?}. No arming. Check the adapters with motor power off."
                    );
                }
                thread::sleep(Duration::from_millis(1));
            }
        }
        let mut errors = vec![];
        for t in self.threads.drain(..) {
            match t.join() {
                Ok(Ok(())) => (),
                Ok(Err(e)) if diagnostic => {
                    eprintln!("\x1b[33mWARNING Read-only collection ended with {e:#}.\x1b[0m");
                }
                Ok(Err(e)) => errors.push(format!("{e:#}")),
                Err(_) => errors.push("bus owner panic; release unverified".into()),
            }
        }
        ensure!(errors.is_empty(), "{}", errors.join(", "));
        Ok(())
    }
}
impl Drop for Workers {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(any(target_os = "linux", test))]
fn startup_loaded(bus: &mut impl Bus, m: &Motor, startup: Startup) -> Result<bool> {
    if startup == Startup::ReadOnly {
        return Ok(false);
    }
    let status = if startup == Startup::Attended {
        crate::htd::startup_read(|| bus.read_field(m.id, 32))?
    } else {
        bus.read_field(m.id, 32)?
    };
    match status {
        Some(0) => Ok(false),
        Some(1) if startup.attended() => Ok(true),
        Some(1) => anyhow::bail!("expected torque off on ID {}", m.id),
        _ => anyhow::bail!("missing or invalid torque status on ID {}", m.id),
    }
}

#[cfg(any(target_os = "linux", test))]
fn release_initial(bus: &mut impl Bus, loaded: &[Motor], role: &str) -> Result<()> {
    if !loaded.is_empty() {
        for m in loaded {
            eprintln!(
                "\x1b[33mWARNING {role} ID {} reports torque ON at startup. Releasing residual torque. Keep WR2 supported.\x1b[0m",
                m.id
            );
        }
        // Startup readbacks must never count as evidence of release after motion.
        torque_off(bus, loaded, |_| {}).with_context(|| {
            format!(
                "{role} startup torque reset failed before arming. Support WR2 and cut servo power"
            )
        })?;
        for m in loaded {
            println!("[init] {role} ID {} confirmed torque OFF.", m.id);
        }
    }
    Ok(())
}

fn release(bus: &mut impl Bus, motors: &[Motor], s: &Shared) -> Result<()> {
    torque_off(bus, motors, |m| {
        let mut h = s.lock();
        h.released[m.index] = true;
        h.off_s[m.index] = Some(s.now());
    })
}

fn torque_off(
    bus: &mut impl Bus,
    motors: &[Motor],
    mut confirmed: impl FnMut(&Motor),
) -> Result<()> {
    let mut pending = [true; 7];
    for attempt in 0..4 {
        if attempt > 0 {
            thread::sleep(Duration::from_millis(10));
        }
        // Send torque-off to every remaining ID before waiting on a silent servo.
        for (i, m) in motors.iter().enumerate() {
            if pending[i] {
                let _ = bus.torque(m.id, false);
            }
        }
        for (i, m) in motors.iter().enumerate() {
            if pending[i] && matches!(bus.read_field(m.id, 32), Ok(Some(0))) {
                pending[i] = false;
                confirmed(m);
            }
        }
        if !pending[..motors.len()].contains(&true) {
            return Ok(());
        }
    }
    let failed = motors
        .iter()
        .enumerate()
        .filter(|(i, _)| pending[*i])
        .map(|(_, m)| m.id)
        .collect::<Vec<_>>();
    anyhow::bail!("TORQUE RELEASE UNVERIFIED on IDs {failed:?}")
}

// A fresh field gets one attempt. For an absent/old reading, yield to any
// waiting command between attempts. The outer loop resumes the same field.
fn poll(
    bus: &mut impl Bus,
    s: &Shared,
    b: usize,
    m: Motor,
    field: Option<usize>,
    misses: &mut usize,
    priority: f64,
) -> Result<bool> {
    let (f, walking) = {
        let h = s.lock();
        (
            h.readings[m.index],
            h.slots[b].supported_walk && h.slots[b].armed_at.is_some(),
        )
    };
    let (cmd, cached) = if let Some(k) = field {
        (HEALTH[k], f.health[k].map(|_| f.health_s[k]))
    } else {
        (POSITION, f.position.map(|_| f.position_s))
    };
    let attempts = if walking {
        // One extra encoder read before expiry. Temperature/torque polls
        // normally run only once per second and should not consume four windows.
        if field.is_none() && cached.is_some_and(|stamp| s.now() - stamp >= priority) {
            2
        } else {
            1
        }
    } else if cached.is_some_and(|stamp| s.now() - stamp <= 0.2) {
        1
    } else {
        4
    };
    loop {
        if s.stopped() {
            return Ok(false);
        }
        // A queued move takes priority over both new requests and retries.
        // Finish a query already on the wire before sending another frame.
        if walking {
            let h = s.lock();
            let slot = &h.slots[b];
            if slot.pending.is_some() {
                return Ok(false);
            }
            if *misses > 0 && !slot.time_for_optional_read(s.now()) {
                *misses = 0;
                return Ok(true);
            }
        }
        let begin = s.now();
        let value = match bus.read_field(m.id, cmd) {
            Err(e) if walking && (crate::transient_io(&e) || e.is::<crate::htd::Unsent>()) => {
                if let Some(emit) = &s.lock().walk_events {
                    emit(
                        serde_json::json!({"event":"walk_warning","kind":"read_io","bus":ROLES[b],
                        "id":m.id,"command":cmd,"time_s":s.now(),
                        "reason":format!("{} ID {} read missed: {e:#}", ROLES[b], m.id)}),
                    )?;
                }
                None
            }
            result => result?,
        };
        let now = s.now();
        let mut h = s.lock();
        let f = &mut h.readings[m.index];
        if let Some(k) = field {
            f.health(k, value, now);
        } else {
            f.position(value, now)?;
            f.max_read_s = f.max_read_s.max(now - begin);
        }
        *misses += usize::from(value.is_none());
        if value.is_some() || *misses >= attempts {
            *misses = 0;
            return Ok(true);
        }
        h.slots[b].check(now, s.timeout)?;
        if h.slots[b].pending.is_some() {
            return Ok(false);
        }
    }
}

fn owner(
    mut bus: impl Bus,
    s: &Shared,
    b: usize,
    motors: &[Motor],
    health_interval: f64,
    age_limit: f64,
) -> Result<()> {
    let priority = 0.7 * age_limit;
    let mut touched = false;
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
        let mut sent: [Option<u16>; 19] = [None; 19];
        let mut unsent_since = [None; 19];
        let mut used_grace = [None; 19];
        let (mut cursor, mut field, mut skips) = (0, 0, 0);
        let mut next_health = 0.;
        let (mut encoder_misses, mut health_misses) = (0, 0);
        while !s.stopped() {
            let batch = {
                let mut h = s.lock();
                let slot = &mut h.slots[b];
                slot.check(s.now(), s.timeout)?;
                let next = slot.pending.take();
                slot.started = next.filter(|v| !v.arm).map(|v| v.submitted);
                next
            };
            if let Some(batch) = batch {
                let start = s.now();
                let mut writes = 0;
                let mut written = [None; 19];
                let mut held = [false; 19];
                let mut encoder_checks = Vec::new();
                for m in motors {
                    if s.stopped() {
                        return Ok(());
                    }
                    let mut units = batch.units[m.index];
                    let mut encoder_check = None;
                    if batch.arm {
                        ensure!(
                            s.now() - batch.submitted < s.timeout,
                            "arming hold expired on {}",
                            ROLES[b]
                        );
                    } else {
                        s.lock().slots[b].check(s.now(), s.timeout)?;
                    }
                    if let Some(limits) = &batch.walk {
                        let last = sent[m.index].context("missing armed target")?;
                        let now = s.now();
                        (units, held[m.index]) = limits.target(m.index, now, units, last);
                        if held[m.index] {
                            if units == last {
                                continue;
                            }
                            let h = s.lock();
                            let checked = s.now();
                            if checked >= limits.expires {
                                continue;
                            }
                            let Some(check) = recheck_encoder(m.index, checked, age_limit, units,
                                limits.step, motors, &h.readings, &mut used_grace[m.index]) else {
                                continue;
                            };
                            encoder_check = Some(check);
                            held[m.index] = false;
                        }
                    }
                    let resend = batch.retry.is_some_and(|retry| retry[m.index]);
                    if batch.retry.is_some() {
                        let prior = sent[m.index].context("fixture command before initial hold")?;
                        ensure!(
                            s.now() - batch.submitted < PERIOD,
                            "late fixture batch on {}",
                            ROLES[b]
                        );
                        ensure!(
                            prior.abs_diff(units) <= 1 && (!resend || units == prior),
                            "invalid fixture movement on ID {}",
                            m.id
                        );
                    }
                    if batch.arm || resend || sent[m.index] != Some(units) {
                        touched = true;
                        if let Err(error) = bus.move_to(m.id, units) {
                            if batch.walk.is_none() || !error.is::<crate::htd::Unsent>() {
                                return Err(error);
                            }
                            // A dropped write holds this joint only. Use a fresh
                            // request on the next cycle and never replay a move.
                            held[m.index] = true;
                            let now = s.now();
                            let since = unsent_since[m.index].get_or_insert(now);
                            ensure!(now - *since < s.timeout, "persistent write failure on ID {}", m.id);
                            if let Some(emit) = &s.lock().walk_events {
                                emit(serde_json::json!({"event":"walk_warning","kind":"write_missed",
                                    "bus":ROLES[b],"id":m.id,"sequence":batch.sequence,"time_s":now,
                                    "reason":format!("{} ID {} held, write not accepted: {error:#}",ROLES[b],m.id)}))?;
                            }
                            continue;
                        }
                        written[m.index] = Some(s.now());
                        s.lock().readings[m.index].writes += 1;
                        sent[m.index] = Some(units);
                        writes += 1;
                        if let Some(check) = encoder_check {
                            if check.grace && let Some(emit) = &s.lock().walk_events {
                                let age_ms = (check.checked_s - check.position_s) * 1000.;
                                emit(serde_json::json!({"event":"walk_warning","kind":"encoder_grace",
                                    "sequence":batch.sequence,"bus":ROLES[b],"id":m.id,
                                    "time_s":check.checked_s,"age_ms":age_ms,
                                    "reason":format!("{} ID {} used one bounded update at {age_ms:.2} ms encoder age.",ROLES[b],m.id)}))?;
                            }
                            encoder_checks.push(check);
                        }
                    }
                    if !held[m.index] {
                        unsent_since[m.index] = None;
                    }
                    if batch.arm {
                        ensure!(
                            !s.stopped() && s.now() - batch.submitted < s.timeout,
                            "arming interrupted or expired"
                        );
                        bus.torque(m.id, true)?;
                        ensure!(
                            bus.read_field(m.id, 32)? == Some(1),
                            "ID {} failed torque confirmation",
                            m.id
                        );
                        s.lock().readings[m.index].health(2, Some(1), s.now());
                    }
                }
                let mut h = s.lock();
                let slot = &mut h.slots[b];
                let now = s.now();
                slot.check(now, s.timeout)?;
                if batch.arm {
                    slot.armed_at = Some(now);
                } else {
                    slot.started = None;
                    // Once the replacement actually completed, the old pending
                    // sequence is no longer outstanding. Preserve the real submit
                    // time, never grant another timeout from the finish time.
                    if batch.walk.is_some() {
                        slot.last_submit = Some(batch.submitted);
                    }
                    let d = Delivery {
                        sequence: batch.sequence,
                        submit_s: batch.submitted,
                        start_s: start,
                        finish_s: now,
                        writes,
                    };
                    slot.completed = Some(d);
                    if slot.trace.len() < slot.trace.capacity() {
                        slot.trace.push((WalkDelivery { delivery: d, sent_units: sent, held, encoder_checks }, written));
                    }
                    if now - batch.submitted >= 2. * PERIOD && let Some(emit) = &h.walk_events {
                        emit(serde_json::json!({"event":"delivery_warning","bus":ROLES[b],
                            "sequence":batch.sequence,"age_ms":(now-batch.submitted)*1000.,
                            "completed":true,"time_s":now}))?;
                    }
                }
                if h.slots[b].pending.is_some() {
                    continue;
                }
            }
            let m = motors[cursor];
            if !poll(&mut bus, s, b, m, None, &mut encoder_misses, priority)? {
                continue;
            }
            let now = s.now();
            cursor = (cursor + 1) % motors.len();
            let poll_health = {
                let h = s.lock();
                if h.slots[b].pending.is_some() {
                    continue;
                }
                let urgent = motors
                    .iter()
                    .any(|m| now - h.readings[m.index].position_s >= priority);
                if now >= next_health && (urgent || !h.slots[b].time_for_optional_read(now)) && skips + 1 < motors.len() {
                    skips += 1;
                    false
                } else {
                    now >= next_health
                }
            };
            if poll_health && !s.stopped() {
                let m = motors[field / 3];
                let k = field % 3;
                if !poll(&mut bus, s, b, m, Some(k), &mut health_misses, priority)? {
                    continue;
                }
                let now = s.now();
                field = (field + 1) % (motors.len() * 3);
                skips = 0;
                next_health = now + health_interval / (motors.len() * 3) as f64;
            }
            thread::sleep(Duration::from_micros(500));
        }
        Ok(())
    }))
    .unwrap_or_else(|_| Err(anyhow::anyhow!("bus owner panic")));
    if let Err(e) = &run {
        s.fail(format!("{}: {e:#}", ROLES[b]));
    }
    if touched {
        release(&mut bus, motors, s)?;
    }
    run
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_feedback_never_refreshes_the_sample() -> Result<()> {
        let mut f = Feedback::default();
        f.position(Some(520), 1.)?;
        f.position(None, 1.02)?;
        assert_eq!(f.position_s, 1.);
        assert_eq!(f.misses, 1);
        f.position(Some(518), 1.05)?;
        assert_eq!(f.recoveries, 1);
        assert!((f.velocity_units_s + 40.).abs() < 1e-6);
        f.health(1, Some(12000), 1.);
        f.health(1, None, 1.05);
        assert_eq!(f.health_s[1], 1.);
        assert_eq!(f.health[1], Some(12000));
        assert!(f.position(Some(530), 1.05).is_err());
        Ok(())
    }

    #[test]
    fn walk_tolerates_two_periods_without_refreshing_the_watchdog() {
        let mut slot = Slot {
            supported_walk: true,
            started: Some(0.),
            last_submit: Some(0.),
            ..Default::default()
        };
        assert!(slot.check(0.040124, 0.1).is_ok());
        assert!(slot.check(0.099, 0.1).is_ok());
        assert!(slot.check(0.100, 0.1).is_err());
        slot.started = None;
        assert!(slot.check(0.101, 0.1).is_err());
    }

    #[test]
    fn tx_delay_warns_once_without_advancing_a_batch_or_resetting_the_watchdog() -> Result<()> {
        let mut s = shared();
        s.timeout = 0.100;
        let (tx, rx) = std::sync::mpsc::channel();
        let workers = Workers {
            shared: s.clone(),
            threads: vec![],
            startup_findings: vec![],
        };
        workers.begin_supported_walk(
            1,
            Box::new(move |event| {
                tx.send(event).unwrap();
                Ok(())
            }),
        );
        let delay = TxDelay {
            id: 10,
            command: POSITION,
            pending: 640,
            elapsed: Duration::from_micros(20_070),
        };
        // No relaxation during arming or release.
        assert!(s.check_tx(0, delay, true).is_err());
        {
            let mut h = s.lock();
            h.slots[0].armed_at = Some(0.);
            h.slots[0].last_submit = Some(0.);
        }
        s.check_tx(0, delay, true)?;
        s.check_tx(0, delay, false)?;
        let event = rx.try_recv().unwrap();
        assert_eq!(event["kind"], "tx_delay");
        assert_eq!(event["bus"], "left_leg");
        assert_eq!(event["id"], 10);
        assert_eq!(event["command"], 28);
        assert_eq!(event["pending"], 640);
        assert!(rx.try_recv().is_err());
        {
            let mut h = s.lock();
            assert_eq!(h.slots[0].last_submit, Some(0.));
            assert!(h.slots[0].completed.is_none());
            h.slots[0].last_submit = Some(s.now() - s.timeout);
        }
        let error = s.check_tx(0, delay, false).unwrap_err();
        assert!(error.to_string().contains("watchdog"));
        s.stop.store(true, Ordering::Release);
        assert!(s.check_tx(0, delay, true).is_err());
        Ok(())
    }
    #[test]
    fn a_new_batch_cannot_extend_an_older_deadline() {
        let mut slot = Slot {
            started: Some(0.),
            pending: Some(Batch {
                units: [0; 19],
                submitted: 0.02,
                arm: false,
                walk: None,
                sequence: 1,
                retry: None,
            }),
            last_submit: Some(0.02),
            ..Default::default()
        };
        assert!(slot.check(0.039, 0.1).is_ok());
        assert!(slot.check(0.04, 0.1).is_err());
        slot.started = None;
        assert!(slot.check(0.041, 0.1).is_ok());
        assert!(slot.check(0.061, 0.1).is_err());
        slot.pending = None;
        assert!(slot.check(0.121, 0.1).is_err());
    }

    struct TestBus {
        events: Arc<Mutex<Vec<(u8, u8)>>>,
        enabled: bool,
        fail_arm: bool,
        silent: bool,
        stuck_on: bool,
        fail_read: Option<std::io::ErrorKind>,
        drop_move: bool,
        missing_position: Option<u8>,
    }
    impl Bus for TestBus {
        fn read_field(&mut self, id: u8, cmd: u8) -> Result<Option<u16>> {
            if let Some(kind) = self.fail_read.take() {
                return Err(std::io::Error::from(kind).into());
            }
            if cmd == POSITION && self.missing_position == Some(id) {
                return Ok(None);
            }
            if cmd == ID_READ {
                self.events.lock().unwrap().push((id, cmd));
                return Ok((!self.silent).then_some(id.into()));
            }
            if cmd == 32 {
                self.events.lock().unwrap().push((id, 32));
                if self.silent && id == 10 {
                    return Ok(None);
                }
                return Ok(Some((self.enabled || self.stuck_on).into()));
            }
            Ok(Some(if cmd == POSITION { 500 } else { 0 }))
        }
        fn move_to(&mut self, id: u8, units: u16) -> Result<()> {
            self.events.lock().unwrap().push((id, 1));
            if self.drop_move && units != 500 {
                self.drop_move = false;
                return Err(anyhow::anyhow!("would block").context(crate::htd::Unsent));
            }

            Ok(())
        }
        fn torque(&mut self, id: u8, enable: bool) -> Result<()> {
            self.events
                .lock()
                .unwrap()
                .push((id, if enable { 31 } else { 0 }));
            ensure!(!(self.fail_arm && enable && id == 11), "simulated failure");
            self.enabled = enable;
            Ok(())
        }
    }
    fn bus() -> TestBus {
        TestBus {
            events: Default::default(),
            enabled: false,
            fail_arm: false,
            silent: false,
            stuck_on: false,
            fail_read: None,
            drop_move: false,
            missing_position: None,
        }
    }
    fn motors() -> [Motor; 2] {
        [10u8, 11].map(|id| Motor {
            id,
            index: (id - 10) as usize,
            zero: 500.,
            scale: 0.004,
            low: 0,
            high: 1000,
        })
    }
    fn shared() -> Shared {
        Shared {
            hub: Default::default(),
            stop: Default::default(),
            origin: Instant::now(),
            timeout: 0.1,
        }
    }

    fn walk_limits() -> WalkLimits {
        WalkLimits {
            fresh_until: [10.; 19],
            expires: 10.,
            step: 27,
        }
    }

    #[test]
    fn single_missed_reply_allows_one_limited_move_only_with_live_peers() -> Result<()> {
        let mut readings = [Feedback::default(); 19];
        readings[0].position(Some(500), 1.)?;
        readings[0].position(None, 1.09)?;
        readings[1].position(Some(490), 1.105)?;
        let mut used = None;
        let check = |readings: &[Feedback; 19], used: &mut Option<f64>, now, target| {
            recheck_encoder(0, now, 0.1, target, 27, &motors(), readings, used)
        };
        assert!(check(&readings, &mut used, 1.11, 528).is_none());
        assert!(check(&readings, &mut used, 1.11, 527).unwrap().grace);
        assert!(check(&readings, &mut used, 1.112, 501).is_none());
        assert!(check(&readings, &mut None, 1.121, 501).is_none());
        readings[1].position_s = 1.08;
        assert!(check(&readings, &mut None, 1.11, 501).is_none());
        readings[1].position_s = 1.105;
        readings[0].position(None, 1.109)?;
        assert!(check(&readings, &mut None, 1.11, 501).is_none());
        readings[0].position(Some(505), 1.110)?;
        assert!(!check(&readings, &mut used, 1.111, 510).unwrap().grace);
        Ok(())
    }

    #[test]
    fn waiting_command_preempts_a_read_before_it_touches_the_port() -> Result<()> {
        let mut dev = bus();
        let s = shared();
        {
            let mut h = s.lock();
            let slot = &mut h.slots[0];
            slot.armed_at = Some(0.);
            slot.supported_walk = true;
            slot.offer(Batch {
                sequence: 1,
                submitted: 0.,
                units: [510; 19],
                arm: false,
                walk: Some(walk_limits()),
                retry: None,
            });
            assert!(slot.time_for_optional_read(0.001));
            assert!(!slot.time_for_optional_read(0.016));
        }
        assert!(!poll(&mut dev, &s, 0, motors()[0], Some(2), &mut 0, 0.07)?);
        assert!(dev.events.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn blocked_bus_does_not_queue_catch_up_or_block_peers() -> Result<()> {
        let mut w = Workers {
            shared: shared(),
            threads: vec![],
            startup_findings: vec![],
        };
        w.shared.timeout = 1.;
        w.begin_supported_walk(8, Box::new(|_| Ok(())));
        for slot in &mut w.shared.lock().slots {
            slot.armed_at = Some(0.);
        }
        w.submit([500; 19], 10., Some(walk_limits()))?;
        let oldest = {
            let mut h = w.shared.lock();
            h.slots[0].pending.take(); // left is already free
            h.slots[1].pending.take();
            h.slots[1].started = Some(0.); // right is still transmitting
            h.slots[2].last_submit // upper is still reading
        };
        w.submit([510; 19], 10., Some(walk_limits()))?;
        {
            let h = w.shared.lock();
            assert_eq!(h.slots[0].pending.unwrap().sequence, 1);
            assert!(h.slots[1].pending.is_none());
            assert_eq!(h.slots[1].skipped, [1]);
            assert_eq!(h.slots[2].pending.unwrap().sequence, 1);
            assert_eq!(h.slots[2].skipped, [0]);
            assert_eq!(h.slots[2].last_submit, oldest);
            assert!(h.slots[2].check(oldest.unwrap() + 1.01, 1.).is_err());
        }
        w.submit([520; 19], 0., Some(walk_limits()))?;
        assert!(
            w.shared
                .lock()
                .slots
                .iter()
                .all(|s| s.skipped.last() == Some(&2))
        );
        Ok(())
    }

    #[test]
    fn read_timeout_uses_the_cache_but_disconnect_is_a_fault() -> Result<()> {
        let mut bus = bus();
        let s = shared();
        {
            let mut h = s.lock();
            h.slots[0].supported_walk = true;
            h.slots[0].armed_at = Some(0.);
            h.readings[0].position(Some(491), 0.)?;
        }
        let mut misses = 0;
        let mut read = |bus: &mut TestBus| poll(bus, &s, 0, motors()[0], None, &mut misses, 1.);
        bus.fail_read = Some(std::io::ErrorKind::TimedOut);
        assert!(read(&mut bus)?);
        assert_eq!(s.lock().readings[0].position, Some(491));
        assert_eq!(s.lock().readings[0].position_s, 0.);
        assert!(!s.stopped());
        assert!(read(&mut bus)?);
        assert_eq!(s.lock().readings[0].recoveries, 1);
        bus.fail_read = Some(std::io::ErrorKind::BrokenPipe);
        assert!(read(&mut bus).is_err());
        Ok(())
    }

    #[test]
    fn held_joints_resume_from_last_send_and_other_joints_continue() -> Result<()> {
        let mut w = Workers {
            shared: shared(),
            threads: vec![],
            startup_findings: vec![],
        };
        w.shared.timeout = 1.;
        w.begin_supported_walk(4, Box::new(|_| Ok(())));
        for b in 0..3 {
            let mut dev = bus();
            if b == 0 {
                dev.missing_position = Some(10);
            }
            dev.drop_move = b == 1;
            let state = w.shared.clone();
            let mut group = motors();
            for m in &mut group {
                m.index += 2 * b;
            }
            w.threads.push(thread::spawn(move || {
                owner(dev, &state, b, &group, 1., 0.07)
            }));
        }
        assert!(!w.arm_requested());
        w.arm([500; 19])?;
        assert!(w.arm_requested());
        let mut limits = walk_limits();
        limits.fresh_until[0] = 0.;
        w.submit([527; 19], 10., Some(limits))?;
        w.drain()?;
        w.submit([554; 19], 10., Some(walk_limits()))?;
        w.drain()?;
        w.close()?;
        assert!(w.arm_requested());
        let h = w.shared.lock();
        for b in [0, 1] {
            let first = &h.slots[b].trace[0];
            let i = 2 * b;
            assert!(first.0.held[i]);
            assert_eq!(first.0.sent_units[i], Some(500));
            assert_eq!(first.1[i], None);
            assert_eq!(first.0.sent_units[i + 1], Some(527));
            assert_eq!(h.slots[b].trace[1].0.sent_units[i], Some(527));
        }
        assert_eq!(h.slots[2].trace[1].0.sent_units[4], Some(554));
        Ok(())
    }

    #[test]
    fn walk_rechecks_a_miss_before_starting_workers() -> Result<()> {
        let stop = AtomicBool::new(false);
        let mut scans = 0;
        let findings = scan_startup(Startup::Attended, &stop, || {
            scans += 1;
            Ok(if scans == 1 {
                vec!["left_leg ID 10: USB output still pending".into()]
            } else {
                vec![]
            })
        })?;
        assert_eq!(scans, 2);
        assert!(findings.is_empty());
        Ok(())
    }

    #[test]
    fn stalled_walk_uses_all_rescans_and_keeps_last_findings() -> Result<()> {
        let stop = AtomicBool::new(false);
        let mut scans = 0;
        let findings = scan_startup(Startup::Attended, &stop, || {
            scans += 1;
            Ok(ROLES
                .iter()
                .map(|role| format!("{role} stalled on scan {scans}"))
                .collect())
        })?;
        assert_eq!(scans, 5);
        assert_eq!(findings.len(), 3);
        assert!(findings.iter().all(|s| s.ends_with("scan 5")));
        let workers = Workers {
            shared: shared(),
            threads: vec![],
            startup_findings: findings,
        };
        assert!(workers.arm([500; 19]).is_err());
        Ok(())
    }

    #[test]
    fn scan_respects_fixture_mode_and_operator_cancellation() -> Result<()> {
        let stop = AtomicBool::new(false);
        let mut scans = 0;
        let probe = || {
            scans += 1;
            Ok(vec!["no reply".into()])
        };
        assert_eq!(scan_startup(Startup::Fixture, &stop, probe)?.len(), 1);
        assert_eq!(scans, 1);
        let result = scan_startup(Startup::Attended, &stop, || {
            scans += 1;
            stop.store(true, Ordering::Release);
            Ok(vec!["no reply".into()])
        });
        assert!(result.is_err());
        assert_eq!(scans, 2);
        Ok(())
    }

    #[test]
    fn blocked_diagnostic_owner_cannot_be_reopened_or_armed() -> Result<()> {
        let (resume, blocked) = std::sync::mpsc::channel::<()>();
        let owner = thread::Builder::new()
            .name("right_leg".into())
            .spawn(move || {
                let _ = blocked.recv_timeout(Duration::from_secs(4));
                Ok(())
            })?;
        let mut workers = Workers {
            shared: shared(),
            threads: vec![owner],
            startup_findings: vec!["right_leg ID 20: no valid identity reply".into()],
        };
        let error = workers.close().unwrap_err();
        assert!(error.to_string().contains("right_leg"));
        assert!(workers.shared.stopped());
        assert!(workers.arm([500; 19]).is_err());
        let _ = resume.send(());
        Ok(())
    }

    #[test]
    fn power_wait_ends_on_any_bus_and_can_be_cancelled() -> Result<()> {
        let mut ports = [bus(), bus(), bus()];
        let groups = [motors().to_vec(), motors().to_vec(), motors().to_vec()];
        let stop = AtomicBool::new(false);
        for port in &mut ports {
            port.silent = true;
        }
        assert!(all_silent(&mut ports, &groups, &stop)?);
        ports[2].silent = false;
        assert!(!all_silent(&mut ports, &groups, &stop)?);
        stop.store(true, Ordering::Release);
        assert!(all_silent(&mut ports, &groups, &stop).is_err());
        Ok(())
    }

    #[test]
    fn missing_right_hip_does_not_skip_other_ids_or_poison_a_fresh_scan() -> Result<()> {
        let right = [20, 21, 22, 23, 24, 25].map(|id| Motor { id, ..motors()[0] });
        let stop = AtomicBool::new(false);
        for missing in [1u8, 6, 0] {
            let mut checked = vec![];
            let findings = scan_bus("right_leg", &right, &stop, |m| {
                checked.push(m.id);
                ensure!(m.id >= 20 + missing, "no ID reply");
                Ok(())
            })?;
            assert_eq!(checked, [20, 21, 22, 23, 24, 25]);
            assert_eq!(findings.len(), usize::from(missing));
            if missing > 0 {
                assert!(findings[0].contains("right_leg ID 20"));
                let mut diagnostic = Workers {
                    shared: shared(),
                    threads: vec![],
                    startup_findings: findings,
                };
                assert!(diagnostic.snapshot().is_ok());
                assert!(diagnostic.arm([500; 19]).is_err());
                assert!(!diagnostic.arm_requested());
                assert!(
                    diagnostic
                        .shared
                        .lock()
                        .slots
                        .iter()
                        .all(|s| s.pending.is_none())
                );
            }
        }
        Ok(())
    }

    #[test]
    fn initial_torque_on_warns_and_clears_before_attended_preflight() -> Result<()> {
        let mut bus = bus();
        let mut motor = motors()[0];
        motor.id = 20;
        bus.enabled = true;
        assert!(startup_loaded(&mut bus, &motor, Startup::Attended)?);
        release_initial(&mut bus, &[motor], "right_leg")?;
        assert!(!bus.enabled);
        assert_eq!(*bus.events.lock().unwrap(), [(20, 32), (20, 0), (20, 32)]);
        bus.events.lock().unwrap().clear();
        assert!(!startup_loaded(&mut bus, &motor, Startup::Attended)?);
        release_initial(&mut bus, &[], "right_leg")?;
        assert_eq!(*bus.events.lock().unwrap(), [(20, 32)]);
        Ok(())
    }

    #[test]
    fn startup_never_clears_torque_in_general_or_read_only_runs() -> Result<()> {
        let mut bus = bus();
        bus.enabled = true;
        assert!(!startup_loaded(&mut bus, &motors()[0], Startup::ReadOnly)?);
        assert!(bus.events.lock().unwrap().is_empty());
        assert!(startup_loaded(&mut bus, &motors()[0], Startup::RequireOff).is_err());
        assert!(bus.enabled);
        assert_eq!(*bus.events.lock().unwrap(), [(10, 32)]);
        Ok(())
    }

    #[test]
    fn unknown_startup_torque_does_not_authorize_a_write() {
        let mut bus = bus();
        bus.silent = true;
        assert!(startup_loaded(&mut bus, &motors()[0], Startup::Attended).is_err());
        assert_eq!(*bus.events.lock().unwrap(), [(10, 32), (10, 32)]);
    }

    #[test]
    fn unverified_initial_release_blocks_arming_after_three_retries() {
        let mut bus = bus();
        bus.stuck_on = true;
        assert!(release_initial(&mut bus, &motors(), "left_leg").is_err());
        let events = bus.events.lock().unwrap();
        assert_eq!(events.iter().filter(|&&e| e == (10, 0)).count(), 4);
        assert!(events.iter().all(|&(_, cmd)| cmd == 32 || cmd == 0));
    }

    #[test]
    fn silent_servo_does_not_block_first_release_of_its_peers() {
        let mut bus = bus();
        bus.silent = true;
        let state = shared();
        assert!(release(&mut bus, &motors(), &state).is_err());
        assert_eq!(&state.lock().released[..2], &[false, true]);
        let e = bus.events.lock().unwrap();
        assert_eq!(&e[..4], &[(10, 0), (11, 0), (10, 32), (11, 32)]);
        assert_eq!(e.iter().filter(|&&v| v == (10, 0)).count(), 4);
    }

    #[test]
    fn failed_arm_still_releases_every_motor() {
        let mut bus = bus();
        bus.fail_arm = true;
        let events = bus.events.clone();
        let s = shared();
        s.lock().slots[0].pending = Some(Batch {
            units: [500; 19],
            submitted: 0.,
            arm: true,
            walk: None,
            sequence: 0,
            retry: None,
        });
        assert!(owner(bus, &s, 0, &motors(), 1., 0.07).is_err());
        assert!(s.stopped());
        assert!(
            events
                .lock()
                .unwrap()
                .ends_with(&[(10, 0), (11, 0), (10, 32), (11, 32)])
        );
    }

    #[test]
    fn watchdog_releases_without_controller_progress() {
        let bus = bus();
        let e = bus.events.clone();
        let mut s = shared();
        s.timeout = 0.025;
        s.lock().slots[0].pending = Some(Batch {
            units: [500; 19],
            submitted: 0.,
            arm: true,
            walk: None,
            sequence: 0,
            retry: None,
        });
        let error = owner(bus, &s, 0, &motors(), 1., 0.07).unwrap_err();
        assert!(error.to_string().contains("watchdog"));
        let workers = Workers {
            shared: s,
            threads: vec![],
            startup_findings: vec![],
        };
        assert_eq!(
            workers.trace()["worker_fault"],
            format!("left_leg: {error}")
        );
        assert!(
            e.lock()
                .unwrap()
                .ends_with(&[(10, 0), (11, 0), (10, 32), (11, 32)])
        );
    }

    #[test]
    fn a_read_only_owner_never_moves_or_releases() -> Result<()> {
        let bus = bus();
        let e = bus.events.clone();
        let s = shared();
        let signal = s.clone();
        let t = thread::spawn(move || owner(bus, &signal, 0, &motors(), 1., 0.07));
        let start = Instant::now();
        while s.lock().readings[1].position.is_none() && start.elapsed().as_secs() < 1 {
            thread::sleep(Duration::from_millis(1));
        }
        s.stop.store(true, Ordering::Release);
        t.join().unwrap()?;
        assert_eq!(s.lock().readings[1].position, Some(500));
        assert!(e.lock().unwrap().iter().all(|v| v.1 == 32));
        Ok(())
    }

    #[test]
    fn fixture_retries_only_the_requested_joint_and_verifies_release() -> Result<()> {
        let mut workers = Workers {
            shared: shared(),
            threads: Vec::new(),
            startup_findings: vec![],
        };
        workers.shared.timeout = 1.;
        let mut events = Vec::new();
        for b in 0..3 {
            let state = workers.shared.clone();
            let bus = bus();
            events.push(bus.events.clone());
            let mut group = motors();
            for m in &mut group {
                m.index += b * 2;
            }
            workers.threads.push(thread::spawn(move || {
                owner(bus, &state, b, &group, 1., 0.07)
            }));
        }
        workers.arm([500; 19])?;
        let movement = workers.fixture_batch([501; 19], workers.shared.now() + 0.1, [false; 19])?;
        assert_eq!(movement.map(|b| b.writes), [2, 2, 2]);
        let mut retry = [false; 19];
        retry[3] = true;
        let batches = workers.fixture_batch([501; 19], workers.shared.now() + 0.1, retry)?;
        assert_eq!(batches.map(|b| b.writes), [0, 1, 0]);
        assert_eq!(batches.map(|b| b.sequence), [1; 3]);
        workers.close()?;
        assert_eq!(workers.verified_off()[..6], [true; 6]);
        assert_eq!(
            events[1]
                .lock()
                .unwrap()
                .iter()
                .filter(|&&e| e == (11, 1))
                .count(),
            3
        );
        Ok(())
    }
}
