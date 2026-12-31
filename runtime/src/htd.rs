//! HTD-45H bus servo protocol, Table 4. One transaction per request.
use anyhow::{Result, bail, ensure};

pub const ID_READ: u8 = 14;
pub const POSITION: u8 = 28;
pub const REPLY_WINDOW: std::time::Duration = std::time::Duration::from_millis(8);
pub const HEALTH: [u8; 3] = [26, 27, 32]; // temperature, voltage in mV, torque enabled

// One read-only retry for a transient startup miss before a full rescan.
pub fn startup_read<T>(mut read: impl FnMut() -> Result<Option<T>>) -> Result<Option<T>> {
    match read() {
        Ok(None) => read(),
        Err(e) if crate::transient_io(&e) => read(),
        first => first,
    }
}

fn checksum(data: &[u8]) -> u8 {
    !data.iter().fold(0u8, |a, b| a.wrapping_add(*b))
}
fn frame(id: u8, cmd: u8, params: &[u8]) -> ([u8; 10], usize) {
    let mut buf = [0; 10];
    let n = 6 + params.len();
    buf[..5].copy_from_slice(&[0x55, 0x55, id, (n - 3) as u8, cmd]);
    buf[5..n - 1].copy_from_slice(params);
    buf[n - 1] = checksum(&buf[2..n - 1]);
    (buf, n)
}

fn reply(data: &[u8], id: u8, cmd: u8) -> Result<Option<u32>> {
    let n = match cmd {
        21 | 23 | 30 => 10,
        POSITION | 27 => 8,
        ID_READ | 26 | 32 => 7,
        _ => bail!("unsupported feedback field"),
    };
    for p in data.windows(n) {
        if p[..5] != [0x55, 0x55, id, (n - 3) as u8, cmd] || checksum(&p[2..n - 1]) != p[n - 1] {
            continue;
        }
        let mut bytes = [0; 4];
        bytes[..n - 6].copy_from_slice(&p[5..n - 1]);
        let value = u32::from_le_bytes(bytes);
        ensure!(
            cmd != POSITION || value <= 1000,
            "invalid signed position from ID {id}"
        );
        ensure!(
            cmd != 32 || value <= 1,
            "invalid torque status from ID {id}"
        );
        return Ok(Some(value));
    }
    Ok(None)
}

pub trait Bus: Send {
    fn read_field(&mut self, id: u8, cmd: u8) -> Result<Option<u16>>;
    fn move_to(&mut self, id: u8, units: u16) -> Result<()>;
    fn torque(&mut self, id: u8, enable: bool) -> Result<()>;
}

#[derive(Clone, Copy)]
pub struct TxDelay {
    pub id: u8,
    pub command: u8,
    pub pending: u32,
    pub elapsed: std::time::Duration,
}

type CheckTx = dyn Fn(TxDelay, bool) -> Result<()> + Send;

// A transient error from Write::write or Ok(0) confirms no bytes were accepted.
// Never apply this marker to a partial frame or a drain failure.
#[derive(Debug)]
pub struct Unsent;

impl std::fmt::Display for Unsent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no frame bytes accepted")
    }
}

fn written_bytes(result: std::io::Result<usize>) -> Result<usize> {
    if matches!(result, Ok(0)) {
        return Err(
            anyhow::Error::new(std::io::Error::from(std::io::ErrorKind::WriteZero)).context(Unsent),
        );
    }
    result.map_err(|e| {
        let error = anyhow::Error::new(e);
        if crate::transient_io(&error) {
            error.context(Unsent)
        } else {
            error
        }
    })
}

// serialport's Linux flush() calls tcdrain(), which can sleep inside the
// kernel indefinitely. Its timeout only bounds retries after EINTR. Poll
// TIOCOUTQ instead, so a wedged USB adapter cannot hold the bus owner there.
#[cfg(any(target_os = "linux", test))]
fn wait_for_tx(
    id: u8,
    cmd: u8,
    start: std::time::Instant,
    mut queued: impl FnMut() -> Result<u32>,
    check: Option<&CheckTx>,
) -> Result<()> {
    use std::time::Duration;
    let budget = Duration::from_secs_f64(crate::config::PERIOD);
    let mut warned = false;
    loop {
        let pending = queued()?;
        if pending == 0 {
            return Ok(());
        }
        let elapsed = start.elapsed();
        if elapsed >= budget {
            let Some(check) = check else {
                bail!(
                    "HTD transmit queue stalled on ID {id}, command {cmd}: {pending} bytes still pending after {:.2} ms",
                    elapsed.as_secs_f64() * 1000.
                );
            };
            // Poll the same write. The controller's original watchdog still runs.
            check(
                TxDelay {
                    id,
                    command: cmd,
                    pending,
                    elapsed,
                },
                !warned,
            )?;
            warned = true;
        }
        std::thread::sleep(Duration::from_micros(100));
    }
}

#[cfg(target_os = "linux")]
pub use device::Htd;

#[cfg(target_os = "linux")]
mod device {
    use super::*;
    use crate::config::Motor;
    use anyhow::Context;
    use serialport::{ClearBuffer, SerialPort};
    use std::io::{ErrorKind, Read, Write};
    use std::time::{Duration, Instant};
    pub struct Htd {
        port: Box<dyn SerialPort>,
        check_tx: Option<Box<CheckTx>>,
    }
    impl Htd {
        pub fn open(port: &str) -> Result<Self> {
            Ok(Self {
                port: serialport::new(port, 115_200)
                    .timeout(Duration::from_millis(1))
                    .open()?,
                check_tx: None,
            })
        }
        pub fn monitor_tx(&mut self, check: impl Fn(TxDelay, bool) -> Result<()> + Send + 'static) {
            self.check_tx = Some(Box::new(check));
        }
        fn write(&mut self, id: u8, cmd: u8, params: &[u8]) -> Result<()> {
            ensure!(id <= 253, "broadcast writes are forbidden");
            let (buf, n) = frame(id, cmd, params);
            let start = Instant::now();
            ensure!(
                written_bytes(self.port.write(&buf[..n]))? == n,
                "short HTD frame on ID {id}"
            );
            wait_for_tx(
                id,
                cmd,
                start,
                || Ok(self.port.bytes_to_write()?),
                self.check_tx.as_deref(),
            )
            .with_context(|| self.port.name().unwrap_or_else(|| "HTD serial port".into()))
        }

        pub fn preflight(&mut self, m: &Motor) -> Result<Option<[u16; 2]>> {
            let id = m.id;
            let mut query = |cmd| {
                startup_read(|| self.query(id, cmd))?.with_context(|| match cmd {
                    ID_READ => "no valid identity reply".to_owned(),
                    30 => "no position-mode reply".to_owned(),
                    21 => "no travel-limit reply".to_owned(),
                    POSITION => "no encoder reply".to_owned(),
                    _ => format!("no reply to query {cmd}"),
                })
            };
            ensure!(
                query(ID_READ)? == u32::from(id),
                "servo ID mismatch on {id}"
            );
            ensure!(query(30)? & 255 == 0, "servo {id} is not in position mode");
            let limits = query(21)?;
            let (lo, hi) = (limits as u16, (limits >> 16) as u16);
            ensure!(
                lo < hi && hi <= 1000 && lo <= m.low && m.high <= hi,
                "command envelope exceeds installed travel on {id}"
            );
            ensure!(
                (lo..=hi).contains(&(query(POSITION)? as u16)),
                "position outside installed travel on {id}"
            );
            // Register 23 is read only. Never change the servo's protection settings.
            Ok(self.query(id, 23)?.map(|v| [v as u16, (v >> 16) as u16]))
        }
        fn query(&mut self, id: u8, cmd: u8) -> Result<Option<u32>> {
            if cmd == ID_READ {
                // A previous request may still be queued in the USB driver.
                // Do not stack more probes behind it during a rescan.
                let pending = self.port.bytes_to_write()?;
                ensure!(
                    pending == 0,
                    "USB output still pending ({pending}). Skipped identity request for ID {id}"
                );
            }
            self.port.clear(ClearBuffer::Input)?;
            self.write(id, cmd, &[])?;
            let deadline = Instant::now() + REPLY_WINDOW;
            let mut buf = [0; 128];
            let mut used = 0;
            while Instant::now() < deadline {
                match self.port.read(&mut buf[used..]) {
                    Ok(0) => bail!("serial port closed"),
                    Ok(n) => used += n,
                    Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                        continue;
                    }
                    Err(e) => return Err(e.into()),
                }
                if let Some(v) = reply(&buf[..used], id, cmd)? {
                    return Ok(Some(v));
                }
                if used == buf.len() {
                    buf.copy_within(used - 9..used, 0);
                    used = 9;
                }
            }
            Ok(None)
        }
    }
    impl Bus for Htd {
        fn read_field(&mut self, id: u8, cmd: u8) -> Result<Option<u16>> {
            ensure!(
                cmd == ID_READ || cmd == POSITION || HEALTH.contains(&cmd),
                "unsupported field"
            );
            Ok(self.query(id, cmd)?.map(|v| v as u16))
        }
        fn move_to(&mut self, id: u8, units: u16) -> Result<()> {
            ensure!(units <= 1000, "invalid HTD position");
            let [lo, hi] = units.to_le_bytes();
            self.write(id, 1, &[lo, hi, 20, 0])
        }
        fn torque(&mut self, id: u8, enable: bool) -> Result<()> {
            self.write(id, 31, &[u8::from(enable)])
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    #[test]
    fn startup_recovers_one_missing_reply_without_reopening_the_port() -> Result<()> {
        let mut results = [None, Some(20)].into_iter();
        assert_eq!(startup_read(|| Ok(results.next().unwrap()))?, Some(20));
        Ok(())
    }

    #[test]
    fn only_transient_write_errors_are_known_unsent() {
        use std::io::{Error, ErrorKind};
        assert!(written_bytes(Ok(0)).unwrap_err().is::<Unsent>());
        for kind in [
            ErrorKind::Interrupted,
            ErrorKind::WouldBlock,
            ErrorKind::TimedOut,
        ] {
            assert!(
                written_bytes(Err(Error::from(kind)))
                    .unwrap_err()
                    .is::<Unsent>()
            );
        }
        assert!(
            !written_bytes(Err(Error::from(ErrorKind::BrokenPipe)))
                .unwrap_err()
                .is::<Unsent>()
        );
        assert_eq!(written_bytes(Ok(2)).unwrap(), 2); // caller still rejects a short frame
    }

    #[test]
    fn tx_finishes_only_when_output_queue_drains() -> Result<()> {
        let mut counts = [12, 6, 0].into_iter();
        wait_for_tx(
            20,
            ID_READ,
            Instant::now(),
            || Ok(counts.next().unwrap()),
            None,
        )?;
        assert_eq!(counts.len(), 0);
        Ok(())
    }

    #[test]
    fn one_warning_while_a_late_encoder_query_drains() -> Result<()> {
        let observations = Arc::new(Mutex::new(Vec::new()));
        let recorded = observations.clone();
        let check = move |delay: TxDelay, first| {
            recorded.lock().unwrap().push((delay.pending, first));
            Ok(())
        };
        let mut counts = [640, 640, 0].into_iter();
        wait_for_tx(
            10,
            POSITION,
            Instant::now() - Duration::from_micros(20_070),
            || Ok(counts.next().unwrap()),
            Some(&check),
        )?;
        assert_eq!(*observations.lock().unwrap(), [(640, true), (640, false)]);
        assert_eq!(counts.len(), 0);
        Ok(())
    }

    #[test]
    fn stuck_tx_reports_the_id_and_command_without_retrying_the_write() {
        let expired = Instant::now() - Duration::from_secs(1);
        let error = wait_for_tx(20, POSITION, expired, || Ok(6), None).unwrap_err();
        assert!(error.to_string().contains("ID 20, command 28: 6 bytes"));
        let error = wait_for_tx(24, 1, expired, || bail!("USB disconnected"), None).unwrap_err();
        assert_eq!(error.to_string(), "USB disconnected");
    }

    #[test]
    fn wire_format_and_filtering() -> Result<()> {
        let (p, n) = frame(10, 1, &[244, 1, 20, 0]);
        assert_eq!(&p[..n], &[85, 85, 10, 7, 1, 244, 1, 20, 0, 228]);
        let (limits, _) = frame(10, 21, &[0, 0, 232, 3]);
        assert_eq!(reply(&limits, 10, 21)?, Some(1000 << 16));
        let (valid, _) = frame(10, POSITION, &[244, 1]);
        let mut data = vec![85, 85, 10, 3, 28, 214];
        data.extend_from_slice(&valid[..7]);
        assert_eq!(reply(&data, 10, POSITION)?, None);
        data.push(0);
        assert_eq!(reply(&data, 10, POSITION)?, None);
        data.extend_from_slice(&valid[..8]);
        assert_eq!(reply(&data, 11, POSITION)?, None);
        assert_eq!(reply(&data, 10, POSITION)?, Some(500));
        assert!(reply(&frame(10, POSITION, &[255, 255]).0, 10, POSITION).is_err());
        Ok(())
    }
}
