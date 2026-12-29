//! HTD-45H bus servo protocol, Table 4. One transaction per request.
use anyhow::{Result, bail, ensure};

pub const POSITION: u8 = 28;
pub const HEALTH: [u8; 3] = [26, 27, 32]; // temperature, voltage in mV, torque enabled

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
        14 | 26 | 32 => 7,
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
    pub struct Htd(Box<dyn SerialPort>);
    impl Htd {
        pub fn open(port: &str) -> Result<Self> {
            Ok(Self(
                serialport::new(port, 115_200)
                    .timeout(Duration::from_millis(1))
                    .open()?,
            ))
        }
        fn write(&mut self, id: u8, cmd: u8, params: &[u8]) -> Result<()> {
            ensure!(id <= 253, "broadcast writes are forbidden");
            let (buf, n) = frame(id, cmd, params);
            ensure!(self.0.write(&buf[..n])? == n, "short HTD frame on ID {id}");
            self.0.flush()?;
            Ok(())
        }

        // Servo power can still be off when an attended launcher reaches the Pi.
        // Only poll identity here. Never retry a motion or a failed validation.
        pub fn wait_for_power(
            &mut self,
            id: u8,
            stop: &std::sync::atomic::AtomicBool,
        ) -> Result<()> {
            let start = Instant::now();
            let mut waiting = false;
            loop {
                ensure!(
                    !stop.load(std::sync::atomic::Ordering::Acquire),
                    "startup interrupted"
                );
                if let Some(actual) = self.query(id, 14)? {
                    ensure!(actual == u32::from(id), "servo ID mismatch on {id}");
                    return Ok(());
                }
                if !waiting {
                    println!(
                        "Waiting for servo power on ID {id}. Support WR2 before powering up. Ctrl-C cancels."
                    );
                    waiting = true;
                }
                ensure!(
                    start.elapsed() < Duration::from_secs(120),
                    "no reply from ID {id} after 120 s. Check power and bus wiring"
                );
                std::thread::sleep(Duration::from_millis(250));
            }
        }
        pub fn preflight(&mut self, m: &Motor) -> Result<[u16; 2]> {
            let id = m.id;
            let mut query = |cmd| {
                self.query(id, cmd)?
                    .with_context(|| format!("ID {id} did not answer query {cmd}"))
            };
            ensure!(query(14)? == u32::from(id), "servo ID mismatch on {id}");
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
            let v = query(23)?;
            let (low, high) = (v as u16, (v >> 16) as u16);
            ensure!(
                low > 0 && low <= 9600 && high >= 12600,
                "EEPROM voltage limits incompatible with ID {id}"
            );
            Ok([low, high])
        }
        fn query(&mut self, id: u8, cmd: u8) -> Result<Option<u32>> {
            self.0.clear(ClearBuffer::Input)?;
            self.write(id, cmd, &[])?;
            let deadline = Instant::now() + Duration::from_millis(8);
            let mut buf = [0; 128];
            let mut used = 0;
            while Instant::now() < deadline {
                match self.0.read(&mut buf[used..]) {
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
                cmd == POSITION || HEALTH.contains(&cmd),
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
