use super::{Config, Sample, SpiConfig, fusion::Estimator, multiply, normalize, rotate};
use anyhow::{Result, ensure};
use gpio_cdev::{Chip, LineHandle, LineRequestFlags};
use spidev::{SpiModeFlags, Spidev, SpidevOptions, SpidevTransfer};
use std::{
    fs::OpenOptions,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::sleep,
    time::{Duration, Instant},
};

fn ms(n: u64) {
    sleep(Duration::from_millis(n));
}
fn transfer(dev: &Spidev, data: &mut [u8]) -> Result<()> {
    dev.transfer(&mut SpidevTransfer::read_write_in_place(data))?;
    Ok(())
}

pub(super) fn run(
    config: Config,
    spi: SpiConfig,
    origin: Instant,
    stop: &AtomicBool,
    latest: &Mutex<super::Stream>,
) -> Result<()> {
    let mount = config.mount()?;
    let (device, mode, speed) = match spi {
        SpiConfig::Icm { mode, baudrate, .. } => (
            0,
            if mode == 3 {
                SpiModeFlags::SPI_MODE_3
            } else {
                SpiModeFlags::SPI_MODE_0
            },
            baudrate,
        ),
        SpiConfig::Bno {
            cs_pin, baudrate, ..
        } => (
            u8::from(cs_pin == 7),
            SpiModeFlags::SPI_MODE_3 | SpiModeFlags::SPI_NO_CS,
            baudrate,
        ),
    };
    let lock = OpenOptions::new()
        .create(true)
        .append(true)
        .open(std::env::temp_dir().join(format!("wr2-bno085-spi0-{device}.lock")))?;
    lock.try_lock()?;
    let mut dev = Spidev::open(format!("/dev/spidev0.{device}"))?;
    dev.configure(
        &SpidevOptions::new()
            .bits_per_word(8)
            .max_speed_hz(speed)
            .mode(mode)
            .build(),
    )?;
    match spi {
        SpiConfig::Icm { .. } => {
            let mut estimator = Estimator::new(config.calibration, mount)?;
            let icm = Icm::open(dev)?;
            let mut last = Instant::now();
            while !stop.load(Ordering::Acquire) {
                let reading = match icm.sample() {
                    Err(e) if crate::transient_io(&e) => {
                        latest.lock().unwrap().read_misses += 1;
                        None
                    }
                    result => result?,
                };
                if let Some(raw) = reading {
                    last = Instant::now();
                    let sample = estimator.update(raw, origin.elapsed().as_secs_f64())?;
                    latest.lock().unwrap().publish(sample);
                }
                ensure!(
                    last.elapsed() <= Duration::from_millis(50),
                    "ICM data-ready stream stalled"
                );
                sleep(Duration::from_micros(500));
            }
        }
        SpiConfig::Bno {
            cs_pin,
            int_pin,
            reset_pin,
            wake_pin,
            wake_on_send,
            sampling_hz,
            read_skip_bytes,
            ..
        } => {
            let mut chip = Chip::new("/dev/gpiochip0")?;
            let mut pin = |n: u8, flags| chip.get_line(n.into())?.request(flags, 1, "wr2-bno085");
            let mut sensor = Bno {
                cs: pin(cs_pin, LineRequestFlags::OUTPUT)?,
                irq: pin(int_pin, LineRequestFlags::INPUT)?,
                reset: pin(reset_pin, LineRequestFlags::OUTPUT)?,
                wake: wake_pin
                    .map(|n| pin(n, LineRequestFlags::OUTPUT))
                    .transpose()?,
                wake_on_send: wake_on_send.unwrap_or(true),
                skip: read_skip_bytes,
                dev,
                origin,
                seq: 0,
                ids: vec![],
                feature: None,
                quat: None,
                gyro: None,
                count: 0,
                max_gap: 0.,
            };
            sensor.init((1_000_000. / sampling_hz).round() as u32)?;
            while !stop.load(Ordering::Acquire) {
                for _ in 0..32 {
                    if sensor.irq.get_value()? != 0 {
                        break;
                    }
                    sensor.receive()?;
                    latest.lock().unwrap().publish(sensor.sample(mount)?);
                }
                sleep(Duration::from_micros(500));
            }
        }
    }
    Ok(())
}

fn reg(dev: &Spidev, address: u8) -> Result<u8> {
    let mut data = [address | 0x80, 0];
    transfer(dev, &mut data)?;
    Ok(data[1])
}
fn write(dev: &Spidev, address: u8, value: u8) -> Result<()> {
    transfer(dev, &mut [address, value])
}

struct Icm {
    dev: Spidev,
    big: bool,
}
impl Icm {
    fn open(dev: Spidev) -> Result<Self> {
        ms(100);
        for _ in 0..8 {
            ensure!(reg(&dev, 0x72)? == 0xe9, "wrong ICM-45686 identity");
        }
        let mut sensor = Self { dev, big: false };
        let dev = &sensor.dev;
        let interface = reg(dev, 0x2d)?;
        let drive = (reg(dev, 0x32)? & !0x0e) | 4;
        write(dev, 0x32, drive)?;
        write(dev, 0x7f, 2)?;
        ms(2);
        write(dev, 0x32, drive)?;
        write(dev, 0x2d, interface)?;
        ensure!(
            reg(dev, 0x19)? & 0x80 != 0 && reg(dev, 0x7f)? & 2 == 0 && reg(dev, 0x72)? == 0xe9,
            "ICM reset failed"
        );
        sleep(Duration::from_micros(4));
        transfer(dev, &mut [0x7c, 0xa2, 0x67])?;
        sleep(Duration::from_micros(4));
        sensor.big = reg(dev, 0x7e)? & 2 != 0;
        // ±8 g, ±2000 dps, 200 Hz. Poll the latched status bit as in Python.
        for (addr, v, mask) in [
            (0x1b, 0x28, 0x7f),
            (0x1c, 0x18, 0xff),
            (0x18, 3, 7),
            (0x16, 4, 0xff),
            (0x10, 15, 15),
        ] {
            write(dev, addr, v)?;
            ensure!(
                reg(dev, addr)? & mask == v & mask,
                "ICM register {addr:#x} readback failed"
            );
        }
        ms(100);
        reg(dev, 0x19)?;
        Ok(sensor)
    }
    fn sample(&self) -> Result<Option<[i16; 7]>> {
        if reg(&self.dev, 0x19)? & 4 == 0 {
            return Ok(None);
        }
        let mut raw = [0; 15];
        raw[0] = 0x80;
        transfer(&self.dev, &mut raw)?;
        Ok(Some(std::array::from_fn(|i| {
            let pair = [raw[2 * i + 1], raw[2 * i + 2]];
            if self.big {
                i16::from_be_bytes(pair)
            } else {
                i16::from_le_bytes(pair)
            }
        })))
    }
}
impl Drop for Icm {
    fn drop(&mut self) {
        let _ = write(&self.dev, 0x16, 0);
        let _ = write(&self.dev, 0x10, 0);
    }
}

struct Bno {
    dev: Spidev,
    cs: LineHandle,
    irq: LineHandle,
    reset: LineHandle,
    wake: Option<LineHandle>,
    wake_on_send: bool,
    skip: usize,
    origin: Instant,
    seq: u8,
    ids: Vec<[u8; 14]>,
    feature: Option<(u8, u32)>,
    quat: Option<(u8, [f32; 4], f64)>,
    gyro: Option<(u8, [f32; 3], f64)>,
    count: u64,
    max_gap: f64,
}
impl Bno {
    fn init(&mut self, interval: u32) -> Result<()> {
        ensure!(interval > 0, "invalid BNO interval");
        self.reset.set_value(0)?;
        ms(20);
        self.reset.set_value(1)?;
        for _ in 0..2 {
            self.wait_ready(Instant::now() + Duration::from_secs(1))?;
            self.receive()?;
        }
        self.send(&[0xf9, 0])?;
        let end = Instant::now() + Duration::from_secs(2);
        while self.ids.len() < 4 {
            self.wait_ready(end)?;
            self.receive()?;
        }
        for kind in [2, 8] {
            let mut feature = [0; 17];
            feature[..2].copy_from_slice(&[0xfd, kind]);
            feature[5..9].copy_from_slice(&interval.to_le_bytes());
            self.feature = None;
            self.send(&feature)?;
            let end = Instant::now() + Duration::from_secs(2);
            while self.feature != Some((kind, interval)) {
                self.wait_ready(end)?;
                self.receive()?;
            }
        }
        Ok(())
    }
    fn wait_ready(&self, until: Instant) -> Result<()> {
        while Instant::now() < until {
            if self.irq.get_value()? == 0 {
                return Ok(());
            }
            sleep(Duration::from_micros(500));
        }
        anyhow::bail!("BNO085 interrupt timed out")
    }
    fn receive(&mut self) -> Result<()> {
        self.exchange(vec![0; 4 + self.skip], false)
    }
    fn send(&mut self, payload: &[u8]) -> Result<()> {
        let mut frame = vec![(payload.len() + 4) as u8, 0, 2, self.seq];
        self.seq = self.seq.wrapping_add(1);
        frame.extend_from_slice(payload);
        self.exchange(frame, true)
    }
    fn exchange(&mut self, mut frame: Vec<u8>, sending: bool) -> Result<()> {
        if sending
            && self.wake_on_send
            && let Some(w) = &self.wake
        {
            w.set_value(0)?;
            ms(2);
            ensure!(w.get_value()? == 0, "BNO wake line stayed high");
            self.wait_ready(Instant::now() + Duration::from_millis(500))?;
        }
        self.cs.set_value(0)?;
        let result = (|| -> Result<()> {
            if let Some(w) = &self.wake {
                w.set_value(1)?;
            }
            transfer(&self.dev, &mut frame)?;
            let p = if frame[..self.skip].iter().all(|v| *v == 0) {
                self.skip
            } else {
                0
            };
            let n = (u16::from_le_bytes([frame[p], frame[p + 1]]) & 0x7fff) as usize;
            let ch = frame[p + 2];
            if sending && (n < 4 || ch >= 6) {
                return Ok(());
            }
            ensure!(n >= 4 && ch < 6, "bad SHTP header");
            let old = frame.len();
            frame.resize(n + p, 0);
            if old < frame.len() {
                for chunk in frame[old..].chunks_mut(4096) {
                    transfer(&self.dev, chunk)?;
                }
            }
            self.parse(ch, &frame[p + 4..])
        })();
        self.cs.set_value(1)?;
        result
    }
    fn parse(&mut self, ch: u8, mut body: &[u8]) -> Result<()> {
        if ch == 2 && body.first() == Some(&0xf8) {
            ensure!(
                body.len() == 14 || body.len().is_multiple_of(16),
                "bad product ID"
            );
            for data in body.chunks(16) {
                ensure!(data[0] == 0xf8, "invalid BNO product ID");
                let id = data[..14].try_into().unwrap();
                if !self.ids.contains(&id) {
                    self.ids.push(id);
                }
            }
        }
        if ch == 2 && body.len() >= 17 && body[0] == 0xfc {
            self.feature = Some((body[1], u32::from_le_bytes(body[5..9].try_into().unwrap())));
        }
        if !matches!(ch, 3 | 4) {
            return Ok(());
        }
        let now = self.origin.elapsed().as_secs_f64();
        while !body.is_empty() {
            let n = match body[0] {
                0xfb | 0xfa => 5,
                2 => 10,
                8 => 12,
                _ => anyhow::bail!("unknown BNO report"),
            };
            ensure!(body.len() >= n, "truncated BNO report");
            let v = |i: usize| i16::from_le_bytes([body[4 + 2 * i], body[5 + 2 * i]]) as f32;
            if body[0] == 2 && self.gyro.is_none_or(|r| r.0 != body[1]) {
                self.gyro = Some((body[1], [v(0) / 512., v(1) / 512., v(2) / 512.], now));
            }
            if body[0] == 8 && self.quat.is_none_or(|r| r.0 != body[1]) {
                let q = [v(3), v(0), v(1), v(2)].map(|x| x / 16384.);
                ensure!(
                    body[2] & 3 != 0
                        && (q.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.).abs() <= 0.1,
                    "invalid BNO rotation"
                );
                if let Some((_, _, t)) = self.quat {
                    self.max_gap = self.max_gap.max(now - t);
                }
                self.quat = Some((body[1], q, now));
                self.count += 1;
            }
            body = &body[n..];
        }
        Ok(())
    }
    fn sample(&self, mount: [f32; 4]) -> Result<Option<Sample>> {
        let (Some((_, q, quaternion_s)), Some((_, g, gyro_s))) = (self.quat, self.gyro) else {
            return Ok(None);
        };
        let [w, x, y, z] = mount;
        Ok(Some(Sample {
            quaternion: multiply(normalize(q)?, [w, -x, -y, -z])?,
            gyro: rotate(mount, g),
            accel_m_s2: None,
            quaternion_s,
            gyro_s,
            count: self.count,
            max_sample_gap_s: self.max_gap,
        }))
    }
}
impl Drop for Bno {
    fn drop(&mut self) {
        let _ = self.cs.set_value(1);
        if let Some(w) = &self.wake {
            let _ = w.set_value(1);
        }
    }
}
