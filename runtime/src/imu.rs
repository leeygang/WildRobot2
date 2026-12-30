//! Torso-frame sensors. All sample times use the same monotonic epoch as the buses.
use crate::policy::normalize;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::Instant,
};

#[cfg(any(target_os = "linux", test))]
mod fusion;
#[cfg(target_os = "linux")]
mod linux;

#[derive(Deserialize, Clone, Default)]
#[serde(default)]
pub struct Config {
    sensor: Option<String>,
    axis_map: Option<[String; 3]>,
    level_quat_wxyz: Option<[f32; 4]>,
    calibration: Option<Calibration>,
}
#[derive(Deserialize, Clone, Copy)]
struct Calibration {
    schema_version: u8,
    gyro_bias_rad_s: Option<[f32; 3]>,
    accel_bias_m_s2: Option<[f32; 3]>,
    accel_scale: Option<[f32; 3]>,
}

#[derive(Deserialize, Clone, Copy)]
#[serde(untagged)]
pub enum SpiConfig {
    Icm {
        bus: u8,
        device: u8,
        mode: u8,
        baudrate: u32,
        int_pin: Option<u8>,
    },
    Bno {
        cs_pin: u8,
        reset_pin: u8,
        int_pin: u8,
        wake_pin: Option<u8>,
        #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
        wake_on_send: Option<bool>,
        baudrate: u32,
        sampling_hz: f64,
        read_skip_bytes: usize,
    },
}

pub fn multiply(a: [f32; 4], b: [f32; 4]) -> Result<[f32; 4]> {
    let [w, x, y, z] = a;
    let [u, i, j, k] = b;
    normalize([
        w * u - x * i - y * j - z * k,
        w * i + x * u + y * k - z * j,
        w * j - x * k + y * u + z * i,
        w * k + x * j - y * i + z * u,
    ])
}

#[cfg(any(target_os = "linux", test))]
fn rotate(q: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let [w, x, y, z] = q;
    let [a, b, c] = v;
    let dot = x * a + y * b + z * c;
    let cross = [y * c - z * b, z * a - x * c, x * b - y * a];
    std::array::from_fn(|i| (2. * w * w - 1.) * v[i] + 2. * dot * q[i + 1] + 2. * w * cross[i])
}

impl Config {
    fn mount(&self) -> Result<[f32; 4]> {
        let Some(axes) = &self.axis_map else {
            ensure!(self.level_quat_wxyz.is_none(), "trim requires axis_map");
            return Ok([1., 0., 0., 0.]);
        };
        let mut m = [[0i32; 3]; 3];
        for (r, a) in axes.iter().enumerate() {
            let [sign, axis] = *a.as_bytes() else {
                anyhow::bail!("invalid imu axis")
            };
            ensure!(
                matches!(sign, b'+' | b'-') && (b'X'..=b'Z').contains(&axis),
                "invalid imu axis"
            );
            m[r][(axis - b'X') as usize] = if sign == b'+' { 1 } else { -1 };
        }
        let [a, b, c] = m;
        ensure!(
            a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
                == 1,
            "imu axes must form a right-handed basis"
        );
        let trace = a[0] + b[1] + c[2];
        let q = if trace > -1 {
            [1 + trace, c[1] - b[2], a[2] - c[0], b[0] - a[1]]
        } else {
            let i = (0..3).max_by_key(|&r| m[r][r]).unwrap();
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            let mut q = [0; 4];
            q[i + 1] = 1 + m[i][i] - m[j][j] - m[k][k];
            q[j + 1] = m[j][i] + m[i][j];
            q[k + 1] = m[k][i] + m[i][k];
            q
        };
        let nominal = normalize(q.map(|x| x as f32))?;
        if let Some(trim) = self.level_quat_wxyz {
            ensure!(
                (trim.iter().map(|v| v * v).sum::<f32>().sqrt() - 1.).abs() < 2e-5
                    && trim[3].abs() <= 1e-6
                    && trim[0].abs() >= 5f32.to_radians().cos(),
                "invalid IMU level correction"
            );
            multiply(trim, nominal)
        } else {
            Ok(nominal)
        }
    }

    pub fn validate(&self, spi: &SpiConfig) -> Result<()> {
        self.mount()?;
        match *spi {
            SpiConfig::Icm {
                bus,
                device,
                mode,
                baudrate,
                int_pin,
            } => {
                ensure!(
                    self.sensor.as_deref().unwrap_or("icm45686") == "icm45686"
                        && bus == 0
                        && device == 0
                        && matches!(mode, 0 | 3)
                        && (50_000..=24_000_000).contains(&baudrate)
                        && matches!(int_pin, None | Some(17)),
                    "invalid ICM SPI configuration"
                );
                if let Some(c) = self.calibration {
                    ensure!(
                        c.schema_version == 1
                            && c.gyro_bias_rad_s
                                .unwrap_or_default()
                                .iter()
                                .map(|v| v * v)
                                .sum::<f32>()
                                <= 0.04
                            && c.accel_bias_m_s2
                                .unwrap_or_default()
                                .iter()
                                .all(|v| v.abs() <= 2.)
                            && c.accel_scale
                                .unwrap_or([1.; 3])
                                .iter()
                                .all(|v| (0.8..=1.2).contains(v)),
                        "invalid ICM calibration"
                    );
                }
            }
            SpiConfig::Bno {
                cs_pin,
                int_pin,
                reset_pin,
                wake_pin,
                baudrate,
                sampling_hz,
                read_skip_bytes,
                wake_on_send: _,
            } => {
                let mut pins = vec![cs_pin, int_pin, reset_pin];
                pins.extend(wake_pin);
                ensure!(
                    self.sensor.as_deref().unwrap_or("bno085") == "bno085"
                        && matches!(cs_pin, 7 | 8)
                        && pins
                            .iter()
                            .enumerate()
                            .all(|(i, p)| *p <= 27 && !pins[..i].contains(p))
                        && baudrate > 0
                        && sampling_hz.is_finite()
                        && sampling_hz > 0.
                        && read_skip_bytes <= 2,
                    "invalid BNO085 configuration"
                );
            }
        }
        Ok(())
    }

    pub fn calibrated(&self, spi: SpiConfig) -> bool {
        matches!(spi, SpiConfig::Bno { .. })
            || (self.axis_map.is_some()
                && self.calibration.is_some_and(|c| {
                    c.gyro_bias_rad_s.is_some()
                        && c.accel_bias_m_s2.is_some()
                        && c.accel_scale.is_some()
                }))
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Sample {
    pub quaternion: [f32; 4],
    pub gyro: [f32; 3],
    pub accel_m_s2: Option<[f32; 3]>,
    pub quaternion_s: f64,
    pub gyro_s: f64,
    #[serde(rename = "sample_count")]
    pub count: u64,
    pub max_sample_gap_s: f64,
}

#[derive(Default)]
struct Stream {
    latest: Option<Sample>,
    trace: Vec<Sample>,
    read_misses: u64,
}

impl Stream {
    #[cfg(any(target_os = "linux", test))]
    fn publish(&mut self, sample: Option<Sample>) {
        self.latest = sample;
        if let Some(s) = sample
            && self.trace.len() < self.trace.capacity()
        {
            self.trace.push(s);
        }
    }
}

pub struct Imu {
    latest: Arc<Mutex<Stream>>,
    task: Option<JoinHandle<Result<()>>>,
    stop: Arc<AtomicBool>,
}

impl Imu {
    #[cfg(not(target_os = "linux"))]
    pub fn open(_: Config, _: SpiConfig, _: Instant, _: Arc<AtomicBool>) -> Result<Self> {
        anyhow::bail!("physical SPI devices require Linux")
    }

    #[cfg(target_os = "linux")]
    pub fn open(
        config: Config,
        spi: SpiConfig,
        origin: Instant,
        stop: Arc<AtomicBool>,
    ) -> Result<Self> {
        let latest = Arc::new(Mutex::new(Stream::default()));
        let samples = latest.clone();
        // A bus shutdown must not truncate the post-release measurement.
        // A failed acquisition thread still stops every bus immediately.
        let shutdown = Arc::new(AtomicBool::new(false));
        let signal = shutdown.clone();
        let task = std::thread::Builder::new()
            .name("wr2-imu".into())
            .spawn(move || {
                let result = linux::run(config, spi, origin, &signal, &samples);
                stop.store(true, Ordering::Release);
                result
            })?;
        Ok(Self {
            latest,
            stop: shutdown,
            task: Some(task),
        })
    }
    pub fn sample(&self) -> Result<Sample> {
        self.latest
            .lock()
            .unwrap()
            .latest
            .context("waiting for initialized IMU")
    }
    pub fn record(&self) {
        self.latest.lock().unwrap().trace = Vec::with_capacity(8192);
    }
    pub fn take_trace(&self) -> Vec<Sample> {
        std::mem::take(&mut self.latest.lock().unwrap().trace)
    }
    pub fn read_misses(&self) -> u64 {
        self.latest.lock().unwrap().read_misses
    }
    pub fn close(&mut self) -> Result<()> {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.task.take() {
            t.join()
                .map_err(|_| anyhow::anyhow!("IMU worker panic"))??;
        }
        Ok(())
    }
}
impl Drop for Imu {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn axes_and_level_must_be_physical() -> Result<()> {
        let mut c = Config {
            axis_map: Some(["+Y".into(), "-X".into(), "+Z".into()]),
            ..Default::default()
        };
        let v = rotate(c.mount()?, [1., 2., 3.]);
        assert!((v[0] - 2.).abs() < 1e-5 && (v[1] + 1.).abs() < 1e-5 && (v[2] - 3.).abs() < 1e-5);
        c.level_quat_wxyz = Some([0.995, 0., 0., 0.1]);
        assert!(c.mount().is_err());
        c.level_quat_wxyz = None;
        c.axis_map.as_mut().unwrap()[1] = "+X".into();
        assert!(c.mount().is_err());
        Ok(())
    }
}
