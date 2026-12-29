use super::{Calibration, Sample, normalize, rotate};
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr::NonNull};

unsafe extern "C" {
    fn wr2_fusion_new() -> *mut c_void;
    fn wr2_fusion_free(state: *mut c_void);
    fn wr2_offset(state: *mut c_void, gyro: *mut f32);
    fn wr2_fusion_step(
        state: *mut c_void,
        gyro: *const f32,
        accel: *const f32,
        dt: f32,
        gravity_valid: bool,
        q: *mut f32,
    ) -> bool;
}

pub(super) struct Estimator {
    state: NonNull<c_void>,
    calibration: Calibration,
    mount: [f32; 4],
    last: Option<f64>,
    count: u64,
    max_gap: f64,
}

impl Estimator {
    pub(super) fn new(calibration: Option<Calibration>, mount: [f32; 4]) -> Result<Self> {
        // The opaque C state belongs exclusively to the acquisition thread.
        let state = NonNull::new(unsafe { wr2_fusion_new() })
            .ok_or_else(|| anyhow::anyhow!("cannot allocate Fusion state"))?;
        Ok(Self {
            state,
            calibration: calibration.unwrap_or(Calibration {
                schema_version: 1,
                gyro_bias_rad_s: None,
                accel_bias_m_s2: None,
                accel_scale: None,
            }),
            mount,
            last: None,
            count: 0,
            max_gap: 0.,
        })
    }

    pub(super) fn update(&mut self, raw: [i16; 7], now: f64) -> Result<Option<Sample>> {
        ensure!(
            raw[..6].iter().all(|v| v.unsigned_abs() < 32760),
            "ICM saturation"
        );
        if self.last == Some(now) {
            return Ok(None);
        }
        let dt = now - self.last.unwrap_or(now);
        ensure!((0.0..=0.05).contains(&dt), "ICM acquisition gap {dt:.6}s");
        self.last = Some(now);
        self.count += 1;
        self.max_gap = self.max_gap.max(dt);
        let c = self.calibration;
        let accel: [f32; 3] = std::array::from_fn(|i| {
            (raw[i] as f32 * 8. / 32768. - c.accel_bias_m_s2.unwrap_or_default()[i] / 9.80665)
                * c.accel_scale.unwrap_or([1.; 3])[i]
        });
        let mut gyro: [f32; 3] = std::array::from_fn(|i| {
            raw[i + 3] as f32 * 2000. / 32768.
                - c.gyro_bias_rad_s.unwrap_or_default()[i].to_degrees()
        });
        let valid = (0.8..=1.2).contains(&accel.iter().map(|v| v * v).sum::<f32>().sqrt());
        // Offset estimation runs in sensor coordinates, AHRS in torso coordinates.
        // Each array remains live for its synchronous C call.
        unsafe {
            wr2_offset(self.state.as_ptr(), gyro.as_mut_ptr());
        }
        let gyro = rotate(self.mount, gyro);
        let accel = rotate(self.mount, accel);
        let mut q = [0.; 4];
        let ready = unsafe {
            wr2_fusion_step(
                self.state.as_ptr(),
                gyro.as_ptr(),
                accel.as_ptr(),
                dt as f32,
                valid,
                q.as_mut_ptr(),
            )
        };
        if !ready {
            return Ok(None);
        }
        Ok(Some(Sample {
            quaternion: normalize(q)?,
            gyro: gyro.map(f32::to_radians),
            accel_m_s2: Some(accel.map(|x| x * 9.80665)),
            quaternion_s: now,
            gyro_s: now,
            count: self.count,
            max_sample_gap_s: self.max_gap,
        }))
    }
}
impl Drop for Estimator {
    fn drop(&mut self) {
        // Only this owner frees the allocation returned by wr2_fusion_new.
        unsafe {
            wr2_fusion_free(self.state.as_ptr());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_and_gap() -> Result<()> {
        let mut estimator = Estimator::new(None, [1., 0., 0., 0.])?;
        let rest = [0, 0, 4096, 0, 0, 0, 0];
        for i in 0..700 {
            let report = estimator.update(rest, i as f64 / 200.)?;
            if i < 500 {
                assert!(report.is_none());
            }
            if i > 630 {
                assert_eq!(report.unwrap().quaternion, [1., 0., 0., 0.]);
            }
        }
        assert!(estimator.update(rest, 699. / 200.)?.is_none());
        assert!(estimator.update(rest, 3.6).is_err());
        Ok(())
    }
}
