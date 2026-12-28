"""Compare matched 50 Hz read-only WR2 traces. Never open robot devices."""

import json
from pathlib import Path
import sys

import numpy as np

from wr2.policies.bundle import PolicyBundle, file_sha256
from wr2.sim.real_world import HardwareBuild
from wr2.tools.qualify_runtime import DEFAULT_BUNDLE, STEPS, summarize
from wr2.tools.qualify_walk import command


TRIALS = ("1-python", "2-rust", "3-rust", "4-python")


def timing_ms(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return None
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Invalid interval or timestamp")
    return dict(
        zip(("p50", "p99", "max"), np.percentile(1000 * values, [50, 99, 100]).tolist())
    )


def measurements(ticks, period):
    """A snapshot may include a sample from before the trial or repeat a prior one."""
    starts = np.array([t["time_s"] for t in ticks])
    periods = np.diff(starts)
    if not np.all(periods > 0) or len(periods) < 1:
        raise ValueError("Non-increasing control clock")
    observed = np.array([t["observation_time_s"] for t in ticks])
    hardware = [t["hardware"] for t in ticks]
    leg_stamps = np.asarray(
        [
            [
                v
                for role in ("left_leg", "right_leg")
                for v in h["buses"][role]["position_time_s"]
            ]
            for h in hardware
        ],
        dtype=float,
    )
    if leg_stamps.shape != (len(ticks), 12):
        raise ValueError("Expected six encoders per leg")
    # Both runners use a common monotonic clock within one trial. Python's
    # per-board age precedes the observation timestamp, so recompute it here.
    ages = observed[:, None] - leg_stamps
    if np.isinf(ages).any() or np.any(ages < 0):
        raise ValueError("Invalid encoder age")
    gaps = np.diff(leg_stamps, axis=0)
    valid = np.isfinite(gaps)
    if np.any(gaps[valid] < 0):
        raise ValueError("Encoder timestamp moved backwards")
    intervals = gaps[valid & (gaps > 0) & (leg_stamps[:-1] >= starts[0])]
    read = np.array([t["read_s"] for t in ticks])
    policy = np.array([t["inference_s"] for t in ticks])
    return dict(
        period=periods,
        jitter=np.abs(periods - period),
        read=read,
        policy=policy,
        read_policy=read + policy,
        imu_age=np.max([h["imu_age_s"] for h in hardware], axis=1),
        leg_age=ages[np.isfinite(ages)],
        leg_interval=intervals,
        repeated=gaps[valid] == 0,
    )


def metrics(runs, deadline):
    # Never difference timestamps across process boundaries.
    pooled = {k: np.concatenate([run[k] for run in runs]) for k in runs[0]}
    repeats = pooled.pop("repeated")
    return dict(
        hz=1 / float(pooled["period"].mean()),
        late_intervals=int(np.count_nonzero(pooled["period"] > deadline)),
        intervals=len(pooled["period"]),
        repeated_leg_pct=100 * float(repeats.mean()) if repeats.size else None,
        missing_leg_samples=sum(
            (len(r["period"]) + 1) * 12 - len(r["leg_age"]) for r in runs
        ),
        **{k + "_ms": timing_ms(v) for k, v in pooled.items()},
    )


def compare(root):
    manifest = json.loads((root / "manifest.json").read_text())
    for path, field in [
        (root / "motors.yml", "config"),
        (root / "standing_pose.json", "pose"),
        (DEFAULT_BUNDLE / "manifest.json", "bundle"),
    ]:
        if file_sha256(path) != manifest[field + "_sha256"]:
            raise ValueError(f"Comparison artifact mismatch: {path}")
    c = PolicyBundle.load(DEFAULT_BUNDLE).contract
    build = HardwareBuild.load(root / "motors.yml", c)
    expected = command(c)
    deadline = c.control_period_s + build.config["timing"]["max_cycle_overrun_s"]
    report = {"manifest": manifest, "trials": {}, "pooled": {}}
    groups = {"python": [], "rust": []}
    for name in TRIALS:
        path = root / (name + ".jsonl")
        summary = summarize(path, build, c, walk=True)
        with path.open() as stream:
            header = json.loads(next(stream))
            ticks = [r for r in map(json.loads, stream) if r["event"] == "tick"]
        implementation = name.split("-")[1]
        if (
            header.get("read_only") is not True
            or header.get("tempo_divisor") != 2
            or header.get("action_delay_steps") != 0
            or header.get("max_steps") != STEPS
            or not np.allclose(
                [t["command"] for t in ticks], expected, rtol=0, atol=1e-7
            )
            or len(ticks) != STEPS
            or not summary["shutdown_complete"]
            or ("model_sha256" in header) != (implementation == "rust")
            or header.get("model_sha256", c.model_sha256) != c.model_sha256
        ):
            raise ValueError(f"{name}: incomplete or mismatched session")
        if any(
            t.get("target_units") is not None
            or t.get("sequence") is not None
            or "target_units" in t["hardware"]
            or t["index"] != i
            or any(
                b["write_commands"] or b["last_submit_s"] is not None
                for b in t["hardware"]["buses"].values()
            )
            for i, t in enumerate(ticks)
        ):
            raise ValueError(f"{name}: command activity or invalid tick sequence")
        run = measurements(ticks, c.control_period_s)
        groups[implementation].append(run)
        report["trials"][name] = dict(
            metrics=metrics([run], deadline), qualification=summary
        )
    for name, runs in groups.items():
        report["pooled"][name] = metrics(runs, deadline)
    return report


def main(root):
    result = compare(root)
    path = root / "comparison.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, trial in result["trials"].items():
        q = trial["qualification"]
        print(
            f"{name}   {q['ticks']} ticks   {q['imu_hz']:.1f} Hz IMU   "
            f"max IMU gap {q['max_imu_gap_s'] * 1000:.2f} ms   "
            f"{len(q.get('warnings', []))} warnings   errors {q['errors']}"
        )
    for name, row in result["pooled"].items():
        print(
            f"\n{name}   {row['hz']:.2f} Hz   late {row['late_intervals']}/{row['intervals']}   "
            f"repeated leg readings (%) {row['repeated_leg_pct']}   missing {row['missing_leg_samples']}"
        )
        print("milliseconds          median       p99       max")
        for key, metric in row.items():
            if key.endswith("_ms") and metric:
                print(
                    f"{key:<18} {metric['p50']:9.3f} {metric['p99']:9.3f} {metric['max']:9.3f}"
                )
    print(f"\nRead-only results in {path}. No delivery or motion qualification.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
