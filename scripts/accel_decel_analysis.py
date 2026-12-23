#!/usr/bin/env python3
"""
accel_decel_analysis.py - Compare ECU-derived acceleration with the IMU, split by DBW state.

Signals read from the bag:
  /ECU/speed               std_msgs/Float32  km/h, no header (bag time is used)
  /zed/zed_node/imu/data   sensor_msgs/Imu   linear_acceleration in m/s^2, gravity included
  /status/model_enable     std_msgs/Bool     DBW stand-in, see below
  /commands/stop           std_msgs/Bool     True during a brake sequence
  /ECU/throttle            std_msgs/Float32  valve command, 0 = closed

DBW state: the stack has no drive-by-wire topic. /status/model_enable is a 1 Hz
heartbeat that is only ever True, so DBW is ON while the heartbeat is fresh
(--dbw-timeout) and OFF otherwise. This really means "autonomy stack running".
For a real on/off Bool topic use: --dbw-topic /my/topic --dbw-timeout 0

Method: the ECU speed is resampled on a uniform grid and differentiated with a
Savitzky-Golay filter. The IMU acceleration is integrated and goes through the
same filter, so both curves have the same bandwidth and no relative delay.

Limits:
  - Braking or throttle applied by a human driver is not on any topic, so it can
    be reported as coasting or as acceleration with DBW OFF.
  - The IMU measures gravity on slopes. --remove-imu-bias only removes a constant
    offset (sensor bias, mounting tilt), not changes in road slope.
  - The IMU forward axis is assumed to be +x (ROS convention). Check the
    correlation in the summary, and change it with --imu-axis / --imu-sign.

Usage (in a terminal with ROS 2 sourced):
  python3 scripts/accel_decel_analysis.py ~/bags/my_bag --remove-imu-bias --out results
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.signal import savgol_filter

KMH_TO_MS = 1.0 / 3.6
SPEED_DEADBAND_KMH = 2.016  # below this the ECU speed is unreliable (see speed_bag_plot.py)
MAX_CLOCK_OFFSET = 0.5  # s, max header/bag clock offset before falling back to bag time
STATIONARY_MIN_S = 2.0  # s, shortest stop used to estimate the IMU bias
POLYORDER = 2  # Savitzky-Golay polynomial order

DBW_UNKNOWN, DBW_OFF, DBW_ON = -1, 0, 1
DBW_NAMES = {DBW_ON: "ON", DBW_OFF: "OFF", DBW_UNKNOWN: "UNKNOWN"}


def warn(text):
    print(f"[WARN] {text}", file=sys.stderr)


# ------------------------------------------------------
# Bag reading (the only part that needs ROS 2)
# ------------------------------------------------------
def storage_id(path):
    """Return the rosbag2 storage plugin of a bag folder or of a single bag file."""
    meta = path / "metadata.yaml"
    if meta.is_file():
        import yaml

        with open(meta) as f:
            return yaml.safe_load(f)["rosbag2_bagfile_information"]["storage_identifier"]
    is_mcap = path.suffix == ".mcap" or (path.is_dir() and any(path.glob("*.mcap")))
    return "mcap" if is_mcap else "sqlite3"


def read_bag(path, getters):
    """
    Read the topics in `getters` ({topic: function(msg) -> float}).

    Returns {topic: (t, values)} with t in seconds. Topics missing from the bag are
    left out, topics without messages have empty arrays.
    """
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id=storage_id(path)),
        rosbag2_py.ConverterOptions("", ""),
    )
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topics = [t for t in getters if t in types]
    if not topics:
        raise SystemExit("None of the topics is in the bag. Available:\n  " + "\n  ".join(types))
    msg_types = {t: get_message(types[t]) for t in topics}
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))

    rows = {t: [] for t in topics}
    while reader.has_next():
        topic, data, bag_ns = reader.read_next()
        msg = deserialize_message(data, msg_types[topic])
        stamp = msg.header.stamp if hasattr(msg, "header") else None
        header_ns = stamp.sec * 10**9 + stamp.nanosec if stamp else 0
        rows[topic].append((bag_ns, header_ns, getters[topic](msg)))

    return {t: select_time(t, r) for t, r in rows.items()}


def select_time(topic, rows):
    """Use header.stamp when every message has a valid one, otherwise the bag time."""
    if not rows:
        return np.empty(0), np.empty(0)
    bag_ns = np.array([r[0] for r in rows], dtype=np.int64)
    header_ns = np.array([r[1] for r in rows], dtype=np.int64)
    values = np.array([r[2] for r in rows], dtype=float)

    t_ns = bag_ns
    if np.all(header_ns > 0):
        offset = float(np.median(bag_ns - header_ns)) * 1e-9
        if abs(offset) <= MAX_CLOCK_OFFSET:
            t_ns = header_ns
        else:
            warn(f"{topic}: header clock is {offset:+.2f} s off the bag clock, using bag time")
    return t_ns * 1e-9, values


# ------------------------------------------------------
# Signal processing
# ------------------------------------------------------
def clean(t, x):
    """Drop non-finite samples, sort by time and average samples with the same timestamp."""
    ok = np.isfinite(t) & np.isfinite(x)
    t_unique, inverse = np.unique(t[ok], return_inverse=True)
    return t_unique, np.bincount(inverse, weights=x[ok]) / np.bincount(inverse)


def resample(t, x, grid, max_gap):
    """Linear interpolation, NaN outside the data and inside gaps longer than max_gap."""
    if len(t) < 2:
        return np.full(len(grid), np.nan)
    out = np.interp(grid, t, x, left=np.nan, right=np.nan)
    right = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    out[(t[right] - t[right - 1]) > max_gap] = np.nan
    return out


def runs(mask):
    """Return the (start, stop) index pairs of the True runs in mask."""
    edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def savgol(v, dt, window, deriv):
    """Savitzky-Golay on each NaN-free run. Half a window at both ends of a run is NaN."""
    out = np.full(len(v), np.nan)
    half = window // 2
    for i, j in runs(np.isfinite(v)):
        if j - i >= window:
            y = savgol_filter(v[i:j], window, POLYORDER, deriv=deriv, delta=dt)
            out[i + half:j - half] = y[half:len(y) - half]
    return out


def hold(t, x, grid, timeout=0.0):
    """
    Step interpolation: value of the last message at each grid time.

    NaN before the first message and, if timeout > 0, when the last one is too old.
    """
    if len(t) == 0:
        return np.full(len(grid), np.nan)
    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    last = np.searchsorted(t, grid, side="right") - 1
    out = np.where(last >= 0, x[last], np.nan)
    if timeout > 0:
        out[grid - t[last] > timeout] = np.nan
    return out


def dbw_state(series, grid, timeout):
    """DBW_ON / DBW_OFF / DBW_UNKNOWN on the grid."""
    if series is None or len(series[0]) == 0:
        return np.full(len(grid), DBW_UNKNOWN)
    value = hold(*series, grid, timeout)
    # Heartbeat mode: silence means OFF. Hold mode: nothing is known before the first message.
    silent = DBW_OFF if timeout > 0 else DBW_UNKNOWN
    return np.where(np.isnan(value), silent, np.where(value > 0, DBW_ON, DBW_OFF))


def analyse(data, args):
    """Synchronize all the signals on one time axis. Returns a dict of arrays."""
    t_ecu, v_kmh = clean(*data[args.speed_topic])
    if len(t_ecu) < 2:
        raise SystemExit(f"Not enough messages on {args.speed_topic}")

    dt = 1.0 / args.rate
    window = max(int(round(args.window * args.rate)) | 1, POLYORDER + 3)
    half = window // 2
    grid = np.arange(t_ecu[0], t_ecu[-1], dt)

    v_raw = resample(t_ecu, v_kmh * KMH_TO_MS, grid, args.max_gap)
    a_ecu = savgol(v_raw, dt, window, deriv=1)
    if not np.isfinite(a_ecu).any():
        raise SystemExit("ECU speed has no continuous stretch longer than the filter window")

    # Integrating first applies the same filter to both signals and averages the IMU
    # vibration instead of aliasing it.
    a_imu = np.full(len(grid), np.nan)
    if args.imu_topic in data:
        t_imu, a = clean(*data[args.imu_topic])
        if len(t_imu) > 1:
            area = np.diff(t_imu) * (a[1:] + a[:-1]) / 2
            v_imu = args.imu_sign * np.concatenate(([0.0], np.cumsum(area)))
            a_imu = savgol(resample(t_imu, v_imu, grid, args.max_gap), dt, window, deriv=1)
    if not np.isfinite(a_imu).any():
        warn(f"No usable IMU data on {args.imu_topic}: ECU-only results")

    imu_bias = 0.0
    if args.remove_imu_bias and np.isfinite(a_imu).any():
        still = np.zeros(len(grid), dtype=bool)
        for i, j in runs(v_raw <= args.stationary_speed * KMH_TO_MS):
            if j - i > window and (j - i) * dt >= STATIONARY_MIN_S:
                still[i + half:j - half] = True  # keep the filter window inside the stop
        still &= np.isfinite(a_imu)
        if still.any():
            imu_bias = float(np.mean(a_imu[still]))
            a_imu = a_imu - imu_bias
        else:
            warn("No stationary period found: IMU bias NOT removed (see --stationary-speed)")

    # The filter must not see any sample below the deadband
    above = np.nan_to_num(v_raw) > SPEED_DEADBAND_KMH * KMH_TO_MS
    valid = binary_erosion(above, np.ones(window), border_value=1) & np.isfinite(a_ecu)

    dbw = data.get(args.dbw_topic)
    if dbw is None or len(dbw[0]) == 0:
        warn(f"No messages on {args.dbw_topic}: DBW state is UNKNOWN")
    elif args.dbw_timeout > 0:
        period = np.median(np.diff(np.sort(dbw[0]))) if len(dbw[0]) > 1 else np.inf
        if period > args.dbw_timeout:
            warn(f"{args.dbw_topic} is slower than --dbw-timeout. If it is published only on "
                 "change, use --dbw-timeout 0")

    for topic in (args.stop_topic, args.throttle_topic):
        if topic not in data:
            warn(f"{topic} is not in the bag: coasting cannot exclude its effect")
    empty = (np.empty(0), np.empty(0))
    return {
        "t": grid - grid[0],
        "t_ros": grid,
        "v_raw": v_raw,
        "v": savgol(v_raw, dt, window, deriv=0),
        "a_ecu": a_ecu,
        "a_imu": a_imu,
        "dbw": dbw_state(dbw, grid, args.dbw_timeout),
        "stop": np.nan_to_num(hold(*data.get(args.stop_topic, empty), grid)) > 0,
        "throttle": hold(*data.get(args.throttle_topic, empty), grid),
        "valid": valid,
        "imu_bias": imu_bias,
        "dt": dt,
    }


# ------------------------------------------------------
# Metrics and outputs
# ------------------------------------------------------
def summarize(r, threshold):
    """Return one metrics dict per DBW state found in the bag, plus one for the whole bag."""
    a, imu, dt = r["a_ecu"], r["a_imu"], r["dt"]
    decel = a < -threshold
    powered = np.nan_to_num(r["throttle"]) > 0
    phases = {
        "accel": a > threshold,
        "decel": decel,
        "braking": decel & r["stop"],
        "coasting": decel & ~r["stop"] & ~powered,
    }
    states = [(DBW_NAMES[s], r["dbw"] == s) for s in DBW_NAMES if np.any(r["dbw"] == s)]

    rows = []
    for name, in_state in states + [("ALL", np.ones(len(a), dtype=bool))]:
        used = in_state & r["valid"]
        row = {"dbw": name, "total_s": in_state.sum() * dt, "analysed_s": used.sum() * dt}
        for phase, mask in phases.items():
            m = mask & used
            peak = np.max if phase == "accel" else np.min
            row[f"{phase}_s"] = m.sum() * dt
            row[f"{phase}_mean"] = np.mean(a[m]) if m.any() else np.nan
            row[f"{phase}_peak"] = peak(a[m]) if m.any() else np.nan
            both = m & np.isfinite(imu)
            row[f"{phase}_imu_mean"] = np.mean(imu[both]) if both.any() else np.nan

        both = used & np.isfinite(imu)
        diff = a[both] - imu[both]
        row["rmse"] = np.sqrt(np.mean(diff**2)) if both.any() else np.nan
        row["ecu_minus_imu"] = np.mean(diff) if both.any() else np.nan
        varies = both.sum() > 2 and np.std(a[both]) > 0 and np.std(imu[both]) > 0
        row["correlation"] = np.corrcoef(a[both], imu[both])[0, 1] if varies else np.nan
        rows.append(row)
    return rows


def print_summary(rows, r, args):
    print(f"\nThreshold +/-{args.accel_threshold} m/s^2, speed above {SPEED_DEADBAND_KMH} km/h, "
          f"IMU bias removed: {r['imu_bias']:+.3f} m/s^2")
    columns = ("time [s]", "ECU mean", "ECU peak", "IMU mean")
    for row in rows:
        print(f"\nDBW {row['dbw']}: {row['total_s']:.1f} s, analysed {row['analysed_s']:.1f} s")
        print(f"  {'[m/s^2]':<10}" + "".join(f"{h:>10}" for h in columns))
        for phase in ("accel", "decel", "braking", "coasting"):
            print(f"  {phase:<10}{row[phase + '_s']:>10.1f}{row[phase + '_mean']:>10.3f}"
                  f"{row[phase + '_peak']:>10.3f}{row[phase + '_imu_mean']:>10.3f}")
        print(f"  ECU vs IMU: RMSE {row['rmse']:.3f}, "
              f"mean difference {row['ecu_minus_imu']:+.3f}, correlation {row['correlation']:.2f}")
    print("\nbraking = decel with stop command; coasting = decel without stop or throttle command")
    if rows[-1]["correlation"] < -0.3:
        warn("ECU and IMU accelerations have opposite signs: check --imu-axis and --imu-sign")


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def save_series(path, r):
    columns = {
        "t_ros_s": [f"{x:.6f}" for x in r["t_ros"]],
        "t_s": [f"{x:.3f}" for x in r["t"]],
        "speed_raw_ms": [f"{x:.4f}" for x in r["v_raw"]],
        "speed_ms": [f"{x:.4f}" for x in r["v"]],
        "accel_ecu_ms2": [f"{x:.4f}" for x in r["a_ecu"]],
        "accel_imu_ms2": [f"{x:.4f}" for x in r["a_imu"]],
        "dbw": [DBW_NAMES[s] for s in r["dbw"]],
        "stop_cmd": r["stop"].astype(int),
        "throttle_cmd": r["throttle"],
        "analysed": r["valid"].astype(int),
    }
    write_csv(path, columns, zip(*columns.values()))


def plot(path, r, title, show):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_v, ax_a) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    t = r["t"]
    ax_v.plot(t, r["v"], color="#257de0", linewidth=2)
    ax_v.set_ylabel("ECU speed [m/s]")
    ax_v.set_title(title, loc="left")

    if np.isfinite(r["a_imu"]).any():
        ax_a.plot(t, r["a_imu"], color="#f47230", linewidth=1.5, label="IMU")
    # Outside the analysed range the ECU acceleration is not reliable
    ax_a.plot(t, np.where(r["valid"], r["a_ecu"], np.nan), color="#257de0", linewidth=2,
              label=f"ECU (dv/dt, above {SPEED_DEADBAND_KMH} km/h)")
    ax_a.axhline(0, color="#666666", linewidth=0.8)
    ax_a.set_ylabel("Longitudinal accel. [m/s²]")
    ax_a.set_xlabel("Time [s]")

    for ax in (ax_v, ax_a):
        for n, (i, j) in enumerate(runs(r["dbw"] == DBW_ON)):
            ax.axvspan(t[i], t[j - 1], color="#666666", alpha=0.12, linewidth=0,
                       label="DBW ON" if n == 0 else None)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right", frameon=False, ncol=3)
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("bag", type=Path, help="bag folder, or a single .db3 / .mcap file")
    p.add_argument("--out", type=Path, default=Path("accel_analysis"), help="output folder")
    p.add_argument("--speed-topic", default="/ECU/speed", help="speed topic in km/h")
    p.add_argument("--imu-topic", default="/zed/zed_node/imu/data")
    p.add_argument("--dbw-topic", default="/status/model_enable")
    p.add_argument("--stop-topic", default="/commands/stop")
    p.add_argument("--throttle-topic", default="/ECU/throttle")
    p.add_argument("--dbw-timeout", type=float, default=2.5,
                   help="heartbeat timeout in s, 0 = hold the last value (default: 2.5)")
    p.add_argument("--imu-axis", choices="xyz", default="x", help="forward axis (default: x)")
    p.add_argument("--imu-sign", type=int, choices=(1, -1), default=1,
                   help="-1 if the axis points backwards")
    p.add_argument("--remove-imu-bias", action="store_true",
                   help="subtract the mean IMU acceleration measured while stationary")
    p.add_argument("--stationary-speed", type=float, default=0.1,
                   help="highest ECU speed in km/h considered stationary (default: 0.1)")
    p.add_argument("--rate", type=float, default=50.0, help="common time axis in Hz (default: 50)")
    p.add_argument("--window", type=float, default=1.0,
                   help="Savitzky-Golay window in s (default: 1.0)")
    p.add_argument("--max-gap", type=float, default=0.5,
                   help="longest gap in s that is interpolated (default: 0.5)")
    p.add_argument("--accel-threshold", type=float, default=0.05,
                   help="|a| in m/s^2 below which speed counts as constant (default: 0.05)")
    p.add_argument("--show", action="store_true", help="also open the plot window")
    args = p.parse_args(argv)
    if args.rate <= 0 or args.window <= 0:
        p.error("--rate and --window must be positive")
    return args


def main():
    args = parse_args()
    if not args.bag.exists():
        raise SystemExit(f"Bag not found: {args.bag}")

    def scalar(msg):
        return float(msg.data)

    getters = {
        args.speed_topic: scalar,
        args.imu_topic: lambda msg: getattr(msg.linear_acceleration, args.imu_axis),
        args.dbw_topic: scalar,
        args.stop_topic: scalar,
        args.throttle_topic: scalar,
    }
    data = read_bag(args.bag, getters)
    if args.speed_topic not in data:
        raise SystemExit(f"{args.speed_topic} is not in the bag")

    r = analyse(data, args)
    rows = summarize(r, args.accel_threshold)
    print_summary(rows, r, args)

    args.out.mkdir(parents=True, exist_ok=True)
    name = args.bag.resolve().stem
    save_series(args.out / f"{name}_timeseries.csv", r)
    write_csv(args.out / f"{name}_summary.csv", rows[0], [row.values() for row in rows])
    plot(args.out / f"{name}_accel.png", r, f"ECU vs IMU acceleration: {name}", args.show)
    print(f"\nResults saved in {args.out.resolve()}")


if __name__ == "__main__":
    main()
