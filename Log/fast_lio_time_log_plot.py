#!/usr/bin/env python3
"""Plot FAST-LIO's Log/fast_lio_time_log.csv.

The CSV is written when fastlio_mapping exits with runtime_pos_log_enable: true.

usage (from FAST_LIO/Log):
    python3 fast_lio_time_log_plot.py [csv] [out.png] [--show]
defaults: csv = ./fast_lio_time_log.csv, out.png = ./fast_lio_time_log.png
"""
import sys

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BUDGET_MS = 100.0  # 10 Hz lidar

args = [a for a in sys.argv[1:] if a != "--show"]
csv_file = args[0] if len(args) >= 1 else "fast_lio_time_log.csv"
out_png = args[1] if len(args) >= 2 else "fast_lio_time_log.png"

d = np.loadtxt(csv_file, delimiter=",", skiprows=1, ndmin=2)
t = d[:, 0] - d[0, 0]
total_ms = d[:, 1] * 1e3
scan_pts = d[:, 2]
incr_ms = d[:, 3] * 1e3
del_ms = d[:, 6] * 1e3
tree_end = d[:, 8]
add_pts = d[:, 9]
pre_ms = d[:, 10] * 1e3

fig, axs = plt.subplots(3, 2, figsize=(12, 10))

ax = axs[0, 0]
ax.plot(t, total_ms, "b-", lw=0.8, label="total")
ax.axhline(BUDGET_MS, color="r", ls="--", lw=1, label="10 Hz budget")
ax.set_title(f"Total time per frame  (mean {total_ms.mean():.1f} ms, max {total_ms.max():.1f} ms)")
ax.set_xlabel("time [s]")
ax.set_ylabel("ms")
ax.legend(loc="upper left")

ax = axs[0, 1]
ax.plot(t, incr_ms, "b-", lw=0.8, label="incremental add")
ax.plot(t, del_ms, "r-", lw=0.8, label="box delete")
ax.plot(t, pre_ms, "g-", lw=0.8, label="preprocess")
ax.set_title("ikd-tree add / delete, preprocess")
ax.set_xlabel("time [s]")
ax.set_ylabel("ms")
ax.legend(loc="upper left")

ax = axs[1, 0]
ax.plot(t, tree_end, "b-", lw=0.8)
ax.set_title("ikd-tree size (points)")
ax.set_xlabel("time [s]")

ax = axs[1, 1]
ax.plot(t, add_pts, "b-", lw=0.8)
ax.set_title("Points added to map per frame")
ax.set_xlabel("time [s]")

ax = axs[2, 0]
ax.plot(t, scan_pts, "b-", lw=0.8)
ax.set_title("Undistorted scan size (points)")
ax.set_xlabel("time [s]")

ax = axs[2, 1]
over = 100.0 * np.mean(total_ms > BUDGET_MS)
ax.hist(total_ms, bins=40, color="tab:blue", edgecolor="black", lw=0.5)
ax.axvline(BUDGET_MS, color="r", ls="--", lw=1)
ax.set_title(f"Total time histogram  ({over:.0f}% of frames > {BUDGET_MS:.0f} ms)")
ax.set_xlabel("ms")

for ax in axs.flat:
    ax.grid(True, alpha=0.4)
fig.tight_layout()
fig.savefig(out_png, dpi=90)

print(f"frames: {len(t)}, duration: {t[-1]:.1f} s")
print(f"total   : mean {total_ms.mean():.1f}  median {np.median(total_ms):.1f}  "
      f"p95 {np.percentile(total_ms, 95):.1f}  max {total_ms.max():.1f} ms")
print(f"incr add: mean {incr_ms.mean():.1f}  max {incr_ms.max():.1f} ms")
print(f"final tree size: {int(tree_end[-1])} points")
print(f"saved {out_png}")

if "--show" in sys.argv:
    plt.show()
