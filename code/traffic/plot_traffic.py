#!/usr/bin/env python

import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime


def load_csv(path):
    timestamps = []
    left_counts = []
    right_counts = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            timestamps.append(datetime.strptime(row["timestamp"], "%Y-%m-%d %H:%M:%S"))
            left_counts.append(int(row["vehicles_left"]))
            right_counts.append(int(row["vehicles_right"]))
    return timestamps, np.array(left_counts), np.array(right_counts)


def plot_traffic(path):
    timestamps, left, right = load_csv(path)
    total = left + right

    if len(timestamps) < 2:
        print("Not enough data to plot (need at least 2 data points).")
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    ax = axes[0]
    ax.bar(timestamps, left, width=0.0005, color="tab:blue", alpha=0.7, label="Left")
    ax.bar(timestamps, right, width=0.0005, bottom=left, color="tab:orange", alpha=0.7, label="Right")
    ax.set_ylabel("Vehicles / interval")
    ax.set_title("Traffic Count per Direction")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    cum_left = np.cumsum(left)
    cum_right = np.cumsum(right)
    ax.plot(timestamps, cum_left, color="tab:blue", label="Left (cumul.)")
    ax.plot(timestamps, cum_right, color="tab:orange", label="Right (cumul.)")
    ax.plot(timestamps, cum_left + cum_right, color="tab:green", linestyle="--", label="Total")
    ax.set_ylabel("Cumulative vehicles")
    ax.set_title("Cumulative Traffic")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    window = min(5, len(total))
    if window >= 2:
        kernel = np.ones(window) / window
        smooth_left = np.convolve(left, kernel, mode="same")
        smooth_right = np.convolve(right, kernel, mode="same")
        ax.plot(timestamps, smooth_left, color="tab:blue", label=f"Left ({window}-pt avg)")
        ax.plot(timestamps, smooth_right, color="tab:orange", label=f"Right ({window}-pt avg)")
        ax.fill_between(timestamps, smooth_left, alpha=0.2, color="tab:blue")
        ax.fill_between(timestamps, smooth_right, alpha=0.2, color="tab:orange")
    else:
        ax.plot(timestamps, left, color="tab:blue", label="Left")
        ax.plot(timestamps, right, color="tab:orange", label="Right")

    peak_idx = np.argmax(total)
    ax.annotate(f"Peak: {total[peak_idx]} veh",
                xy=(timestamps[peak_idx], max(smooth_left[peak_idx] if window >= 2 else left[peak_idx],
                                               smooth_right[peak_idx] if window >= 2 else right[peak_idx])),
                fontsize=9, color="red",
                arrowprops=dict(arrowstyle="->", color="red"),
                xytext=(timestamps[peak_idx], max(total) * 0.8))

    ax.set_ylabel("Vehicles / interval (smoothed)")
    ax.set_xlabel("Time")
    ax.set_title("Traffic Flow (Smoothed)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())

    plt.tight_layout()
    plt.savefig("traffic_plot.png", dpi=150)
    print("Saved traffic_plot.png")
    plt.show()


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "traffic_log.csv"
    plot_traffic(path)
