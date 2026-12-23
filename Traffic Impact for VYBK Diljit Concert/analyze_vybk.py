import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

INPUT_FILE = "vybk_concert_traffic_2026_12_19.jsonl"
CSV_OUT = "vybk_concert_flat.csv"
PLOT_OUT = "vybk_traffic_report.png"

# 1. Flatten JSONL to Node-Level DataFrame
rows = []
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        snap = json.loads(line)
        for node in snap["nodes"]:
            rows.append({
                "cycle": snap["cycle"],
                "timestamp": pd.to_datetime(snap["timestamp"]),
                "time_slot_5m": snap["time_slot_5m"],
                "event_phase": snap["event_phase"],
                "police_curbs": snap["police_restriction_active"],
                "node_id": node["node_id"],
                "zone": node["zone"],
                "role": node["role"],
                "corridor_name": node["corridor_name"],
                "status": node["status"],
                "current_speed_kmph": node["current_speed_kmph"],
                "free_flow_speed_kmph": node["free_flow_speed_kmph"],
                "speed_ratio": node["speed_ratio"],
                "congestion_index": node["congestion_index"],
                "traffic_state": node["traffic_state"],
                "confidence": node["confidence"],
                "road_closure": node["road_closure"],
            })

df = pd.DataFrame(rows)
df.to_csv(CSV_OUT, index=False)
print(f"Saved flattened dataset: {CSV_OUT} ({len(df)} rows)")

# Filter valid OK readings
ok_df = df[df["status"] == "ok"].copy()

# 2. Data Quality & Closure Check
print("\n--- DATA QUALITY ---")
print(f"Total Cycles: {df['cycle'].nunique()}")
print(f"Success Rate: {len(ok_df) / len(df) * 100:.1f}% ({len(ok_df)}/{len(df)} node readings)")
closures = ok_df[ok_df["road_closure"] == True]
print(f"Road Closure Flags Detected: {len(closures)}")
if not closures.empty:
    print(closures.groupby("corridor_name")["timestamp"].agg(["count", "min", "max"]))

# 3. Phase-by-Phase Zone Summary (Mean Congestion Index & Speed)
phase_order = [
    "pre_peak_baseline",
    "restriction_ramp_up",
    "arrival_ingress_surge",
    "concert_in_progress",
    "egress_dispersal_spike",
    "post_event_recovery",
]
ok_df["event_phase"] = pd.Categorical(ok_df["event_phase"], categories=phase_order, ordered=True)

print("\n--- ZONE x PHASE: MEAN CONGESTION INDEX (0=Free, 1=Jam) ---")
pivot_ci = ok_df.pivot_table(
    index="zone", columns="event_phase", values="congestion_index", aggfunc="mean", observed=False
).round(3)
print(pivot_ci.to_string())

print("\n--- CORRIDOR x PHASE: MEAN SPEED (km/h) ---")
pivot_spd = ok_df.pivot_table(
    index="corridor_name", columns="event_phase", values="current_speed_kmph", aggfunc="mean", observed=False
).round(1)
print(pivot_spd.to_string())

# 4. Baseline Delta vs. Peak Arrival & Egress
base = ok_df[ok_df["event_phase"] == "pre_peak_baseline"].groupby("corridor_name")["congestion_index"].mean()
arr = ok_df[ok_df["event_phase"] == "arrival_ingress_surge"].groupby("corridor_name")["congestion_index"].mean()
egr = ok_df[ok_df["event_phase"] == "egress_dispersal_spike"].groupby("corridor_name")["congestion_index"].mean()

summary = pd.DataFrame({
    "baseline_CI": base,
    "arrival_CI": arr,
    "arrival_delta": arr - base,
    "egress_CI": egr,
    "egress_delta": egr - base,
}).round(3)

# Find worst single moment per corridor
worst_idx = ok_df.groupby("corridor_name")["congestion_index"].idxmax()
worst = ok_df.loc[worst_idx, ["corridor_name", "timestamp", "current_speed_kmph", "congestion_index"]].set_index("corridor_name")
summary["peak_CI"] = worst["congestion_index"]
summary["peak_speed_kmph"] = worst["current_speed_kmph"]
summary["peak_time"] = worst["timestamp"].dt.strftime("%H:%M")

print("\n--- CORRIDOR IMPACT SUMMARY (vs. Pre-Peak Baseline) ---")
print(summary.sort_values("peak_CI", ascending=False).to_string())

# 5. Generate 3-Panel Report Visual
fig, axes = plt.subplots(3, 1, figsize=(13, 11), sharex=True)
zone_list = ["Ring 1 (Perimeter)", "Ring 2 (Diversion)", "Ring 3 (Outer Funnel)"]

for ax, zone in zip(axes, zone_list):
    sub = ok_df[ok_df["zone"] == zone]
    for name, grp in sub.groupby("corridor_name"):
        grp = grp.sort_values("timestamp")
        ax.plot(grp["timestamp"], grp["congestion_index"], marker=".", linewidth=1.8, markersize=4, label=name)
    
    # Shade key concert windows
    start_dt = ok_df["timestamp"].dt.normalize().iloc[0]
    ax.axvspan(start_dt + pd.Timedelta(hours=15), start_dt + pd.Timedelta(hours=19.5), color="orange", alpha=0.10, label="Arrival (15:00-19:30)")
    ax.axvspan(start_dt + pd.Timedelta(hours=22), start_dt + pd.Timedelta(hours=23.6), color="red", alpha=0.12, label="Egress (22:00-23:35)")
    
    ax.set_title(f"{zone} — Congestion Index Over Time", fontweight="bold", fontsize=11)
    ax.set_ylabel("Congestion Index\n(0=Free, 1=Jam)")
    ax.set_ylim(-0.02, 1.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8, ncol=2)

axes[-1].set_xlabel("Time (IST, Dec 19–20, 2026)")
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
plt.tight_layout()
plt.savefig(PLOT_OUT, dpi=200)
print(f"\nSaved report chart: {PLOT_OUT}")