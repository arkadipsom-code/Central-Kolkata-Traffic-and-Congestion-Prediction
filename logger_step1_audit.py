import json
from collections import Counter
from pathlib import Path
import pandas as pd

SRC_PATH = Path(
    r"C:\Users\DELL\OneDrive\Desktop\Central Kolkata Traffic & Congestion Prediction\Kolkata_traffic_log.jsonl"
)
OUT_DIR = Path("outputs/full_480")
OUT_DIR.mkdir(parents=True, exist_ok=True)

cycles_meta = []
node_rows = []
node_statuses = Counter()
closures = Counter()
inherited_true = 0
inherited_false = 0
inherited_missing = 0
bad_lines = 0

with SRC_PATH.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as e:
            bad_lines += 1
            if bad_lines <= 10:
                print(f"[WARN] Line {line_no} JSON error: {e}")
            continue

        cycles_meta.append({
            "line_no": line_no,
            "cycle": rec.get("cycle"),
            "timestamp": rec.get("timestamp"),
            "date": rec.get("date"),
            "time": rec.get("time"),
            "time_slot_15m": rec.get("time_slot_15m"),
            "day_of_week": rec.get("day_of_week"),
            "is_weekend": rec.get("is_weekend"),
            "snapshot_complete": rec.get("snapshot_complete"),
            "ok_node_count": rec.get("ok_node_count"),
            "total_node_count": rec.get("total_node_count"),
        })

        for node in rec.get("nodes", []):
            segs = node.get("segments", [])
            for seg in segs:
                val = seg.get("is_inherited_node_speed")
                if val is True:
                    inherited_true += 1
                elif val is False:
                    inherited_false += 1
                else:
                    inherited_missing += 1

            status = node.get("status")
            closed = node.get("road_closure")
            node_statuses[status] += 1
            closures[closed] += 1

            node_rows.append({
                "cycle": rec.get("cycle"),
                "timestamp": rec.get("timestamp"),
                "date": rec.get("date"),
                "time": rec.get("time"),
                "time_slot_15m": rec.get("time_slot_15m"),
                "day_of_week": rec.get("day_of_week"),
                "is_weekend": rec.get("is_weekend"),
                "snapshot_complete": rec.get("snapshot_complete"),
                "ok_node_count": rec.get("ok_node_count"),
                "total_node_count": rec.get("total_node_count"),
                "node_id": node.get("node_id"),
                "corridor_name": node.get("corridor_name"),
                "status": status,
                "error_reason": node.get("error_reason"),
                "current_speed_kmph": node.get("current_speed_kmph"),
                "free_flow_speed_kmph": node.get("free_flow_speed_kmph"),
                "current_travel_time_sec": node.get("current_travel_time_sec"),
                "free_flow_travel_time_sec": node.get("free_flow_travel_time_sec"),
                "confidence": node.get("confidence"),
                "frc": node.get("frc"),
                "road_closure": closed,
                "speed_ratio": node.get("speed_ratio"),
                "congestion_index": node.get("congestion_index"),
                "traffic_state": node.get("traffic_state"),
                "segment_count": node.get("segment_count", len(segs)),
            })

meta_df = pd.DataFrame(cycles_meta)
nodes_df = pd.DataFrame(node_rows)
nodes_df.to_csv(OUT_DIR / "node_snapshots_480cycles.csv", index=False)

meta_df["dt"] = pd.to_datetime(meta_df["timestamp"], errors="coerce")
meta_df = meta_df.sort_values("dt").reset_index(drop=True)
gaps_min = meta_df["dt"].diff().dt.total_seconds().dropna() / 60.0

print("=== 480-CYCLE AUDIT SUMMARY ===")
print(f"Parsed cycles: {len(meta_df)} | Bad lines: {bad_lines}")
print(f"Timestamp span: {meta_df['dt'].min()} -> {meta_df['dt'].max()}")
print("Snapshot complete:", meta_df["snapshot_complete"].value_counts(dropna=False).to_dict())
print("Node rows:", len(nodes_df), "| Unique corridors:", nodes_df["corridor_name"].nunique())
print("Node statuses:", dict(node_statuses))
print("Road closures:", dict(closures))
print(f"Segments -> inherited_true={inherited_true}, inherited_false={inherited_false}, missing={inherited_missing}")

if not gaps_min.empty:
    print("\n=== TIME GAPS (MINUTES BETWEEN CONSECUTIVE CYCLES) ===")
    print(f"min={gaps_min.min():.2f}, median={gaps_min.median():.2f}, p90={gaps_min.quantile(0.90):.2f}, max={gaps_min.max():.2f}")
    large_gaps = gaps_min[gaps_min > 20.0]
    print(f"Gaps > 20 min count: {len(large_gaps)}")
    if len(large_gaps) > 0:
        for idx_g, val_g in large_gaps.head(10).items():
            print(f"  Gap of {val_g:.2f} min around {meta_df.loc[idx_g, 'dt']}")

na_cols = nodes_df.isna().sum()
print("\n=== MISSING VALUES PER COLUMN ===")
print(na_cols[na_cols > 0].to_dict() if (na_cols > 0).any() else "None")

print("\n=== TARGET & SPEED SUMMARY ===")
print(nodes_df[["current_speed_kmph", "free_flow_speed_kmph", "speed_ratio", "congestion_index"]].describe().round(3))