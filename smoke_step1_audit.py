import json
from collections import Counter
from pathlib import Path
import pandas as pd

SRC_PATH = Path(
    r"C:\Users\DELL\OneDrive\Desktop\Central Kolkata Traffic & Congestion Prediction\kolkata_traffic_log_23cycles_prev.jsonl"
)
OUT_DIR = Path("outputs/smoke_23")
OUT_DIR.mkdir(parents=True, exist_ok=True)

cycles_meta = []
node_rows = []
inherited_flags = Counter()
node_statuses = Counter()
closures = Counter()
bad_lines = 0

with SRC_PATH.open("r", encoding="utf-8") as f:
    for idx, line in enumerate(f, start=1):
        raw = line.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError as e:
            bad_lines += 1
            print(f"[WARN] Line {idx} JSON decode error: {e}")
            continue

        cycles_meta.append({
            "line_no": idx,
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
            "num_nodes_in_list": len(rec.get("nodes", [])),
        })

        for node in rec.get("nodes", []):
            segs = node.get("segments", [])
            for seg in segs:
                inherited_flags[seg.get("is_inherited_node_speed")] += 1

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
                "is_weekend": rec.get("is_weekend"),
                "snapshot_complete": rec.get("snapshot_complete"),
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

nodes_df.to_csv(OUT_DIR / "node_snapshots_23cycles.csv", index=False)

print("=== CYCLE SUMMARY ===")
print(f"Total parsed cycles: {len(meta_df)} | Bad JSON lines: {bad_lines}")
if not meta_df.empty:
    print("Snapshot complete counts:", meta_df["snapshot_complete"].value_counts(dropna=False).to_dict())
    print("Min/Max timestamp:", meta_df["timestamp"].min(), "->", meta_df["timestamp"].max())

print("\n=== NODE & SEGMENT AUDIT ===")
print(f"Total node rows: {len(nodes_df)} (expected ~23 x 8 = {23 * 8})")
print("Node statuses:", dict(node_statuses))
print("Road closures:", dict(closures))
print("Segment is_inherited_node_speed counts:", dict(inherited_flags))
print("Unique corridors:", nodes_df["corridor_name"].nunique() if not nodes_df.empty else 0)

if not nodes_df.empty:
    print("\n=== MISSING VALUES (TOP COLUMNS) ===")
    na_counts = nodes_df.isna().sum()
    print(na_counts[na_counts > 0].to_dict() if (na_counts > 0).any() else "No missing values!")

    print("\n=== NUMERIC RANGE CHECK ===")
    num_cols = [
        "current_speed_kmph",
        "free_flow_speed_kmph",
        "current_travel_time_sec",
        "speed_ratio",
        "congestion_index",
    ]
    print(nodes_df[num_cols].describe().round(3))