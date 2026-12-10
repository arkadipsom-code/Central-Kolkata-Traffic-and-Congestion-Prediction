import json
import os
import random
import time
from datetime import datetime, timezone
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("TOMTOM_API_KEY")

if not API_KEY:
    raise ValueError("TOMTOM_API_KEY not found in .env file.")

# Configuration
OUTPUT_FILE = "kolkata_traffic_log.jsonl"
INTERVAL_SECONDS = 900          # 15 minutes
DURATION_DAYS = 5               # 5 days -> 480 cycles max
MAX_ATTEMPTS_PER_CALL = 3
BASE_BACKOFF_SECONDS = 5
OUTAGE_RETRY_WAIT_SECONDS = 30  # Wait between recovery passes during an outage
NEXT_CYCLE_BUFFER_SECONDS = 15  # Stop recovery early enough to start next cycle on time
TOMTOM_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

# 8 Central Kolkata Corridors (~5 km x 5 km zone)
CORRIDORS: list[dict[str, Any]] = [
    {"node_id": 0, "name": "Esplanade / Dharmatala", "lat": 22.5645, "lon": 88.3528},
    {"node_id": 1, "name": "Park Street", "lat": 22.5535, "lon": 88.3545},
    {"node_id": 2, "name": "Lenin Sarani / Dharmatala St", "lat": 22.5635, "lon": 88.3605},
    {"node_id": 3, "name": "SN Banerjee Road", "lat": 22.5618, "lon": 88.3585},
    {"node_id": 4, "name": "Central Avenue / CR Ave", "lat": 22.5685, "lon": 88.3610},
    {"node_id": 5, "name": "Dufferin Road", "lat": 22.5565, "lon": 88.3445},
    {"node_id": 6, "name": "Jawaharlal Nehru Road", "lat": 22.5580, "lon": 88.3510},
    {"node_id": 7, "name": "AJC Bose Road", "lat": 22.5520, "lon": 88.3620},
]


class FatalAuthError(RuntimeError):
    """Raised when TomTom rejects authentication or authorization (401/403)."""


def mask_secret(text: str) -> str:
    return text.replace(API_KEY, "***MASKED***") if API_KEY else text


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "KolkataTrafficResearchLogger/1.2"})
    return session


def classify_traffic(speed_ratio: float) -> str:
    if speed_ratio >= 0.85:
        return "Fast (Green)"
    if speed_ratio >= 0.65:
        return "Moderate (Yellow)"
    if speed_ratio >= 0.40:
        return "Slow (Red)"
    return "Severe / Jam (Dark Red)"


def count_completed_cycles(filepath: str) -> int:
    if not os.path.exists(filepath):
        return 0
    valid_lines = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
                valid_lines += 1
            except json.JSONDecodeError:
                # Ignore any partial/corrupted trailing line if a sudden power cut occurred
                continue
    return valid_lines


def build_segment_records(
    raw_coords: list[dict[str, Any]],
    fallback_lat: float,
    fallback_lon: float,
    current_speed_val: float,
    free_flow_val: float,
    speed_ratio: float,
    congestion_index: float,
    traffic_state: str,
) -> list[dict[str, Any]]:
    coord_list = raw_coords if raw_coords else [{"latitude": fallback_lat, "longitude": fallback_lon}]
    segments: list[dict[str, Any]] = []

    for idx, pt in enumerate(coord_list):
        seg_lat = pt.get("latitude", fallback_lat)
        seg_lon = pt.get("longitude", fallback_lon)
        segments.append(
            {
                "segment_index": idx,
                "lat": seg_lat,
                "lon": seg_lon,
                "current_speed_kmph": current_speed_val,
                "free_flow_speed_kmph": free_flow_val,
                "speed_ratio": speed_ratio,
                "congestion_index": congestion_index,
                "traffic_state": traffic_state,
                "is_inherited_node_speed": True,
            }
        )

    return segments


def missing_node(corridor: dict[str, Any], error_reason: str | None = None) -> dict[str, Any]:
    return {
        "node_id": corridor["node_id"],
        "corridor_name": corridor["name"],
        "status": "missing",
        "error_reason": error_reason,
        "query_lat": corridor["lat"],
        "query_lon": corridor["lon"],
        "current_speed_kmph": None,
        "free_flow_speed_kmph": None,
        "current_travel_time_sec": None,
        "free_flow_travel_time_sec": None,
        "confidence": None,
        "frc": None,
        "road_closure": None,
        "speed_ratio": None,
        "congestion_index": None,
        "traffic_state": None,
        "segment_count": 0,
        "segments": [],
    }


def fetch_corridor_flow(
    session: requests.Session, corridor: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """
    Returns (node_record, last_error_msg, should_reset_session).
    Raises FatalAuthError immediately on HTTP 401/403.
    """
    params = {
        "point": f"{corridor['lat']},{corridor['lon']}",
        "unit": "KMPH",
        "key": API_KEY,
    }
    last_error: str | None = None
    reset_needed = False

    for attempt in range(1, MAX_ATTEMPTS_PER_CALL + 1):
        try:
            resp = session.get(TOMTOM_URL, params=params, timeout=15)

            if resp.status_code in (401, 403):
                raise FatalAuthError(
                    f"HTTP {resp.status_code} from TomTom API. Check TOMTOM_API_KEY or plan quota."
                )

            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("flowSegmentData") or {}

            current_speed = data.get("currentSpeed")
            free_flow_speed = data.get("freeFlowSpeed")
            raw_coords = (data.get("coordinates") or {}).get("coordinate") or []

            if current_speed is None or free_flow_speed is None or free_flow_speed <= 0:
                raise ValueError("Invalid or incomplete speed fields in TomTom response")

            current_speed_val = float(current_speed)
            free_flow_val = float(free_flow_speed)
            speed_ratio = round(current_speed_val / free_flow_val, 3)
            congestion_index = round(max(0.0, 1.0 - speed_ratio), 3)
            traffic_state = classify_traffic(speed_ratio)

            segments = build_segment_records(
                raw_coords=raw_coords,
                fallback_lat=corridor["lat"],
                fallback_lon=corridor["lon"],
                current_speed_val=current_speed_val,
                free_flow_val=free_flow_val,
                speed_ratio=speed_ratio,
                congestion_index=congestion_index,
                traffic_state=traffic_state,
            )

            record = {
                "node_id": corridor["node_id"],
                "corridor_name": corridor["name"],
                "status": "ok",
                "error_reason": None,
                "query_lat": corridor["lat"],
                "query_lon": corridor["lon"],
                "current_speed_kmph": current_speed_val,
                "free_flow_speed_kmph": free_flow_val,
                "current_travel_time_sec": data.get("currentTravelTime"),
                "free_flow_travel_time_sec": data.get("freeFlowTravelTime"),
                "confidence": data.get("confidence"),
                "frc": data.get("frc"),
                "road_closure": data.get("roadClosure"),
                "speed_ratio": speed_ratio,
                "congestion_index": congestion_index,
                "traffic_state": traffic_state,
                "segment_count": len(segments),
                "segments": segments,
            }
            return record, None, reset_needed

        except FatalAuthError:
            raise
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            last_error = mask_secret(f"HTTPError ({status}): {exc}")
        except requests.RequestException as exc:
            last_error = mask_secret(f"NetworkError: {exc}")
            reset_needed = True
        except Exception as exc:
            last_error = mask_secret(f"DataError: {exc}")

        print(f"    [Retry {attempt}/{MAX_ATTEMPTS_PER_CALL}] {corridor['name']}: {last_error}")
        if attempt < MAX_ATTEMPTS_PER_CALL:
            jitter = random.uniform(0.5, 1.5)
            sleep_for = min(60.0, BASE_BACKOFF_SECONDS * (2 ** (attempt - 1)) + jitter)
            time.sleep(sleep_for)

    return None, last_error, reset_needed


def append_snapshot_safely(filepath: str, snapshot: dict[str, Any]) -> None:
    line = json.dumps(snapshot, ensure_ascii=False) + "\n"
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def run_logger() -> None:
    total_cycles = max(1, int((DURATION_DAYS * 24 * 3600) / INTERVAL_SECONDS))
    completed_cycles = count_completed_cycles(OUTPUT_FILE)

    print("=== Starting 5-Day Central Kolkata Traffic Logger ===")
    print(f"Output file : {OUTPUT_FILE}")
    print(f"Interval    : {INTERVAL_SECONDS}s (15 min) | Target cycles: {total_cycles} ({len(CORRIDORS)} nodes/cycle)")
    print(f"Resumed from: {completed_cycles} completed cycle(s) already in {OUTPUT_FILE}")

    if completed_cycles >= total_cycles:
        print("Target cycle count already reached. Nothing new to log.")
        return

    print("Press Ctrl+C to stop gracefully at any time.\n")
    session = create_session()
    consecutive_net_failures = 0

    try:
        for cycle in range(completed_cycles + 1, total_cycles + 1):
            cycle_start_mono = time.monotonic()
            target_next_mono = cycle_start_mono + INTERVAL_SECONDS
            now_local = datetime.now()
            now_utc = datetime.now(timezone.utc)
            slot_minute = (now_local.minute // 15) * 15
            time_slot_15m = f"{now_local.hour:02d}:{slot_minute:02d}"

            collected_by_id: dict[int, dict[str, Any]] = {}
            last_errors_by_id: dict[int, str | None] = {}
            pending_corridors = list(CORRIDORS)
            recovery_pass = 0

            print(
                f"[Cycle {cycle}/{total_cycles}] {now_local.strftime('%Y-%m-%d %H:%M:%S')} "
                f"({now_local.strftime('%A')}, slot {time_slot_15m})"
            )

            while pending_corridors:
                still_pending: list[dict[str, Any]] = []
                for corridor in pending_corridors:
                    remaining_budget = target_next_mono - time.monotonic()
                    if recovery_pass > 0 and remaining_budget <= NEXT_CYCLE_BUFFER_SECONDS:
                        still_pending.append(corridor)
                        continue

                    result, err_msg, reset_needed = fetch_corridor_flow(session, corridor)
                    if reset_needed:
                        consecutive_net_failures += 1
                        if consecutive_net_failures >= 4:
                            session.close()
                            session = create_session()
                            consecutive_net_failures = 0
                            print("  [Session Reset] Recreated HTTP session after repeated network errors.")
                    else:
                        consecutive_net_failures = 0

                    if result is not None:
                        collected_by_id[corridor["node_id"]] = result
                        last_errors_by_id.pop(corridor["node_id"], None)
                        conf_str = f"conf={result['confidence']}" if result["confidence"] is not None else "conf=NA"
                        print(
                            f"  [OK] Node {corridor['node_id']} ({corridor['name']}): "
                            f"{result['current_speed_kmph']}/{result['free_flow_speed_kmph']} km/h "
                            f"({result['segment_count']} pts, {conf_str}) -> {result['traffic_state']}"
                        )
                    else:
                        last_errors_by_id[corridor["node_id"]] = err_msg
                        still_pending.append(corridor)

                pending_corridors = still_pending
                if not pending_corridors:
                    break

                remaining_time = target_next_mono - time.monotonic()
                wait_needed = min(OUTAGE_RETRY_WAIT_SECONDS, remaining_time - NEXT_CYCLE_BUFFER_SECONDS)
                if wait_needed > 2:
                    recovery_pass += 1
                    print(
                        f"  [Network/API Recovery Pass #{recovery_pass}] "
                        f"{len(pending_corridors)} corridor(s) pending; waiting {wait_needed:.0f}s to retry..."
                    )
                    time.sleep(wait_needed)
                else:
                    print(
                        f"  [Cycle Window Reached] {len(pending_corridors)} corridor(s) still unreachable; "
                        f"marking as missing for this cycle so next cycle starts on schedule."
                    )
                    break

            ordered_nodes = [
                collected_by_id.get(c["node_id"])
                or missing_node(c, last_errors_by_id.get(c["node_id"]))
                for c in CORRIDORS
            ]
            ok_count = sum(1 for n in ordered_nodes if n["status"] == "ok")

            snapshot = {
                "cycle": cycle,
                "timestamp": now_local.strftime("%Y-%m-%d %H:%M:%S"),
                "recorded_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "date": now_local.strftime("%Y-%m-%d"),
                "time": now_local.strftime("%H:%M:%S"),
                "time_slot_15m": time_slot_15m,
                "day_of_week": now_local.strftime("%A"),
                "is_weekend": 1 if now_local.weekday() >= 5 else 0,
                "snapshot_complete": ok_count == len(CORRIDORS),
                "ok_node_count": ok_count,
                "total_node_count": len(CORRIDORS),
                "nodes": ordered_nodes,
            }

            append_snapshot_safely(OUTPUT_FILE, snapshot)
            print(f"  -> Wrote snapshot ({ok_count}/{len(CORRIDORS)} OK) to {OUTPUT_FILE}\n")

            if cycle < total_cycles:
                sleep_sec = target_next_mono - time.monotonic()
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
    finally:
        session.close()

    print("Completed 5-day logging schedule.")


if __name__ == "__main__":
    try:
        run_logger()
    except FatalAuthError as exc:
        print(f"\n[FATAL AUTH/QUOTA ERROR] {mask_secret(str(exc))}")
    except KeyboardInterrupt:
        print("\nLogger stopped by user (KeyboardInterrupt). All saved cycles are intact.")