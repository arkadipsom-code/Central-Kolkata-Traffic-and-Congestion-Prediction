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
OUTPUT_FILE = "vybk_concert_traffic_2026_12_19.jsonl"
INTERVAL_SECONDS = 300          # 5 minutes (captures rapid arrival & egress spikes)
DURATION_HOURS = 16             # Covers ~11:15 AM through ~3:15 AM next day
MAX_ATTEMPTS_PER_CALL = 3
BASE_BACKOFF_SECONDS = 5
OUTAGE_RETRY_WAIT_SECONDS = 25
NEXT_CYCLE_BUFFER_SECONDS = 15
TOMTOM_URL = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"

# 10 Salt Lake Stadium (VYBK) 5 km Buffer Corridors mapped to the 3-Zone Ring
CORRIDORS: list[dict[str, Any]] = [
    # RING 1: Immediate Perimeter & Restricted Zone (0 - 1 km)
    {
        "node_id": 0,
        "zone": "Ring 1 (Perimeter)",
        "role": "restricted_frontage",
        "name": "VYBK Stadium / EM Bypass Frontage",
        "lat": 22.5689,
        "lon": 88.4090,
    },
    {
        "node_id": 1,
        "zone": "Ring 1 (Perimeter)",
        "role": "metro_egress_connector",
        "name": "Salt Lake Stadium Metro / Kadapara",
        "lat": 22.5735,
        "lon": 88.4060,
    },
    # RING 2: Police Diversion & Spill-over Corridors (1 - 3.5 km)
    {
        "node_id": 2,
        "zone": "Ring 2 (Diversion)",
        "role": "alternate_airport_flyover",
        "name": "Chingrighata Flyover (EM Bypass)",
        "lat": 22.5600,
        "lon": 88.4065,
    },
    {
        "node_id": 3,
        "zone": "Ring 2 (Diversion)",
        "role": "restricted_avoid",
        "name": "Narkeldanga Main Road (Avoid Zone)",
        "lat": 22.5785,
        "lon": 88.3870,
    },
    {
        "node_id": 4,
        "zone": "Ring 2 (Diversion)",
        "role": "spillover_absorber",
        "name": "Phoolbagan - CIT Road",
        "lat": 22.5720,
        "lon": 88.3885,
    },
    {
        "node_id": 5,
        "zone": "Ring 2 (Diversion)",
        "role": "spillover_absorber",
        "name": "Beliaghata Main Road",
        "lat": 22.5645,
        "lon": 88.3935,
    },
    # RING 3: Outer Funnel & Feeder Nodes (3.5 - 5 km)
    {
        "node_id": 6,
        "zone": "Ring 3 (Outer Funnel)",
        "role": "diversion_funnel",
        "name": "Ultadanga / HUDCO Crossing",
        "lat": 22.5930,
        "lon": 88.3920,
    },
    {
        "node_id": 7,
        "zone": "Ring 3 (Outer Funnel)",
        "role": "alternate_city_bound",
        "name": "Kankurgachi - CIT Road",
        "lat": 22.5785,
        "lon": 88.3800,
    },
    {
        "node_id": 8,
        "zone": "Ring 3 (Outer Funnel)",
        "role": "alternate_city_bound",
        "name": "Maniktala Main Road",
        "lat": 22.5855,
        "lon": 88.3745,
    },
    {
        "node_id": 9,
        "zone": "Ring 3 (Outer Funnel)",
        "role": "feeder_node",
        "name": "Salt Lake Sector V (College More)",
        "lat": 22.5740,
        "lon": 88.4345,
    },
]


class FatalAuthError(RuntimeError):
    """Raised when TomTom rejects authentication or authorization (401/403)."""


def mask_secret(text: str) -> str:
    return text.replace(API_KEY, "***MASKED***") if API_KEY else text


def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "VYBKConcertTrafficLogger/1.0"})
    return session


def classify_traffic(speed_ratio: float) -> str:
    if speed_ratio >= 0.85:
        return "Fast (Green)"
    if speed_ratio >= 0.65:
        return "Moderate (Yellow)"
    if speed_ratio >= 0.40:
        return "Slow (Red)"
    return "Severe / Jam (Dark Red)"


def get_event_phase(dt: datetime) -> tuple[str, int]:
    """
    Tags each timestamp with the exact concert/police phase.
    Returns (phase_name, police_restriction_active_flag).
    """
    t = dt.hour + dt.minute / 60.0
    if t < 14.5:
        return "pre_peak_baseline", 0
    if 14.5 <= t < 15.0:
        return "restriction_ramp_up", 1
    if 15.0 <= t < 19.5:
        return "arrival_ingress_surge", 1
    if 19.5 <= t < 22.0:
        return "concert_in_progress", 1
    if 22.0 <= t <= 23.6:
        return "egress_dispersal_spike", 1
    return "post_event_recovery", 0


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
    return [
        {
            "segment_index": idx,
            "lat": pt.get("latitude", fallback_lat),
            "lon": pt.get("longitude", fallback_lon),
            "current_speed_kmph": current_speed_val,
            "free_flow_speed_kmph": free_flow_val,
            "speed_ratio": speed_ratio,
            "congestion_index": congestion_index,
            "traffic_state": traffic_state,
            "is_inherited_node_speed": True,
        }
        for idx, pt in enumerate(coord_list)
    ]


def missing_node(corridor: dict[str, Any], error_reason: str | None = None) -> dict[str, Any]:
    return {
        "node_id": corridor["node_id"],
        "zone": corridor["zone"],
        "role": corridor["role"],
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
                "zone": corridor["zone"],
                "role": corridor["role"],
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
    total_cycles = max(1, int((DURATION_HOURS * 3600) / INTERVAL_SECONDS))
    completed_cycles = count_completed_cycles(OUTPUT_FILE)

    print("=== Starting VYBK Concert 3-Zone Traffic Logger ===")
    print(f"Output file : {OUTPUT_FILE}")
    print(f"Interval    : {INTERVAL_SECONDS}s (5 min) | Target cycles: {total_cycles} ({len(CORRIDORS)} nodes/cycle)")
    print(f"Resumed from: {completed_cycles} completed cycle(s)\n")

    if completed_cycles >= total_cycles:
        print("Target cycle count already reached. Nothing new to log.")
        return

    session = create_session()
    consecutive_net_failures = 0

    try:
        for cycle in range(completed_cycles + 1, total_cycles + 1):
            cycle_start_mono = time.monotonic()
            target_next_mono = cycle_start_mono + INTERVAL_SECONDS
            now_local = datetime.now()
            now_utc = datetime.now(timezone.utc)
            slot_minute = (now_local.minute // 5) * 5
            time_slot_5m = f"{now_local.hour:02d}:{slot_minute:02d}"
            event_phase, restriction_active = get_event_phase(now_local)

            collected_by_id: dict[int, dict[str, Any]] = {}
            last_errors_by_id: dict[int, str | None] = {}
            pending_corridors = list(CORRIDORS)
            recovery_pass = 0

            print(
                f"[Cycle {cycle}/{total_cycles}] {now_local.strftime('%Y-%m-%d %H:%M:%S')} "
                f"| phase={event_phase} | police_curbs={restriction_active}"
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
                    else:
                        consecutive_net_failures = 0

                    if result is not None:
                        collected_by_id[corridor["node_id"]] = result
                        last_errors_by_id.pop(corridor["node_id"], None)
                        closure_flag = " [CLOSED]" if result["road_closure"] else ""
                        print(
                            f"  [OK] {corridor['zone']} | {corridor['name']}: "
                            f"{result['current_speed_kmph']}/{result['free_flow_speed_kmph']} km/h "
                            f"-> {result['traffic_state']}{closure_flag}"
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
                    time.sleep(wait_needed)
                else:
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
                "time_slot_5m": time_slot_5m,
                "day_of_week": now_local.strftime("%A"),
                "event_phase": event_phase,
                "police_restriction_active": restriction_active,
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

    print("Completed VYBK concert logging schedule.")


if __name__ == "__main__":
    try:
        run_logger()
    except FatalAuthError as exc:
        print(f"\n[FATAL AUTH/QUOTA ERROR] {mask_secret(str(exc))}")
    except KeyboardInterrupt:
        print("\nLogger stopped by user. All saved cycles are intact.")