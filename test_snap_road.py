import math
import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("TOMTOM_API_KEY")

# Reference coordinates for key Central Kolkata roads/junctions
CENTRAL_KOLKATA_ROADS = [
    {"name": "Esplanade / Dharmatala", "lat": 22.5645, "lon": 88.3528, "road_class": "primary"},
    {"name": "Park Street", "lat": 22.5535, "lon": 88.3545, "road_class": "primary"},
    {"name": "Lenin Sarani (Dharmatala St)", "lat": 22.5635, "lon": 88.3605, "road_class": "primary"},
    {"name": "SN Banerjee Road", "lat": 22.5618, "lon": 88.3585, "road_class": "secondary"},
    {"name": "Central Avenue (CR Ave)", "lat": 22.5685, "lon": 88.3610, "road_class": "primary"},
    {"name": "Dufferin Road", "lat": 22.5565, "lon": 88.3445, "road_class": "secondary"},
    {"name": "Jawaharlal Nehru Road (Chowringhee)", "lat": 22.5580, "lon": 88.3510, "road_class": "primary"},
    {"name": "AJC Bose Road", "lat": 22.5520, "lon": 88.3620, "road_class": "primary"},
]

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

# 1. Fetch live flow segment near Esplanade / Central Kolkata
query_lat, query_lon = 22.5645, 88.3528
url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/relative0/10/json"
resp = requests.get(
    url,
    params={"key": api_key, "point": f"{query_lat},{query_lon}", "unit": "kmph"},
    timeout=15,
)
resp.raise_for_status()
seg = resp.json().get("flowSegmentData", {})
coords = seg.get("coordinates", {}).get("coordinate", [])

target_lat = coords[0]["latitude"]
target_lon = coords[0]["longitude"]

# 2. Snap to closest reference road point
best_road = min(
    CENTRAL_KOLKATA_ROADS,
    key=lambda r: haversine_m(target_lat, target_lon, r["lat"], r["lon"]),
)
dist_m = haversine_m(target_lat, target_lon, best_road["lat"], best_road["lon"])

cur_spd = seg.get("currentSpeed")
ff_spd = seg.get("freeFlowSpeed")
ratio = (cur_spd / ff_spd) if (cur_spd is not None and ff_spd) else None

# Classify like map colors: Fast (green), Moderate (orange), Slow/Jam (red)
if ratio is None:
    traffic_state = "Unknown"
elif ratio >= 0.75:
    traffic_state = "Fast (Green)"
elif ratio >= 0.45:
    traffic_state = "Moderate (Orange)"
else:
    traffic_state = "Slow / Jam (Red)"

print(f"Coordinate: ({target_lat:.6f}, {target_lon:.6f})")
print(f"Nearest corridor: {best_road['name']} (~{dist_m:.0f} m away)")
print(f"Current / Free-flow speed: {cur_spd} / {ff_spd} km/h (ratio: {ratio:.2f})")
print(f"Traffic state: {traffic_state}")