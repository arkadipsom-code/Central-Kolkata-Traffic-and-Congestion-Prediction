import os
import requests
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("TOMTOM_API_KEY")

# Test point near Esplanade / Central Kolkata
lat, lon = 22.5645, 88.3528
url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/relative0/10/json"
params = {
    "key": api_key,
    "point": f"{lat},{lon}",
    "unit": "kmph"
}

response = requests.get(url, params=params, timeout=15)
print("Status code:", response.status_code)
data = response.json()

seg = data.get("flowSegmentData", {})
current_speed = seg.get("currentSpeed")
free_flow_speed = seg.get("freeFlowSpeed")
coords = seg.get("coordinates", {}).get("coordinate", [])

print("Current speed (km/h):", current_speed)
print("Free flow speed (km/h):", free_flow_speed)
print("Number of returned polyline points:", len(coords))
if coords:
    print("First returned point:", coords[0])