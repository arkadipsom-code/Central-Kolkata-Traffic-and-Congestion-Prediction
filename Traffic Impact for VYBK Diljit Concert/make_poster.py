import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Set clean, non-AI academic font style
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

fig = plt.figure(figsize=(12, 15), dpi=200, facecolor="#FFFFFF")

# Helper for subtle section boxes
def add_box(x, y, w, h, fc="#F8F9FA", ec="#D0D7DE", lw=1.0, radius=0.01):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.005,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=fig.transFigure
    )
    fig.patches.append(box)

# ==========================================
# 1. HEADER BANNER (Clean Navy Academic Bar)
# ==========================================
header = patches.Rectangle((0, 0.90), 1, 0.10, facecolor="#1B2A4A", edgecolor="none", transform=fig.transFigure)
fig.patches.append(header)

fig.text(0.04, 0.955, "TRAFFIC IMPACT BRIEF: VYBK STADIUM CONCERT", color="#FFFFFF", fontsize=19, fontweight="bold")
fig.text(0.04, 0.922, "Diljit Dosanjh Aura India Tour  |  Salt Lake Stadium, Kolkata  |  Dec 19, 11:28 AM – Dec 20, 03:28 AM IST",
         color="#CBD5E1", fontsize=10.5)
fig.text(0.96, 0.922, "5 km Buffer Study", color="#F59E0B", fontsize=10, fontweight="bold", ha="right")

# ==========================================
# 2. TOP KPI STRIP (4 Crisp Stat Cards)
# ==========================================
kpis = [
    ("192", "Logging Cycles", "5-min intervals (16 hrs)"),
    ("100%", "API Success Rate", "1,920 / 1,920 valid readings"),
    ("95", "Closure Flags", "Phoolbagan-CIT Rd (19:33–03:23)"),
    ("5.0 km/h", "Worst Speed Drop", "Kadapara Metro @ 22:28 IST"),
]

card_w = 0.215
gap = 0.02
start_x = 0.04
for i, (val, label, sub) in enumerate(kpis):
    cx = start_x + i * (card_w + gap)
    add_box(cx, 0.805, card_w, 0.075, fc="#F1F5F9", ec="#CBD5E1", lw=1.0, radius=0.008)
    fig.text(cx + card_w / 2, 0.850, val, fontsize=19, fontweight="bold", color="#1B2A4A", ha="center")
    fig.text(cx + card_w / 2, 0.830, label, fontsize=9.5, fontweight="bold", color="#334155", ha="center")
    fig.text(cx + card_w / 2, 0.813, sub, fontsize=7.5, color="#64748B", ha="center")

# ==========================================
# 3. SECTION A: ZONE x PHASE CONGESTION CHART
# ==========================================
fig.text(0.04, 0.772, "1.  How Congestion Evolved Across the 3-Ring Network (Mean Congestion Index: 0 = Free, 1 = Jam)",
         fontsize=11.5, fontweight="bold", color="#1B2A4A")

ax1 = fig.add_axes([0.07, 0.56, 0.89, 0.19])
phases = ["Baseline\n(11:28–14:30)", "Ramp-Up\n(14:30–15:00)", "Arrival\n(15:00–19:30)",
          "Concert\n(19:30–22:00)", "Egress\n(22:00–23:35)", "Recovery\n(23:35–03:28)"]

r1 = [0.148, 0.346, 0.512, 0.338, 0.534, 0.255]
r2 = [0.106, 0.205, 0.279, 0.244, 0.035, 0.008]
r3 = [0.065, 0.138, 0.236, 0.220, 0.049, 0.019]

x = range(len(phases))
w = 0.25
b1 = ax1.bar([i - w for i in x], r1, width=w, color="#B91C1C", label="Ring 1: Perimeter (0–1 km)")
b2 = ax1.bar(x, r2, width=w, color="#D97706", label="Ring 2: Diversion (1–3.5 km)")
b3 = ax1.bar([i + w for i in x], r3, width=w, color="#1E40AF", label="Ring 3: Outer Funnel (3.5–5 km)")

for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=6.5, color="#334155")

ax1.set_xticks(list(x))
ax1.set_xticklabels(phases, fontsize=8.5, color="#1E293B")
ax1.set_ylim(0, 0.65)
ax1.set_ylabel("Mean Congestion Index", fontsize=9, color="#334155")
ax1.grid(axis="y", linestyle="--", alpha=0.4)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5, ncol=3)

# ==========================================
# 4. SECTION B: KEY TAKEAWAY CALLOUTS (3 Columns)
# ==========================================
takeaways = [
    ("ARRIVAL SURGE (15:00–19:30)", "#D97706",
     "All three rings rose together as\nspectators entered the 5 km zone.\nRing 1 jumped +0.364 above baseline.\nRing 2 & 3 peaked between 18:08–19:43."),
    ("DURING SHOW (19:30–22:00)", "#475569",
     "Network pressure eased across every\nring once crowds cleared security gates.\nRing 1 dropped from 0.512 to 0.338.\nPhoolbagan closure flags began at 19:33."),
    ("EGRESS SPIKE (22:00–23:35)", "#B91C1C",
     "Congestion decoupled completely.\nRings 2 & 3 fell to near free flow\n(0.035 & 0.049), while Ring 1 hit its\nday peak (0.534) near Metro & gates.")
]

tw_w = 0.295
for i, (title, color, body) in enumerate(takeaways):
    tx = 0.04 + i * (tw_w + 0.0175)
    add_box(tx, 0.435, tw_w, 0.095, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, radius=0.008)
    bar = patches.Rectangle((tx, 0.525), tw_w, 0.007, facecolor=color, edgecolor="none", transform=fig.transFigure)
    fig.patches.append(bar)
    fig.text(tx + 0.012, 0.505, title, fontsize=8.5, fontweight="bold", color=color)
    fig.text(tx + 0.012, 0.448, body, fontsize=8.0, color="#334155", linespacing=1.45)

# ==========================================
# 5. SECTION C: CORRIDOR IMPACT SUMMARY TABLE
# ==========================================
fig.text(0.04, 0.398, "2.  Peak Bottlenecks & Speed Drops by Corridor (Ranked by Worst Congestion Index)",
         fontsize=11.5, fontweight="bold", color="#1B2A4A")

ax_tbl = fig.add_axes([0.04, 0.135, 0.92, 0.25])
ax_tbl.axis("off")

columns = ["Corridor Name", "Ring", "Baseline CI", "Arrival CI", "Egress CI", "Peak CI", "Min Speed", "Peak Time"]
rows = [
    ["Salt Lake Stadium Metro / Kadapara", "Ring 1", "0.127", "0.538", "0.516", "0.792", "5.0 km/h", "22:28"],
    ["VYBK Stadium / EM Bypass Frontage",  "Ring 1", "0.170", "0.486", "0.553", "0.742", "8.0 km/h", "22:18"],
    ["Maniktala / Narkeldanga Main Rd*",   "R3 / R2","0.157", "0.364", "0.072", "0.545", "10.0 km/h","18:53"],
    ["Salt Lake Sector V (College More)",  "Ring 3", "0.027", "0.246", "0.012", "0.500", "9.0 km/h", "19:28"],
    ["Phoolbagan – CIT Road (95 closures)","Ring 2", "0.158", "0.340", "0.066", "0.500", "9.0 km/h", "19:43"],
    ["Beliaghata Main Road",               "Ring 2", "0.107", "0.273", "0.004", "0.478", "12.0 km/h","19:23"],
    ["Ultadanga / HUDCO Crossing",         "Ring 3", "0.076", "0.194", "0.113", "0.343", "23.0 km/h","18:28"],
    ["Chingrighata / Kankurgachi CIT Rd*", "R2 / R3","0.000", "0.141", "0.000", "0.318", "15.0 km/h","18:08"],
]

tbl = ax_tbl.table(
    cellText=rows,
    colLabels=columns,
    loc="center",
    cellLoc="center",
    colWidths=[0.32, 0.08, 0.095, 0.095, 0.095, 0.095, 0.11, 0.11]
)
tbl.auto_set_font_size(False)
tbl.set_fontsize(8.5)
tbl.scale(1, 1.7)

for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#CBD5E1")
    if r == 0:
        cell.set_facecolor("#1B2A4A")
        cell.set_text_props(color="#FFFFFF", fontweight="bold")
    else:
        cell.set_facecolor("#F8FAFC" if r % 2 == 0 else "#FFFFFF")
        if c == 0:
            cell.set_text_props(ha="left")
        if r in (1, 2) and c in (5, 6):
            cell.set_text_props(color="#B91C1C", fontweight="bold")

# ==========================================
# 6. FOOTER: METHODOLOGY NOTE & AUTHOR
# ==========================================
add_box(0.04, 0.055, 0.92, 0.062, fc="#F1F5F9", ec="#CBD5E1", lw=0.8, radius=0.006)
fig.text(0.055, 0.092,
         "*Methodological Note: At TomTom API zoom level 10, two nearby query pairs (Maniktala / Narkeldanga and Chingrighata / Kankurgachi)",
         fontsize=8.0, color="#334155")
fig.text(0.055, 0.070,
         "snapped to identical macro road segments, yielding 8 unique road segments across 10 queried nodes. Companion chart: vybk_traffic_report.png",
         fontsize=8.0, color="#334155")

fig.text(0.04, 0.025, "Source: TomTom Traffic Flow API (live 5-min polling)  |  Police Curbs: 15:00–23:00 IST",
         fontsize=8.0, color="#64748B")
fig.text(0.96, 0.025, "Prepared by: Arkadip Som  |  Dec 20, 2026",
         fontsize=8.0, color="#1B2A4A", fontweight="bold", ha="right")

plt.savefig("vybk_concert_summary_poster.png", dpi=200, facecolor="#FFFFFF")
print("Saved: vybk_concert_summary_poster.png")