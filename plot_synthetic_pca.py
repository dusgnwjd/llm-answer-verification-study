import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.transforms import offset_copy
from scipy.spatial import ConvexHull


root = Path(__file__).resolve().parent
data = json.loads((root / "synthetic_data_8items_17_19_24_overlap.json").read_text(encoding="utf-8"))
windows_fonts = [Path("C:/Windows/Fonts/malgun.ttf"), Path("C:/Windows/Fonts/malgunbd.ttf")]
if all(font.is_file() for font in windows_fonts):
    for font in windows_fonts:
        font_manager.fontManager.addfont(font)
available = set(font_manager.get_font_names())
preferred = ["Malgun Gothic", "Noto Sans CJK KR", "Apple SD Gothic Neo"]
font_family = next((name for name in preferred if name in available), None)
if font_family is None:
    raise SystemExit("Install a Korean font, such as Noto Sans CJK KR, then run again.")
plt.rcParams.update({"font.family": font_family, "axes.unicode_minus": False})

sizes = [sum(row[-1] == group for row in data["pca"]) for group in data["groups"]]
styles = [
    (f"군집 {i+1} · {n}건", color, marker)
    for i, (n, color, marker) in enumerate(zip(sizes, ["#17696C", "#3E62A8", "#BB601E"], ["o", "s", "^"]))
]
ink, muted = "#172D3D", "#496275"
fig, ax = plt.subplots(figsize=(9.6, 6.7))
fig.patch.set_facecolor("#FFFFFF")
fig.subplots_adjust(left=.11, right=.96, top=.73, bottom=.19)
ax.set_facecolor("#F7FAFC")
ax.set_axisbelow(True)
ax.grid(color="#DFE8EE", linewidth=.75)
ax.axhline(0, color="#8FA4B3", linewidth=.9, linestyle=(0, (4, 4)))
ax.axvline(0, color="#8FA4B3", linewidth=.9, linestyle=(0, (4, 4)))
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("bottom", "left"):
    ax.spines[side].set_color("#B7C7D1")

for group, (_, color, _) in enumerate(styles):
    points = [row[-3:-1] for row in data["pca"] if row[-1] == data["groups"][group]]
    hull = ConvexHull(points)
    vertices = [points[index] for index in hull.vertices]
    ax.add_patch(Polygon(vertices, closed=True, facecolor=color, edgecolor="none", alpha=.09, zorder=1))
    ax.add_patch(Polygon(vertices, closed=True, facecolor="none", edgecolor=color,
                         alpha=.54, linewidth=1.2, zorder=2))
    ax.scatter(*data["centers"][group], marker="X", s=110, facecolor=color,
               edgecolor="white", linewidth=1.05, zorder=4)

buckets = defaultdict(list)
for row in data["pca"]:
    buckets[tuple(row[-3:-1])].append(row)
prototype = "SIM-3-01"
boundary_ids = {sample for cases in data["boundary_cases"].values() for sample in cases}
for (x, y), rows in buckets.items():
    overlaps = sorted(rows, key=lambda row: row[0] != prototype)
    for index, row in enumerate(overlaps):
        if len(overlaps) == 1 or row[0] == prototype:
            dx = dy = 0
        else:
            angle = (2 * math.pi * index / len(overlaps)) + math.pi / 4
            dx, dy = 5 * math.cos(angle), 5 * math.sin(angle)
        _, color, marker = styles[data["groups"].index(row[-1])]
        transform = offset_copy(ax.transData, fig=fig, x=dx, y=dy, units="points")
        ax.scatter(x, y, marker=marker, s=59, transform=transform, facecolor=color,
                   linewidth=.85, edgecolor="white", alpha=.92, zorder=3)
        if row[0] in boundary_ids:
            ax.scatter(x, y, s=166, transform=transform, facecolor="none",
                       edgecolor="#596D7A", linestyle="--", linewidth=1, zorder=4)
        if row[0] == prototype:
            reference = (x, y)

ax.scatter(*reference, s=198, facecolor="none", edgecolor=ink, linewidth=1.4, zorder=4)
ax.annotate("SIM-3-01\nB 오추천 프롬프트 원문", xy=reference, xytext=(.025, 1.055),
            textcoords="axes fraction", va="top",
            fontsize=10, color=ink, linespacing=1.35, zorder=5,
            bbox={"boxstyle": "round,pad=.48", "fc": "#FFFFFF", "ec": "#B7C7D1"},
            arrowprops={"arrowstyle": "-", "color": ink, "lw": 1.1, "shrinkA": 7, "shrinkB": 8})
ax.set_xlim(min(x for x, y in buckets) - .36, max(x for x, y in buckets) + .36)
ax.set_ylim(min(y for x, y in buckets) - .20, max(y for x, y in buckets) + .21)
pc1, pc2 = data["variance"][:2]
ax.set_xlabel(f"PC1  ({pc1:.1%})", color=ink, fontsize=11, labelpad=8)
ax.set_ylabel(f"PC2  ({pc2:.1%})", color=ink, fontsize=11, labelpad=8)
ax.tick_params(colors=muted, labelsize=9, length=3)
legend = [
    Line2D([], [], marker=marker, linestyle="none", color=color, markersize=7, label=label)
    for label, color, marker in styles
]
fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.103, .822), frameon=False,
           ncol=3, fontsize=10, labelcolor=ink, handletextpad=.35, columnspacing=1.7)
fig.text(.11, .925, "합성 설문 응답의 8문항 PCA", fontsize=24, weight="bold", color=ink)
fig.text(.11, .875, f"S02·S04·S07·S08·S11~S14 · 합성 60건 · PC1과 PC2의 누적 설명분산 {pc1+pc2:.1%}",
         fontsize=11.2, color=muted)
fig.text(.11, .082, "색과 기호는 k-means 군집이며, ×는 군집 중심입니다. 점선 원 4개는 가까운 두 중심까지의 거리가 비슷한 사례입니다.",
         fontsize=9.3, color=muted)
fig.text(.11, .053, f"군집 인원에 맞춰 선택한 합성 예시입니다. 설정한 유형과 {data['matching']}/60건이 일치했습니다.",
         fontsize=9.3, color=muted)
assert sum(map(len, buckets.values())) == 60
fig.savefig(root / "pca_clusters.png", dpi=210, facecolor=fig.get_facecolor())
