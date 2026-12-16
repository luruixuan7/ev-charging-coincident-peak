# -*- coding: utf-8 -*-
"""Build the figure preview sheet (15 main figures + optional 3D supplement)."""
from pathlib import Path

from PIL import Image, ImageDraw

FIGDIR = Path(__file__).resolve().parents[2] / "figures"

ORDER = [
    "fig01_conceptual_framework",
    "fig02_data_pipeline",
    "fig03_common_temporal_demand",
    "fig04_jiaxing_common_factor_holdout",
    "fig05_price_state_and_load_profiles",
    "fig06_coincidence_distribution",
    "fig07_seasonal_weekday_heterogeneity",
    "fig08_capacity_diversity_relationship",
    "fig09_model_underestimation",
    "fig10_cluster_method_heatmap",
    "fig11_forecast_vs_actual_peaks",
    "fig12_calibration_comparison",
    "fig13_capacity_benchmark",
    "fig14_load_shifting_scenarios",
    "fig15_sync_adaptive_conformal",
    "figS1_3d_seasonal_coincidence",
]

thumbs = []
for stem in ORDER:
    path = FIGDIR / f"{stem}.png"
    if not path.exists():
        print("missing", path)
        continue
    im = Image.open(path).convert("RGB")
    im.thumbnail((520, 380))
    thumbs.append((stem, im.copy()))

cols = 4
rows = (len(thumbs) + cols - 1) // cols
cw = max(im.width for _, im in thumbs) + 16
ch = max(im.height for _, im in thumbs) + 34
sheet = Image.new("RGB", (cols * cw, rows * ch + 26), "white")
draw = ImageDraw.Draw(sheet)
draw.text((8, 6), "EV charging coincidence-peak study: 15 main figures + optional 3D supplement",
          fill="#222222")
for i, (name, im) in enumerate(thumbs):
    row, col = divmod(i, cols)
    x = col * cw + 6
    y = row * ch + 28
    draw.text((x, y + 4), name, fill="#333333")
    sheet.paste(im, (x, y + 18))

out = FIGDIR / "_preview_montage.png"
sheet.save(out)
print("saved", out, sheet.size)
