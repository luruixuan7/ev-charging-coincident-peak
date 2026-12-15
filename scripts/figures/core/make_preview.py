# -*- coding: utf-8 -*-
"""Build the four-figure core preview sheet."""
from pathlib import Path

from PIL import Image, ImageDraw

CORE = Path(__file__).resolve().parents[3] / "figures" / "core"

ORDER = [
    ("fig01_aggregation", "Fig. 1  Aggregation"),
    ("fig02_price_response", "Fig. 2  Price response"),
    ("fig03_forecast_calibration", "Fig. 3  Forecast risk and calibration"),
    ("fig04_capacity_policy", "Fig. 4  Capacity risk and load shifting"),
]

thumbs = []
for stem, label in ORDER:
    p = CORE / f"{stem}.png"
    im = Image.open(p).convert("RGB")
    im.thumbnail((900, 600))
    thumbs.append((label, im.copy()))

cols = 2
rows = 2
cw = max(im.width for _, im in thumbs) + 20
ch = max(im.height for _, im in thumbs) + 38
sheet = Image.new("RGB", (cols * cw, rows * ch + 18), "white")
draw = ImageDraw.Draw(sheet)
for i, (label, im) in enumerate(thumbs):
    row, col = divmod(i, cols)
    x = col * cw + 8
    y = row * ch + 28
    draw.text((x, y - 18), label, fill="#14213D")
    sheet.paste(im, (x, y))

out = CORE / "_preview_montage.png"
sheet.save(out)
print("saved", out, sheet.size)
