"""Render mean held-out losses with the standard library."""
import csv
from statistics import mean
from .transfer import ROOT, ARMS


def draw():
    with (ROOT / "transfer.csv").open() as f:
        rows = list(csv.DictReader(f))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 408">',
           '<rect width="960" height="408" fill="#fafafa"/>',
           '<g font-family="Arial,sans-serif" fill="#192f44" font-size="15">']
    colors = ["#00796a", "#b45916", "#304cb2"]
    for i, name in enumerate(["Shape label", "Unrelated label", "Repeat origin"]):
        x = 230 + i * 185
        svg.append(f'<circle cx="{x}" cy="30" r="5" fill="{colors[i]}"/>')
        svg.append(f'<text x="{x+12}" y="35">{name}</text>')
    for left, key, title, high in [(62, "loss", "All vocabulary tokens", 1.0),
                                   (537, "binary_loss", "Only the two origin answers", 0.76)]:
        def y(v):
            return 337 - (v - 0.60) * 240 / (high - 0.60)

        svg.append(f'<text x="{left}" y="77" font-weight="bold">{title}</text>')
        for j in range(5):
            value = 0.60 + (high - 0.60) * j / 4
            h = y(value)
            svg.append(f'<path d="M{left} {h}h385" stroke="#d5dbe2"/>')
            svg.append(f'<text x="{left-9}" y="{h+5}" text-anchor="end">{value:.2f}</text>')
        for t in [25, 100, 150, 200, 250, 300]:
            svg.append(f'<text x="{left+(t-25)*1.4}" y="360" text-anchor="middle">{t}</text>')
        for arm, color in zip(ARMS, colors):
            points = []
            for t in range(25, 301, 25):
                v = mean(float(r[key]) for r in rows if r["arm"] == arm and int(r["step"]) == t)
                points.append(f"{left+(t-25)*1.4:.1f},{y(v):.2f}")
            svg.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="3"/>')
    svg.append('<text x="480" y="392" text-anchor="middle">Training updates · Mean loss in nats · Lower is better · Different vertical scales</text></g></svg>')
    (ROOT / "transfer.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    draw()
