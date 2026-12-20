"""Render both preplanned metrics. Run python3 -m provenire.budget_plot."""
from .budget_summary import ROOT, read, values, SIZES


def render():
    data = read()
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 408">',
             '<rect width="960" height="408" fill="#fafafa"/>',
             '<g font-family="Arial,sans-serif" fill="#192f44" font-size="15">']
    keys = [("repeat", "Repeat origin", "#304cb2"), ("control", "Unrelated group", "#b45916"),
            ("shape", "Shape label", "#00796a")]
    for i, (_, name, color) in enumerate(keys):
        x = 220 + i * 200
        parts.append(f'<circle cx="{x}" cy="29" r="5" fill="{color}"/>')
        parts.append(f'<text x="{x+12}" y="34">{name}</text>')
    for left, metric, title, low, high in [
        (66, "loss", "Held-out loss · lower is better", 0.5, 1.5),
        (538, "accuracy", "Accuracy · higher is better", 0.60, 0.75),
    ]:
        def ypos(v):
            return 338 - (v - low) * 237 / (high - low)

        parts.append(f'<text x="{left}" y="75" font-weight="bold">{title}</text>')
        for j in range(6):
            v = low + (high - low) * j / 5
            label = f"{v:.1f}" if metric == "loss" else f"{v:.0%}"
            y = ypos(v)
            parts.append(f'<path d="M{left} {y}h360" stroke="#d5dbe2"/>')
            parts.append(f'<text x="{left-9}" y="{y+5}" text-anchor="end">{label}</text>')
        for i, size in enumerate(SIZES):
            x = left + 120 * i
            parts.append(f'<text x="{x}" y="359" text-anchor="middle">{size}</text>')
        for arm, _, color in keys:
            points = []
            for i, n in enumerate(SIZES):
                x = left + 120 * i
                y = ypos(values(data, n, arm, metric=metric).mean())
                points.append(f"{x},{y:.2f}")
                parts.append(f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>')
            parts.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="2.4"/>')
    parts.append('<text x="480" y="392" text-anchor="middle">Distinct training examples · Step 300 · Means over 24 seeds</text></g></svg>')
    (ROOT / "budget.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    render()
