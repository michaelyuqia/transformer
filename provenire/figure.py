"""Draw a bilingual wireframe preview from the actual PLY coordinates."""

import numpy as np
from .geometry import ROOT


def main():
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 340" width="960" height="340">',
        '<rect width="960" height="340" fill="#f3f5f2"/>',
        '<g font-family="Arial, sans-serif" fill="#193441">',
        '<text x="30" y="36" font-size="21" font-weight="bold">Simulated relief patches  /  模拟浮雕局部</text>',
        '<text x="30" y="63" font-size="15">1,681 points each · Depth exaggerated for visibility  /  每片 1,681 个点，纵向放大显示</text>',
    ]
    for i, (name, title) in enumerate(
        [
            ("straight", "Straight groove  /  直线凹痕"),
            ("wavy", "Wavy groove  /  波浪形凹痕"),
        ]
    ):
        points = np.loadtxt(ROOT / (name + ".ply"), skiprows=8).reshape(41, 41, 3)
        x, y, z = points.transpose(2, 0, 1)
        u = (x + y) / np.sqrt(2)
        v = (y - x) / np.sqrt(2)
        px = 240 + i * 480 + u * 8.2 + v * 4
        py = 171 + v * 6 - u * 1.4 - 34 * z
        for j in range(40, -1, -1):
            coords = " ".join(f"{a:.0f},{b:.0f}" for a, b in zip(px[:, j], py[:, j]))
            out.append(
                f'<polyline points="{coords}" stroke="#146b69" stroke-width="1.4" fill="none"/>'
            )
        out.append(
            f'<text x="{240+i*480}" y="309" font-size="18" text-anchor="middle">{title}</text>'
        )
    (ROOT / "patches.svg").write_text(
        "\n".join(out + ["</g></svg>\n"]), encoding="utf8"
    )


if __name__ == "__main__":
    main()
