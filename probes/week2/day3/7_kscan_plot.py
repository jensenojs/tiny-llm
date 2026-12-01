"""从三版 K 扫描原始输出画图, 不手抄任何数。

跑法 (仓库根目录): python3 probes/week2/day3/7_kscan_plot.py
输入: docs/evidence/day3-vanilla-kscan-v123.txt 的两次独立运行
输出: docs/evidence/day3-vanilla-kscan.svg
每个 K 取两次运行中位数的中位数。上图横轴按 K 的比例, 下图横轴按 log2(K)。
这轮测量没有 K=4 与 K=64, 图中不补这两个点。
"""

import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "docs/evidence/day3-vanilla-kscan-v123.txt"
OUT = ROOT / "docs/evidence/day3-vanilla-kscan.svg"

ROW = re.compile(
    r"^\s*(\d+)\s*\|"
    r"\s*([\d.]+) \([^)]*\)\s*\|"
    r"\s*([\d.]+) \([^)]*\)\s*\|"
    r"\s*([\d.]+) \([^)]*\)\s*\|\s*(True|False)\s*$"
)


def load():
    runs = {}
    for line in RAW.read_text().splitlines():
        match = ROW.match(line)
        if not match:
            continue
        k = int(match.group(1))
        assert match.group(5) == "True", f"K={k} 的 v3 与 v2 不是逐位相等"
        runs.setdefault(k, ([], [], []))
        for version in range(3):
            runs[k][version].append(float(match.group(version + 2)))
    ks = sorted(runs)
    assert all(len(runs[k][0]) == 2 for k in ks), "每个 K 应有两次运行"
    series = [
        [statistics.median(runs[k][version]) for k in ks]
        for version in range(3)
    ]
    return ks, series


def panel(y0, ks, series, xmap, xticks, title):
    x0, w, h, pad = 0, 560, 300, 60
    ymax = 9000
    sx = lambda v: x0 + pad + xmap(v) * (w - pad - 20)
    sy = lambda v: y0 + 20 + (1 - v / ymax) * (h - 60)
    out = [f'<text x="{x0 + w / 2}" y="{y0 + 14}" text-anchor="middle" font-size="13">{title}</text>']
    out.append(f'<line x1="{sx(xticks[0][0])}" y1="{sy(0)}" x2="{x0 + w - 20}" y2="{sy(0)}" stroke="black"/>')
    out.append(f'<line x1="{x0 + pad}" y1="{sy(0)}" x2="{x0 + pad}" y2="{sy(ymax)}" stroke="black"/>')
    for yv in range(0, ymax + 1, 1000):
        out.append(f'<line x1="{x0 + pad - 4}" y1="{sy(yv)}" x2="{x0 + w - 20}" y2="{sy(yv)}" stroke="#ddd"/>')
        out.append(f'<text x="{x0 + pad - 6}" y="{sy(yv) + 4}" text-anchor="end" font-size="10">{yv}</text>')
    for xv, label in xticks:
        out.append(f'<text x="{sx(xv)}" y="{sy(0) + 14}" text-anchor="middle" font-size="10">{label}</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h - 8}" text-anchor="middle" font-size="11">K（输出个数）</text>')
    out.append(f'<text x="{x0 + 12}" y="{sy(ymax / 2)}" font-size="11" transform="rotate(-90 {x0 + 12} {sy(ymax / 2)})" text-anchor="middle">一次 dispatch 的时间 µs</text>')
    for ys, color, shape in series:
        pts = " ".join(f"{sx(k):.1f},{sy(y):.1f}" for k, y in zip(ks, ys))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1"/>')
        for k, y in zip(ks, ys):
            cx, cy = sx(k), sy(y)
            if shape == "circle":
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.5" fill="{color}"/>')
            elif shape == "square":
                out.append(f'<rect x="{cx - 3.5:.1f}" y="{cy - 3.5:.1f}" width="7" height="7" fill="{color}"/>')
            else:
                out.append(f'<polygon points="{cx:.1f},{cy - 4:.1f} {cx - 4:.1f},{cy + 3.5:.1f} {cx + 4:.1f},{cy + 3.5:.1f}" fill="{color}"/>')
    return out


def main():
    ks, values = load()
    series = [
        (values[0], "#c0392b", "circle"),
        (values[1], "#2471a3", "square"),
        (values[2], "#1e8449", "triangle"),
    ]
    kmax = max(ks)
    lin = lambda k: k / kmax
    lg = lambda k: math.log2(k) / math.log2(kmax)
    body = []
    body += panel(0, ks, series, lin, [(0, "0"), (4096, "4096"), (8192, "8192"), (12288, "12288"), (16384, "16384")], "横轴按 K 的比例")
    body += panel(310, ks, series, lg, [(k, str(k)) for k in ks], "横轴按 log2(K)")
    body.append('<circle cx="80" cy="34" r="3.5" fill="#c0392b"/><text x="88" y="38" font-size="11">第 1 版</text>')
    body.append('<rect x="76.5" y="44.5" width="7" height="7" fill="#2471a3"/><text x="88" y="52" font-size="11">第 2 版</text>')
    body.append('<polygon points="80,55 76,62.5 84,62.5" fill="#1e8449"/><text x="88" y="66" font-size="11">第 3 版</text>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="560" height="620" font-family="sans-serif">'
           '<rect width="100%" height="100%" fill="white"/>' + "".join(body) + "</svg>\n")
    OUT.write_text(svg)
    print(f"{'K':>6} {'v1':>8} {'v2':>8} {'v3':>8}")
    for k, a, b, c in zip(ks, *values):
        print(f"{k:>6} {a:8.1f} {b:8.1f} {c:8.1f}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
