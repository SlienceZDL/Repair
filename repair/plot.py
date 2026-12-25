"""Render the measured Initial / Final panels from device traces only."""

import argparse
import csv
import math
import re
from pathlib import Path

from .grid import BINS, FIELDS, HEADER, LEGACY_HEADER, LEGACY_MODEL, upper_bound
from .plan import require


def load(path, *, historical=False):
    require(re.fullmatch(r"[24]x8-(AG|AR)", path.stem), f"unexpected file name {path}")
    n = int(path.stem[0]) * 8
    keys, values = [], [[], []]
    constants = [k + "_end_ms" for k in FIELDS] + ["vmax_MiB", "gamma"]
    if historical:
        require(
            path.resolve().parent == (Path(__file__).resolve().parents[1] / "references" / "热图"),
            "historical inspection is for bundled reference files only",
        )
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames in (HEADER, LEGACY_HEADER), "invalid heatmap columns")
        long_layout = reader.fieldnames == LEGACY_HEADER
        if historical:
            require(long_layout, "unexpected historical columns")
        for i, row in enumerate(reader):
            require(None not in row and None not in row.values(), "ragged CSV")
            if long_layout and not historical:
                require(
                    all(row[f] == "" for f in LEGACY_MODEL),
                    "mixed model/measurement CSV: regenerate from recorded trace events before plotting",
                )
            a, b, ix, j = (int(row[k]) for k in ("src", "dst", "row", "bin"))
            require(
                0 <= a < n and 0 <= b < n and a != b and (ix - 1, j) == divmod(i, BINS),
                f"row or bin {i}",
            )
            if j == 0:
                keys.append((a, b))
            link = "intra" if a // 8 == b // 8 else "inter"
            require((a, b) == keys[-1] and link == row["link_class"], "link changed")
            c = tuple(float(row[k]) for k in constants)
            if i == 0:
                reference = c
                t = max(c[:2])
                if historical:
                    # Inspect the legacy CSV grid as recorded. Never used by render().
                    t = float(row["t_end_ms"]) * BINS
                require(
                    all(math.isfinite(x) and x > 0 for x in c) and c[-1] == 0.5, "invalid scale"
                )
            require(
                c == reference
                and all(
                    math.isclose(float(row[k]), t * (j + offset) / BINS, abs_tol=1e-10)
                    for offset, k in enumerate(("t_start_ms", "t_end_ms"))
                ),
                "inconsistent time or scale",
            )
            for s, key in enumerate(FIELDS):
                x = float(row[key + "_MiB"])
                require(0 <= x <= c[-2] + 1e-8, "invalid cell")
                require(
                    x == 0 or float(row["t_start_ms"]) < c[s],
                    "positive load after measured completion",
                )
                values[s].append(x)
    require(
        keys
        and len(values[0]) == len(keys) * BINS
        and keys == sorted(set(keys), key=lambda p: (p[0] // 8 != p[1] // 8, *p)),
        "link order or missing bins",
    )
    boundary = sum(a // 8 == b // 8 for a, b in keys)
    require(boundary in (n * 4, n * 7) and boundary < len(keys), "missing intra/inter rows")
    if not historical:
        require(
            reference[-2] == upper_bound(max(map(max, values))),
            "scale does not match measured cells",
        )
    return keys, boundary, values, reference, t


def compatible_csv(path, destination):
    """Keep old column positions without imputing any values in the four removed fields."""
    load(path)
    out = destination / path.name
    require(
        not out.resolve().is_relative_to(Path(__file__).resolve().parents[1] / "references"),
        "choose an empty compatibility output directory outside references",
    )
    if out.exists():
        require(
            not out.is_symlink() and out.resolve() != path.resolve(),
            "choose a separate regular file",
        )
        with out.open(encoding="utf-8-sig", newline="") as stream:
            require(
                next(csv.reader(stream)) == LEGACY_HEADER,
                "existing compatible file has different columns",
            )
        require(load(out) == load(path), "existing compatible file differs")
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with path.open(encoding="utf-8-sig", newline="") as src, out.open("x", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=LEGACY_HEADER)
        writer.writeheader()
        writer.writerows(reader)
    load(out)
    return out


def render(path, fonts=None, output_dir=None, *, matched=False):
    out = ((output_dir or path.parent) / path.name).with_suffix(".pdf")
    references = Path(__file__).resolve().parents[1] / "references"
    require(
        not out.resolve().is_relative_to(references), "protect reference PDFs: use --output-dir"
    )
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager as fm
    from matplotlib.colors import LinearSegmentedColormap, PowerNorm
    from matplotlib.ticker import MaxNLocator

    keys, cut, values, constants, t = load(path)
    family = "Times New Roman"
    if fonts:
        for face in ("labels.ttf", "labels-bold.ttf"):
            p = fonts / face
            fm.fontManager.addfont(str(p))
            require(
                fm.FontProperties(fname=str(p)).get_name() == family, "expected Times New Roman"
            )
    try:
        fm.findfont(family, fallback_to_default=False)
    except ValueError:
        family = "STIXGeneral"
        print("未找到 Times New Roman，使用 STIXGeneral。精确复刻请指定 --fonts。")
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 15,
            "axes.labelcolor": "#354654",
            "axes.edgecolor": "#9aaab5",
            "text.color": "#193349",
            "xtick.color": "#405765",
            "ytick.color": "#405765",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.9,
            "axes.axisbelow": True,
            "axes.unicode_minus": False,
            "ytick.labelsize": 14,
            "xtick.labelsize": 14,
            "axes.titlesize": 17,
            "axes.labelsize": 16,
        }
    )
    scale = LinearSegmentedColormap.from_list(
        "load", ["#ffffff", "#fff0e8", "#fcb796", "#fa7554", "#da2923", "#a40815", "#66000d"], 512
    )
    vmax, gamma = constants[-2:]
    norm = PowerNorm(gamma, vmin=0, vmax=vmax)
    count = len(keys)
    h = count * 18.5 / 72
    w = 7.52
    W, H = 18.78, h + 2
    fig = plt.figure(figsize=(W, H), dpi=144)

    def axes(left, width):
        return fig.add_axes((left / W, 0.86 / H, width / W, h / H))

    name = path.stem.replace("-", " ")
    if matched or path.parent.parent.name.startswith("nic-"):
        name += "  (NIC matched pair)"
    fig.suptitle(name, fontsize=24, y=1 - 0.105 / H, weight="bold")
    for col, title in enumerate(("Initial", "Final")):
        ax = axes(1.21 + 9.01 * col, w)
        image = ax.imshow(
            np.asarray(values[col]).reshape(count, BINS),
            interpolation="none",
            cmap=scale,
            norm=norm,
            extent=(0, t, count, 0),
            aspect="auto",
        )
        ax.set(xlim=(0, t * 1.083), ylim=(count, 0))
        for i in range(1, count):
            a, b = keys[i - 1][0], keys[i][0]
            major = i == cut
            if major or (a != b and (i < cut or a // 8 != b // 8)):
                ax.plot(
                    [-0.80 / w, 1],
                    [i, i],
                    transform=ax.get_yaxis_transform(),
                    clip_on=False,
                    zorder=2,
                    color="#31485d" if major else "#647e90",
                    alpha=0.85 if major else 0.33,
                    lw=0.94 if major else 0.53,
                )
        end = constants[col]
        ax.axvline(end, color="#253748", ls=(0, (4, 3)), lw=1.15)
        ax.text(
            end + t * 0.038,
            count / 2,
            f"{end:.2f} ms",
            rotation=90,
            fontsize=16,
            ha="center",
            va="center",
            color="#243b52",
            bbox=dict(facecolor="white", edgecolor="none", pad=2),
        )
        ax.set_title(title, size=20, weight="bold", pad=10)
        ax.set_yticks(np.arange(count) + 0.5, [f"{a}→{b}" for a, b in keys], size=14, va="center")
        ax.tick_params(axis="y", length=3, pad=5, colors="#193349")
        ax.text(
            -0.375 / w,
            1 + 0.116 / h,
            "Rank",
            ha="center",
            va="bottom",
            transform=ax.transAxes,
            fontsize=16,
            weight="bold",
        )
        for label, y in (("Intra", 1 - cut / (2 * count)), ("Inter", (count - cut) / (2 * count))):
            ax.text(
                -0.994 / w,
                y,
                label,
                transform=ax.transAxes,
                ha="center",
                va="center",
                size=17,
                weight="bold",
                rotation=90,
            )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 1.5, 2, 2.5, 4, 5, 10]))
        ax.set_xlabel("Time (ms)", fontsize=17, labelpad=7)
        ax.tick_params(axis="x", length=3, pad=5, labelsize=15)
    bar = fig.colorbar(image, cax=axes(W - 1.04 + 0.245, 0.186))
    ticks = [0] + [round(vmax * x * 2) / 2 for x in (0.0625, 0.25, 0.5625, 1.0)]
    if len(set(ticks)) < 5:
        ticks = [vmax * x for x in (0, 0.0625, 0.25, 0.5625, 1.0)]
    bar.set_ticks(ticks)
    bar.ax.set_yticklabels([f"{q:g}" for q in ticks], fontsize=14)
    bar.outline.set_linewidth(0.6)
    bar.ax.set_title("MiB", fontsize=16, pad=10)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"Title": name, "CreationDate": None})
    plt.close(fig)
    print(out, family, count, "links")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--fonts", type=Path)
    parser.add_argument("--output-dir", type=Path, help="write PDFs to a separate directory")
    parser.add_argument(
        "--matched", action="store_true", help="label a historical NICusage comparison"
    )
    parser.add_argument(
        "--compat17-dir", type=Path, help="also write a compatible CSV with four empty model fields"
    )
    args = parser.parse_args()
    paths = sorted(args.input.glob("[24]x8-A[GR].csv")) if args.input.is_dir() else [args.input]
    require(paths, "no heatmaps")
    for path in paths:
        render(path, args.fonts, args.output_dir, matched=args.matched)
        if args.compat17_dir:
            print(compatible_csv(path, args.compat17_dir))


if __name__ == "__main__":
    main()
