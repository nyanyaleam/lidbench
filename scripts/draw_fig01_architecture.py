#!/usr/bin/env python3
# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Draw Figure 1 of the paper: the LIDBench architecture.

A schematic, not a plot of data, so it carries no numbers that are not also
stated in the text. Run from the repository root:

    python scripts/draw_fig01_architecture.py --out figures/fig01_architecture.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, MUTED, BAND, BOX, EDGE = "#1A1A1A", "#6B6B6B", "#F2F2F2", "#FFFFFF", "#9A9A9A"
FOCAL, ACCENT = "#1F6FB2", "#B23A2E"
W_IN, H_IN = 7.2, 4.6


def draw(out: Path, font: str = "Liberation Sans", dpi: int = 400) -> Path:
    plt.rcParams.update({
        "font.family": font, "font.size": 9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def band(x0, x1, y0, y1, title, modules):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0,
                     boxstyle="round,pad=0,rounding_size=1.5", fc=BAND, ec="none",
                     zorder=0))
        if title:
            ax.text((x0 + x1) / 2, y1 - 1.8, title, ha="center", va="top",
                    color=INK, fontsize=9, fontweight="bold", zorder=3)
        ax.text(x1 - 1.5, y0 + 1.2, modules, ha="right", va="bottom", color=MUTED,
                fontsize=6.2, family="monospace", zorder=3)

    def box(x, y, w, h, head, sub=None, *, fc=BOX, ec=EDGE, lw=0.8, hs=7.2,
            tc=INK, head_dy=0.17, sub_dy=-0.21, sub_ls=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw,
                     zorder=2))
        cx, cy = x + w / 2, y + h / 2
        if sub is None:
            ax.text(cx, cy, head, ha="center", va="center", fontsize=hs, color=tc,
                    zorder=3)
        else:
            ax.text(cx, cy + h * head_dy, head, ha="center", va="center",
                    fontsize=hs, color=tc, zorder=3)
            ax.text(cx, cy + h * sub_dy, sub, ha="center", va="center",
                    fontsize=hs - 1.1, color=MUTED, zorder=3, linespacing=sub_ls)

    def arrow(p0, p1, *, color=INK, lw=0.9, rad=0.0, ls="-"):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8,
                     color=color, lw=lw, linestyle=ls, zorder=4,
                     connectionstyle=f"arc3,rad={rad}", shrinkA=1.5, shrinkB=1.5))

    band(0.5, 25.0, 19.0, 99.5, "Benchmark", "networks  zoning  storms")
    band(28.0, 71.5, 19.0, 99.5, "Search", "problem  optimisers")
    band(74.5, 99.5, 19.0, 99.5, "Scoring", "scoring  reference")
    band(0.5, 99.5, 0.5, 16.0, "", "uncertainty")

    for i, (h_, s_) in enumerate([
            ("Six SWMM networks", "2 - 165 subcatchments"),
            ("Allocation zones", "k-means;  D = 3 x n$_{zones}$"),
            ("Buildable area", "45 / 16.5 / 1.28 % of imp."),
            ("Design storm", "110 mm, 2 h Chicago"),
            ("Noise floors", "0.94 - 3.16 %")]):
        box(2.0, 81.0 - i * 13.3, 21.5, 11.0, h_, s_)

    cx, cw = 34.0, 22.5
    ys = [81.0, 63.5, 46.0, 28.5]
    box(cx, ys[0], cw, 11.0, "Optimiser", "7 single- + 2 bi-objective")
    box(cx, ys[1], cw, 11.0, "Write LID into .inp", "[LID_CONTROLS], [LID_USAGE]")
    box(cx, ys[2], cw, 11.0, "SWMM 5  via pyswmm", "the only expensive step",
        fc="#EAF2F9", ec=FOCAL, lw=1.4, tc=FOCAL)
    box(cx, ys[3], cw, 11.0, r"$J = V_{\rm flood}/V_0 + \lambda C/C_{\max}$",
        "flood volume and cost, scaled")

    mid = cx + cw / 2
    for a, b in zip(ys[:-1], ys[1:]):
        arrow((mid, a), (mid, b + 11.0))
    ax.text(mid + 1.0, (ys[0] + ys[1] + 11.0) / 2, r"$\mathbf{x}\in[0,1]^D$",
            ha="left", va="center", fontsize=7, color=MUTED)

    gut = 30.6   # the return arrow runs down a clear gutter, crossing no box
    for p0, p1 in (((cx, ys[3] + 5.5), (gut, ys[3] + 5.5)),
                   ((gut, ys[3] + 5.5), (gut, ys[0] + 5.5))):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-", color=INK, lw=0.9,
                     zorder=4, shrinkA=0, shrinkB=0))
    arrow((gut, ys[0] + 5.5), (cx, ys[0] + 5.5))
    ax.text(gut - 1.1, (ys[3] + ys[0]) / 2 + 5.5, "one SWMM run per iteration",
            ha="center", va="center", fontsize=6.8, color=INK, rotation=90)

    sx = cx + cw + 1.6
    box(sx, 66.0, 12.0, 26.0, "Surrogate", "cubic RBF\nor Gaussian\nprocess",
        hs=7.6, head_dy=0.33, sub_dy=-0.12, sub_ls=1.6)
    arrow((sx, 88.0), (cx + cw, 88.0), ls="--", color=ACCENT)
    arrow((cx + cw, 69.5), (sx, 69.5), ls="--", color=MUTED)
    ax.text(sx + 6.0, 63.5, "proposes the next design,\nnever replaces the simulator",
            ha="center", va="top", fontsize=6.6, color=ACCENT, linespacing=1.4)

    for i, (h_, s_) in enumerate([
            ("Gap to best known", "0 % = matched it"),
            ("Tie rate", "share inside the floor"),
            ("Exact Mann-Whitney", "Holm-corrected;  A$_{12}$"),
            ("Mean rank", "Nemenyi distance"),
            ("Reference results", "7 methods x 6 networks")]):
        focal = i == 4
        box(76.0, 81.0 - i * 13.3, 22.0, 11.0, h_, s_,
            fc="#F7EFEE" if focal else BOX, ec=ACCENT if focal else EDGE,
            lw=1.3 if focal else 0.8, tc=ACCENT if focal else INK)

    arrow((cx + cw, 31.0), (76.0, 29.0), rad=-0.10)
    ax.text(67.0, 24.0, "final objective per run", ha="center", va="center",
            fontsize=6.6, color=MUTED, zorder=5)

    uy, uh = 4.0, 8.0
    ax.text(2.0, uy + uh / 2, "Reliability", ha="left", va="center", fontsize=9,
            fontweight="bold", color=INK)
    spans = [(15.0, 18.0, "Best designs"), (37.0, 23.0, "32-storm Sobol ensemble"),
             (64.0, 12.5, "MLH-GP"), (80.5, 17.5, "P(flood <= target)")]
    for x, w, h_ in spans:
        box(x, uy, w, uh, h_, None, hs=7.2)
    for (x0, w0, _), (x1, _, _) in zip(spans[:-1], spans[1:]):
        arrow((x0 + w0, uy + uh / 2), (x1, uy + uh / 2))

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("figures/fig01_architecture.png"))
    ap.add_argument("--font", default="Liberation Sans")
    ap.add_argument("--dpi", type=int, default=400)
    a = ap.parse_args()
    print("wrote", draw(a.out, a.font, a.dpi))
