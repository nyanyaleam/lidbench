# LIDBench -- benchmark and surrogate-assisted optimisation for LID allocation
# Copyright (C) 2026 LIDBench authors
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software
# Foundation, either version 3 of the License, or (at your option) any later
# version. This program is distributed WITHOUT ANY WARRANTY; see the LICENSE
# file, or <https://www.gnu.org/licenses/>, for details.
"""Minimal reader and writer for SWMM 5 ``.inp`` files.

Only what the benchmark needs: section parsing, unit detection, and writing a
copy of a model with a new rainfall time series, new ``[LID_CONTROLS]`` and
``[LID_USAGE]`` sections and recomputed subcatchment imperviousness. Nothing
here replaces a general-purpose SWMM input library; it is deliberately small so
that what the benchmark changes in a model is auditable line by line.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

US_FLOW_UNITS = {"CFS", "GPM", "MGD"}
M3_PER_FT3 = 0.0283168466
M2_PER_FT2 = 0.09290304
FT_PER_M = 1.0 / 0.3048

_SECTION = re.compile(r"^\[([A-Za-z_0-9]+)\]")


def subcatchment_id(value) -> str:
    """Render a subcatchment identifier exactly as the ``.inp`` file spells it.

    SWMM object names are strings, but many models name subcatchments with
    digits. Read through pandas those become integers or, worse, floats, and
    ``str(102.0)`` is ``"102.0"``, which SWMM rejects with ``ERROR 209:
    undefined object``. Anything integral is therefore rendered without a
    decimal part.
    """
    if isinstance(value, str):
        return value.strip()
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value).strip()
    if np.isfinite(f) and float(f).is_integer():
        return str(int(f))
    return str(value).strip()


def read_sections(path: str | Path) -> Tuple[Dict[str, List[str]], str]:
    """Parse an ``.inp`` file into ``{SECTION: [data lines]}`` plus raw text.

    Comment lines and blank lines are dropped from the section lists but kept
    in the raw text, so a rewrite preserves them.
    """
    text = Path(path).read_text(errors="replace")
    sections: Dict[str, List[str]] = {}
    current = None
    for line in text.splitlines():
        s = line.strip()
        m = _SECTION.match(s)
        if m:
            current = m.group(1).upper()
            sections.setdefault(current, [])
            continue
        if current is None or not s or s.startswith(";"):
            continue
        sections[current].append(s)
    return sections, text


def option(sections: Dict[str, List[str]], key: str, default=None):
    """Return a value from ``[OPTIONS]``, or ``default``."""
    for line in sections.get("OPTIONS", []):
        parts = line.split()
        if parts and parts[0].upper() == key.upper():
            return parts[1] if len(parts) > 1 else default
    return default


def is_us_units(sections: Dict[str, List[str]]) -> bool:
    """True when the model uses US customary flow units (feet, ft2, inches)."""
    return str(option(sections, "FLOW_UNITS", "CFS")).upper() in US_FLOW_UNITS


# --- LID control definitions, in SI; converted to inches for US models -------

LID_LAYERS: Sequence[Tuple[str, str, Sequence[float] | None]] = (
    ("GREEN_ROOF", "GR", None),
    ("GREEN_ROOF", "SURFACE", (25, 0.8, 0.1, 1.0, 5)),
    ("GREEN_ROOF", "SOIL", (100, 0.5, 0.2, 0.1, 250, 10, 50)),
    ("GREEN_ROOF", "DRAINMAT", (25, 0.5, 0.1)),
    ("PERM_PAVE", "PP", None),
    ("PERM_PAVE", "SURFACE", (2, 0, 0.012, 1.0, 5)),
    ("PERM_PAVE", "PAVEMENT", (120, 0.15, 0, 2500, 0, 0, 0)),
    ("PERM_PAVE", "STORAGE", (300, 0.75, 5, 0)),
    ("PERM_PAVE", "DRAIN", (0, 0.5, 0, 0, 0, 0)),
    ("BIORETENTION", "BC", None),
    ("BIORETENTION", "SURFACE", (150, 0.1, 0, 0, 5)),
    ("BIORETENTION", "SOIL", (600, 0.45, 0.2, 0.1, 50, 10, 80)),
    ("BIORETENTION", "STORAGE", (300, 0.75, 10, 0)),
    ("BIORETENTION", "DRAIN", (0, 0.5, 0, 0, 0, 0)),
)

# positions whose units are mm (length), mm/h (rate) or mm (suction head)
_LEN_IDX = {"SURFACE": [0], "SOIL": [0], "DRAINMAT": [0], "PAVEMENT": [0], "STORAGE": [0]}
_RATE_IDX = {"SOIL": [4], "PAVEMENT": [3], "STORAGE": [2]}
_SUCT_IDX = {"SOIL": [6]}


def lid_control_lines(us_units: bool) -> List[str]:
    """Render ``[LID_CONTROLS]`` for the three benchmark LID types."""
    out: List[str] = []
    for ctrl, layer, vals in LID_LAYERS:
        if vals is None:
            out.append(f"{ctrl}       {layer}")
            continue
        v = [float(x) for x in vals]
        if us_units:
            for i in (_LEN_IDX.get(layer, []) + _SUCT_IDX.get(layer, [])
                      + _RATE_IDX.get(layer, [])):
                v[i] /= 25.4
        rendered = " ".join(
            f"{x:g}" if abs(x - round(x)) < 1e-9 else f"{x:.5g}" for x in v
        )
        out.append(f"{ctrl}       {layer}    {rendered}")
    return out


def timeseries_lines(name: str, intensity: Iterable[float], dt_min: int,
                     us_units: bool) -> List[str]:
    """Render a ``[TIMESERIES]`` block from an intensity series in mm/h."""
    conv = 1 / 25.4 if us_units else 1.0
    out: List[str] = []
    inten = list(intensity)
    for k, v in enumerate(inten):
        hh, mm = divmod(k * dt_min, 60)
        out.append(f"{name}  {hh:02d}:{mm:02d}  {v * conv:.6f}")
    hh, mm = divmod(len(inten) * dt_min, 60)
    out.append(f"{name}  {hh:02d}:{mm:02d}  0.000000")
    return out


def write_inp(src: str | Path, dest: str | Path, areas: pd.DataFrame, *,
              intensity: Sequence[float], dt_min: int = 5, window_h: int = 12,
              storm_name: str = "LIDBENCH_STORM",
              us_units: bool | None = None) -> pd.DataFrame:
    """Write ``src`` to ``dest`` with a LID layout and design storm applied.

    Parameters
    ----------
    areas
        One row per subcatchment with columns ``sub``, ``area``, ``imp_a``,
        ``GR``, ``PP``, ``BC`` and ``flen`` -- all in the *model's own* units
        (ft2 for US models, m2 for SI) except ``flen``, the LID drainage path,
        which is in the model's length unit.
    intensity
        Rainfall intensity in mm/h at ``dt_min`` intervals.

    Returns
    -------
    DataFrame
        The allocation actually written, in SI, one row per subcatchment.

    Notes
    -----
    Subcatchment imperviousness is recomputed so that total impervious area is
    conserved: area converted to LID is removed from the non-LID remainder's
    impervious percentage rather than silently added to the catchment.
    """
    sections, text = read_sections(src)
    if us_units is None:
        us_units = is_us_units(sections)
    storm = timeseries_lines(storm_name, intensity, dt_min, us_units)
    a2 = M2_PER_FT2 if us_units else 1.0

    usage: List[str] = []
    new_imperv: Dict[str, float] = {}
    alloc: List[dict] = []
    # Take each column as its own array. Iterating rows with DataFrame.iterrows
    # would upcast a mixed int/float row to float64 and turn a numeric
    # subcatchment id such as 102 into the string "102.0", which SWMM rejects
    # with "ERROR 209: undefined object".
    subs = [subcatchment_id(v) for v in areas["sub"].to_numpy()]
    col = {c: areas[c].to_numpy(dtype=float) for c in ("area", "imp_a", "GR", "PP", "BC", "flen")}
    for i, sub in enumerate(subs):
        gr, pp, bc = col["GR"][i], col["PP"][i], col["BC"][i]
        area_i, imp_i, flen_i = col["area"][i], col["imp_a"][i], col["flen"][i]
        lid = gr + pp + bc
        non = area_i - lid
        ni = 100.0 * max(imp_i - gr - pp, 0.0) / non if non > 0 else 0.0
        if ni > 100.0:  # fully impervious catchments: include BC in the balance
            ni = min(100.0, 100.0 * max(imp_i - gr - pp - bc, 0.0) / non
                     if non > 0 else 0.0)
        new_imperv[sub] = ni
        alloc.append(dict(
            subcatchment=sub,
            area_m2=float(area_i) * a2,
            imperv_area_m2=float(imp_i) * a2,
            green_roof_m2=float(gr) * a2, perm_pave_m2=float(pp) * a2,
            bioretention_m2=float(bc) * a2,
            new_imperv_pct=ni,
        ))
        for name, a, from_imp in (("GREEN_ROOF", gr, 0.0),
                                  ("PERM_PAVE", pp, 42.857),
                                  ("BIORETENTION", bc, 50.0)):
            if a <= 1e-6:
                continue
            width = a / flen_i if flen_i > 0 else a
            usage.append(
                f"{sub}  {name}  1  {a:.2f}  {width:.4f}  0  {from_imp:.3f}  0  *  *  0"
            )

    options = {
        "START_DATE": "01/01/2020", "REPORT_START_DATE": "01/01/2020",
        "END_DATE": "01/01/2020", "START_TIME": "00:00:00",
        "REPORT_START_TIME": "00:00:00", "END_TIME": f"{window_h:02d}:00:00",
        "REPORT_STEP": "00:05:00", "WET_STEP": "00:05:00",
        "DRY_STEP": "01:00:00", "DRY_DAYS": "0",
    }

    lines: List[str] = []
    current = None
    in_files = False
    seen = {"TIMESERIES": False, "LID_CONTROLS": False, "LID_USAGE": False}
    for line in text.splitlines():
        s = line.strip()
        m = _SECTION.match(s)
        if m:
            current = m.group(1).upper()
            in_files = current == "FILES"
            if current in ("LID_CONTROLS", "LID_USAGE"):
                seen[current] = True
                lines.append(line)
                lines += lid_control_lines(us_units) if current == "LID_CONTROLS" else usage
                continue
            lines.append(line)
            if current == "TIMESERIES":
                seen["TIMESERIES"] = True
                lines += storm
            continue
        if in_files or current in ("LID_CONTROLS", "LID_USAGE"):
            continue
        if current == "TIMESERIES" and s and s.split()[0] == storm_name:
            continue  # drop a pre-existing series of the same name
        if current == "RAINGAGES" and s and not s.startswith(";"):
            lines.append(
                f"{s.split()[0]}  INTENSITY  0:{dt_min:02d}  1.0  TIMESERIES  {storm_name}"
            )
            continue
        if current == "SUBCATCHMENTS" and s and not s.startswith(";"):
            parts = s.split()
            if parts[0] in new_imperv:
                parts[4] = f"{new_imperv[parts[0]]:.4f}"
                lines.append("  ".join(parts))
                continue
        if current == "OPTIONS" and s and not s.startswith(";"):
            key = s.split()[0].upper()
            if key in options:
                lines.append(f"{key}  {options[key]}")
                continue
        lines.append(line)

    tail: List[str] = []
    if not seen["TIMESERIES"]:
        tail += ["", "[TIMESERIES]"] + storm
    if not seen["LID_CONTROLS"]:
        tail += ["", "[LID_CONTROLS]"] + lid_control_lines(us_units)
    if not seen["LID_USAGE"]:
        tail += ["", "[LID_USAGE]"] + usage

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines + tail) + "\n")
    return pd.DataFrame(alloc)


def report_errors(inp: str | Path) -> str:
    """Return SWMM ERROR lines from the report file beside ``inp``, if any."""
    rpt = Path(str(inp).replace(".inp", ".rpt"))
    if not rpt.exists():
        return "(no report file)"
    text = rpt.read_text(errors="replace")
    hits = [ln for ln in text.splitlines() if re.search(r"ERROR\s+\d+", ln)]
    return "\n".join(hits[:6])


def continuity_errors(inp: str | Path) -> Dict[str, float]:
    """Parse runoff and flow-routing continuity errors out of a SWMM report."""
    rpt = Path(str(inp).replace(".inp", ".rpt"))
    out: Dict[str, float] = {}
    if not rpt.exists():
        return out
    for ln in rpt.read_text(errors="replace").splitlines():
        low = ln.lower()
        if "continuity error" in low and "%" in ln:
            try:
                val = float(ln.split("..")[-1].replace("%", "").strip().split()[-1])
            except (ValueError, IndexError):
                continue
            if "runoff" in low:
                out["runoff_pct"] = val
            elif "flow routing" in low:
                out["routing_pct"] = val
    return out
