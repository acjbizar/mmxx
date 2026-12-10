#!/usr/bin/env python3
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from xml.sax.saxutils import escape as xml_escape

import xml.etree.ElementTree as ET

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from shapely.geometry import Polygon, MultiPolygon, box as shp_box
from shapely.ops import unary_union

# Optional: easiest/robust GSUB builder
try:
    from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
except Exception:
    addOpenTypeFeaturesFromString = None


# -----------------------------
# Fixed config
# -----------------------------
FONT_FAMILY = "MMXX"
FONT_STYLE  = "Regular"

DEFAULT_SRC_DIR  = Path("src")
DEFAULT_DIST_DIR = Path("dist")

UPM = 1000
ADVANCE_WIDTH = UPM
ASCENT = UPM
DESCENT = 0

# Each square glyph occupies exactly one em; additional tracking belongs to the layout.
LETTER_SPACING = 0

NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# New filename format: character-u{hex}.svg, optionally multi-codepoint: character-u1f1f3_u1f1f1.svg
UFILE_RE = re.compile(r"^u([0-9A-Fa-f]{4,})(?:_u([0-9A-Fa-f]{4,}))*$")


# -----------------------------
# Helpers
# -----------------------------
def _write_text_lf(path: Path, text: str) -> None:
    """Write UTF-8 text with LF newlines."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)

def _cp_slug_for_char(ch: str) -> str:
    """Return filename slug like u0061 or u1f642."""
    cp = ord(ch)
    hx = format(cp, "x").rjust(4, "0")
    return f"u{hx}"

def _parse_u_slug_to_codepoints(slug: str) -> Optional[List[int]]:
    """
    Parse a slug like:
      u0061
      u1f642
      u1f1f3_u1f1f1
    into a list of ints.
    """
    if not slug.startswith("u"):
        return None
    parts = slug.split("_u")
    if not parts:
        return None
    parts[0] = parts[0][1:]
    cps: List[int] = []
    for hx in parts:
        if not hx or not re.fullmatch(r"[0-9A-Fa-f]{4,}", hx):
            return None
        cp = int(hx, 16)
        if cp < 0 or cp > 0x10FFFF:
            return None
        if 0xD800 <= cp <= 0xDFFF:
            return None
        cps.append(cp)
    return cps

def _svg_font_unicode_attr(ch: str) -> str:
    """
    Safe unicode attribute value for <glyph unicode="...">.
    """
    cp = ord(ch)
    if ch in {"&", "<", ">", '"', "'"}:
        return f"&#x{cp:X};"
    if cp in (0x09, 0x0A, 0x0D):
        return f"&#x{cp:X};"
    if cp < 0x20 or cp == 0x7F:
        return f"&#x{cp:X};"
    return xml_escape(ch, {'"': "&quot;"})


# -----------------------------
# Glyph naming (safe)
# -----------------------------
def glyph_name_for_char(ch: str) -> str:
    cp = ord(ch)
    if cp <= 0xFFFF:
        return f"uni{cp:04X}"
    return f"u{cp:06X}"


# -----------------------------
# File resolution
# -----------------------------
def resolve_glyph_svg(src_dir: Path, ch: str) -> Optional[Path]:
    """
    Prefer new naming:
      character-u{codepoint}.svg
    Fallback to legacy:
      character-{lower}.svg / character-{upper}.svg
    """
    slug = _cp_slug_for_char(ch)
    candidates = [
        src_dir / f"character-{slug}.svg",
        src_dir / f"character-{slug.upper()}.svg",
    ]

    lo = ch.lower()
    up = ch.upper()
    candidates += [
        src_dir / f"character-{lo}.svg",
        src_dir / f"character-{up}.svg",
    ]

    for p in candidates:
        if p.exists():
            return p
    return None

def resolve_inverse_svg(src_dir: Path, ch: str) -> Optional[Path]:
    """
    Inverse files may still be legacy inverse-{char}.svg.
    Also support inverse-u{codepoint}.svg if you ever rename them similarly.
    """
    slug = _cp_slug_for_char(ch)
    candidates = [
        src_dir / f"inverse-{slug}.svg",
        src_dir / f"character-{slug}-alt.svg",
    ]

    lo = ch.lower()
    up = ch.upper()
    candidates += [
        src_dir / f"inverse-{lo}.svg",
        src_dir / f"inverse-{up}.svg",
    ]

    for p in candidates:
        if p.exists():
            return p
    return None

def discover_chars(src_dir: Path) -> List[str]:
    """
    Discover characters from:
      - character-u{hex}.svg  (preferred)
      - character-{char}.svg  (legacy, single-char only)

    Skips multi-codepoint filenames because cmap maps single codepoints.
    """
    chars: set[str] = set()
    skipped_multi: List[str] = []

    for p in src_dir.glob("character-*.svg"):
        stem_part = p.stem[len("character-"):]

        # New format
        if stem_part.startswith("u"):
            cps = _parse_u_slug_to_codepoints(stem_part)
            if not cps:
                continue
            if len(cps) != 1:
                skipped_multi.append(p.name)
                continue
            try:
                chars.add(chr(cps[0]))
            except Exception:
                continue
            continue

        # Legacy single-char format
        if len(stem_part) == 1:
            chars.add(stem_part)

    if skipped_multi:
        print(
            "[warn] Skipped multi-codepoint character SVGs (not directly mappable via cmap):\n"
            + "\n".join(f"  - {n}" for n in sorted(skipped_multi)),
            file=sys.stderr,
        )

    ordered: List[str] = []
    for c in "0123456789":
        if c in chars:
            ordered.append(c)
    for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if c in chars:
            ordered.append(c)
    for c in "abcdefghijklmnopqrstuvwxyz":
        if c in chars:
            ordered.append(c)
    for c in sorted(chars):
        if c not in ordered:
            ordered.append(c)
    return ordered


# -----------------------------
# SVG parsing
# -----------------------------
def _local_name(tag) -> str:
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag

def parse_points(points_str: str) -> List[Tuple[float, float]]:
    nums = [float(x) for x in NUM_RE.findall(points_str)]
    if len(nums) < 6 or len(nums) % 2 != 0:
        raise ValueError(f"Bad polygon points: {points_str!r}")
    return list(zip(nums[0::2], nums[1::2]))

def load_svg_polygons_raw(svg_path: Path) -> Tuple[Tuple[float, float, float, float], List[List[Tuple[float, float]]]]:
    """
    Returns:
      viewBox (minx, miny, w, h)
      raw polys
    Reads only <polygon>.
    """
    root = ET.parse(svg_path).getroot()

    viewbox = root.get("viewBox", "0 0 240 240")
    vb_nums = [float(x) for x in NUM_RE.findall(viewbox)]
    vb = (vb_nums[0], vb_nums[1], vb_nums[2], vb_nums[3]) if len(vb_nums) == 4 else (0.0, 0.0, 240.0, 240.0)

    polys: List[List[Tuple[float, float]]] = []
    for el in root.iter():
        if _local_name(el.tag) != "polygon":
            continue
        pts = el.get("points")
        if pts:
            polys.append(parse_points(pts))

    return vb, polys


# -----------------------------
# Union polygons like Illustrator "Unite"
# -----------------------------
def union_polygons(polys: List[List[Tuple[float, float]]]):
    shp_polys: List[Polygon] = []
    for pts in polys:
        if len(pts) < 3:
            continue
        try:
            p = Polygon(pts)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty:
                shp_polys.append(p)
        except Exception:
            continue

    if not shp_polys:
        return None

    geom = unary_union(shp_polys)
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return None
    return geom

def iter_polygons(geom) -> List[Polygon]:
    if geom is None:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    out: List[Polygon] = []
    try:
        for g in geom.geoms:
            if isinstance(g, Polygon):
                out.append(g)
            elif isinstance(g, MultiPolygon):
                out.extend(list(g.geoms))
    except Exception:
        pass
    return out


# -----------------------------
# Exact inverse inside viewBox
# -----------------------------
def inverse_geom_from_base(vb: Tuple[float, float, float, float], base_geom):
    minx, miny, w, h = vb
    clip = shp_box(minx, miny, minx + w, miny + h)

    if base_geom is None:
        return clip

    try:
        g = base_geom.intersection(clip)
        if g.is_empty:
            return clip
    except Exception:
        g = base_geom

    try:
        inv = clip.difference(g)
        if inv.is_empty:
            return None
        if not inv.is_valid:
            inv = inv.buffer(0)
        if inv.is_empty:
            return None
        return inv
    except Exception:
        return None


# -----------------------------
# Geometry helpers
# -----------------------------
def _signed_area(points: List[Tuple[int, int]]) -> int:
    s = 0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s

def _ensure_winding(points: List[Tuple[int, int]], clockwise: bool) -> List[Tuple[int, int]]:
    if len(points) < 3:
        return points
    is_ccw = _signed_area(points) > 0
    if clockwise and is_ccw:
        return list(reversed(points))
    if (not clockwise) and (not is_ccw):
        return list(reversed(points))
    return points

def _dedupe_consecutive(points: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not points:
        return points
    out = [points[0]]
    for p in points[1:]:
        if p != out[-1]:
            out.append(p)
    return out


# -----------------------------
# Geometry -> TrueType glyph (+ correct LSB)
# -----------------------------
def geom_to_ttglyph_and_lsb(
    vb: Tuple[float, float, float, float],
    geom,
    upm: int = UPM
) -> Tuple[object, int]:
    """
    Returns (glyph, lsb).
    lsb MUST match the outline xMin for correct positioning.
    """
    minx, miny, w, h = vb
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid viewBox: {vb}")

    sx = upm / w
    sy = upm / h

    pen = TTGlyphPen(None)
    if geom is None:
        return pen.glyph(), 0

    polys = iter_polygons(geom)
    polys.sort(key=lambda p: abs(p.area), reverse=True)

    any_point = False
    x_min_outline = None  # type: Optional[int]

    for poly in polys:
        # exterior
        ext_pts: List[Tuple[int, int]] = []
        for x, y in list(poly.exterior.coords)[:-1]:
            xx = (x - minx) * sx
            yy = (h - (y - miny)) * sy  # flip Y
            xi = int(round(xx))
            yi = int(round(yy))
            ext_pts.append((xi, yi))
            any_point = True
            x_min_outline = xi if x_min_outline is None else min(x_min_outline, xi)

        ext_pts = _dedupe_consecutive(ext_pts)
        ext_pts = _ensure_winding(ext_pts, clockwise=True)
        if len(ext_pts) >= 3:
            pen.moveTo(ext_pts[0])
            for p in ext_pts[1:]:
                pen.lineTo(p)
            pen.closePath()

        # holes
        for interior in poly.interiors:
            hole_pts: List[Tuple[int, int]] = []
            for x, y in list(interior.coords)[:-1]:
                xx = (x - minx) * sx
                yy = (h - (y - miny)) * sy
                xi = int(round(xx))
                yi = int(round(yy))
                hole_pts.append((xi, yi))
                any_point = True
                x_min_outline = xi if x_min_outline is None else min(x_min_outline, xi)

            hole_pts = _dedupe_consecutive(hole_pts)
            hole_pts = _ensure_winding(hole_pts, clockwise=False)
            if len(hole_pts) >= 3:
                pen.moveTo(hole_pts[0])
                for p in hole_pts[1:]:
                    pen.lineTo(p)
                pen.closePath()

    if not any_point or x_min_outline is None:
        return pen.glyph(), 0

    return pen.glyph(), int(x_min_outline)

def geom_to_svg_path(
    vb: Tuple[float, float, float, float],
    geom,
    upm: int = UPM,
) -> str:
    """
    Convert shapely geometry to an SVG path string in font coordinates.
    """
    minx, miny, w, h = vb
    if w <= 0 or h <= 0 or geom is None:
        return ""

    sx = upm / w
    sy = upm / h

    polys = iter_polygons(geom)
    polys.sort(key=lambda p: abs(p.area), reverse=True)

    commands: List[str] = []

    def contour_to_commands(points_src, clockwise: bool) -> None:
        pts: List[Tuple[int, int]] = []
        for x, y in list(points_src)[:-1]:
            xx = (x - minx) * sx
            yy = (h - (y - miny)) * sy
            pts.append((int(round(xx)), int(round(yy))))
        pts = _dedupe_consecutive(pts)
        pts = _ensure_winding(pts, clockwise=clockwise)
        if len(pts) < 3:
            return
        commands.append(f"M{pts[0][0]} {pts[0][1]}")
        for x, y in pts[1:]:
            commands.append(f"L{x} {y}")
        commands.append("Z")

    for poly in polys:
        contour_to_commands(poly.exterior.coords, clockwise=True)
        for interior in poly.interiors:
            contour_to_commands(interior.coords, clockwise=False)

    return " ".join(commands)

def _notdef_box_path(upm: int = UPM) -> str:
    m = int(upm * 0.1)
    return f"M{m} {m} L{upm - m} {m} L{upm - m} {upm - m} L{m} {upm - m} Z"


# -----------------------------
# SVG font export
# -----------------------------
def export_svg_font(
    fonts_dir: Path,
    glyph_path_map: Dict[str, str],
    cmap: Dict[int, str],
    hmtx: Dict[str, Tuple[int, int]],
) -> Path:
    svg_path = fonts_dir / f"{FONT_FAMILY.lower()}.svg"
    quote_escape = {'"': "&quot;"}

    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<svg xmlns="http://www.w3.org/2000/svg">',
        '  <defs>',
        f'    <font id="{xml_escape(FONT_FAMILY)}" horiz-adv-x="{ADVANCE_WIDTH + LETTER_SPACING}">',
        f'      <font-face font-family="{xml_escape(FONT_FAMILY, quote_escape)}" units-per-em="{UPM}" ascent="{ASCENT}" descent="{DESCENT}" cap-height="{UPM}" x-height="{UPM}" />',
        f'      <missing-glyph horiz-adv-x="{ADVANCE_WIDTH}" d="{_notdef_box_path()}" />',
    ]

    for cp, gname in sorted(cmap.items()):
        ch = chr(cp)
        d = glyph_path_map.get(gname, "")
        adv, _lsb = hmtx.get(gname, (ADVANCE_WIDTH + LETTER_SPACING, 0))
        glyph_name = glyph_name_for_char(ch)

        attrs = [
            f'glyph-name="{glyph_name}"',
            f'unicode="{_svg_font_unicode_attr(ch)}"',
            f'horiz-adv-x="{adv}"',
        ]
        if d:
            attrs.append(f'd="{xml_escape(d, quote_escape)}"')

        lines.append("      <glyph " + " ".join(attrs) + " />")

    lines += [
        '    </font>',
        '  </defs>',
        '</svg>',
    ]

    _write_text_lf(svg_path, "\n".join(lines) + "\n")
    return svg_path


# -----------------------------
# Font build
# -----------------------------
def build_mmxx_font(src_dir: Path, dist_dir: Path) -> None:
    fonts_dir = dist_dir / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)

    chars = discover_chars(src_dir)
    if not chars:
        raise SystemExit(f"No files found in {src_dir} matching character-u*.svg (or legacy character-?.svg)")

    # base glyph names
    char_to_gname = {ch: glyph_name_for_char(ch) for ch in chars}

    # Alias uppercase ASCII letters to lowercase glyphs when uppercase SVGs are absent.
    alias_cmap: Dict[int, str] = {}
    for lower in "abcdefghijklmnopqrstuvwxyz":
        upper = lower.upper()
        if lower in char_to_gname and upper not in char_to_gname:
            alias_cmap[ord(upper)] = char_to_gname[lower]

    # If inverse-*.svg exists, we expose a .salt glyph + GSUB 'salt'
    inverse_map: Dict[str, str] = {}
    for ch in chars:
        if resolve_inverse_svg(src_dir, ch) is not None:
            base = char_to_gname[ch]
            alt = f"{base}.salt"
            inverse_map[base] = alt

    glyph_order = [".notdef", "space"] + [char_to_gname[ch] for ch in chars] + list(inverse_map.values())

    glyphs: Dict[str, object] = {}
    hmtx: Dict[str, Tuple[int, int]] = {}
    svg_path_map: Dict[str, str] = {}

    # .notdef
    pen = TTGlyphPen(None)
    m = int(UPM * 0.1)
    pen.moveTo((m, m))
    pen.lineTo((UPM - m, m))
    pen.lineTo((UPM - m, UPM - m))
    pen.lineTo((m, UPM - m))
    pen.closePath()
    glyphs[".notdef"] = pen.glyph()
    hmtx[".notdef"] = (ADVANCE_WIDTH, m)

    # space
    pen = TTGlyphPen(None)
    glyphs["space"] = pen.glyph()
    hmtx["space"] = (ADVANCE_WIDTH, 0)
    svg_path_map["space"] = ""

    # cmap
    cmap: Dict[int, str] = {32: "space"}
    for ch in chars:
        cmap[ord(ch)] = char_to_gname[ch]
    cmap.update(alias_cmap)

    missing: List[str] = []
    aliased_uppercase = [chr(cp) for cp in sorted(alias_cmap)]

    # cache base geom for exact inverse computation
    base_geom_by_gname: Dict[str, Tuple[Tuple[float, float, float, float], object]] = {}

    # build base glyphs
    for ch in chars:
        gname = char_to_gname[ch]
        svg_path = resolve_glyph_svg(src_dir, ch)

        if svg_path is None:
            pen = TTGlyphPen(None)
            glyphs[gname] = pen.glyph()
            hmtx[gname] = (ADVANCE_WIDTH + LETTER_SPACING, 0)
            svg_path_map[gname] = ""
            missing.append(ch)
            base_geom_by_gname[gname] = ((0.0, 0.0, 240.0, 240.0), None)
            continue

        vb, raw_polys = load_svg_polygons_raw(svg_path)
        geom = union_polygons(raw_polys)
        base_geom_by_gname[gname] = (vb, geom)

        g, lsb = geom_to_ttglyph_and_lsb(vb, geom, upm=UPM)
        glyphs[gname] = g
        hmtx[gname] = (ADVANCE_WIDTH + LETTER_SPACING, lsb)
        svg_path_map[gname] = geom_to_svg_path(vb, geom, upm=UPM)

    # build alt glyphs as exact inverse of base in the same vb
    for base_gname, alt_gname in inverse_map.items():
        vb, base_geom = base_geom_by_gname.get(base_gname, ((0.0, 0.0, 240.0, 240.0), None))
        inv_geom = inverse_geom_from_base(vb, base_geom)
        g, lsb = geom_to_ttglyph_and_lsb(vb, inv_geom, upm=UPM)
        glyphs[alt_gname] = g
        hmtx[alt_gname] = (ADVANCE_WIDTH + LETTER_SPACING, lsb)
        svg_path_map[alt_gname] = geom_to_svg_path(vb, inv_geom, upm=UPM)

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT, lineGap=0)
    fb.setupOS2(
        version=4,
        # Uppercase aliases and lowercase letters share the full square design height.
        sCapHeight=UPM,
        sxHeight=UPM,
        sTypoAscender=ASCENT,
        sTypoDescender=DESCENT,
        sTypoLineGap=0,
        usWinAscent=max(0, ASCENT),
        usWinDescent=max(0, -DESCENT),
    )
    fb.setupNameTable(
        {
            "familyName": FONT_FAMILY,
            "styleName": FONT_STYLE,
            "uniqueFontIdentifier": f"{FONT_FAMILY}-{FONT_STYLE}",
            "fullName": f"{FONT_FAMILY} {FONT_STYLE}",
            "psName": f"{FONT_FAMILY}-{FONT_STYLE}",
            "version": "Version 1.000",
        }
    )
    fb.setupPost(keepGlyphNames=False)
    fb.setupMaxp()
    fb.setupHead()

    # GSUB 'salt' (base -> base.salt)
    if inverse_map and addOpenTypeFeaturesFromString is not None:
        fea_lines = ["feature salt {"]
        for base, alt in inverse_map.items():
            fea_lines.append(f"  sub {base} by {alt};")
        fea_lines.append("} salt;")
        addOpenTypeFeaturesFromString(fb.font, "\n".join(fea_lines))
    elif inverse_map:
        print("[warn] fontTools.feaLib not available; cannot emit GSUB 'salt'.", file=sys.stderr)

    ttf_path = fonts_dir / f"{FONT_FAMILY}.ttf"
    fb.save(str(ttf_path))

    # WOFF
    font = TTFont(str(ttf_path))
    font.flavor = "woff"
    font.save(str(fonts_dir / f"{FONT_FAMILY}.woff"))

    # WOFF2
    try:
        font = TTFont(str(ttf_path))
        font.flavor = "woff2"
        font.save(str(fonts_dir / f"{FONT_FAMILY}.woff2"))
    except Exception as e:
        print(f"[warn] Could not write WOFF2 (often needs 'brotli'): {e}", file=sys.stderr)

    # SVG font
    svg_font_path = export_svg_font(
        fonts_dir=fonts_dir,
        glyph_path_map=svg_path_map,
        cmap=cmap,
        hmtx=hmtx,
    )

    # Copy CSS
    css_src = src_dir / "style" / "main.css"
    css_dst = fonts_dir / f"{FONT_FAMILY}.css"
    if css_src.exists():
        _write_text_lf(css_dst, css_src.read_text(encoding="utf-8"))
    else:
        print(f"[warn] CSS source not found: {css_src}", file=sys.stderr)

    print(f"Source SVGs:  {src_dir.resolve()}  (character-u{{codepoint}}.svg; legacy character-{{char}}.svg supported)")
    print(f"Inverse flags:{src_dir.resolve()}  (inverse-{{char}}.svg or inverse-u{{codepoint}}.svg) -> GSUB 'salt'")
    print(f"Fonts:        {fonts_dir.resolve()}")
    print(f"TTF:          {ttf_path.resolve()}")
    print(f"SVG font:     {svg_font_path.resolve()}")
    print(f"CSS:          {css_dst.resolve()}")
    if aliased_uppercase:
        print(f"[info] Uppercase aliases mapped to lowercase glyphs: {', '.join(aliased_uppercase)}")
    if missing:
        print(f"[warn] Missing base SVGs for: {', '.join(missing)}", file=sys.stderr)
    if not inverse_map:
        print("[info] No inverse-*.svg found; no 'salt' alternates emitted.")


def main() -> None:
    src_dir = DEFAULT_SRC_DIR
    dist_dir = DEFAULT_DIST_DIR
    if len(sys.argv) >= 2:
        src_dir = Path(sys.argv[1])
    if len(sys.argv) >= 3:
        dist_dir = Path(sys.argv[2])

    build_mmxx_font(src_dir=src_dir, dist_dir=dist_dir)

if __name__ == "__main__":
    main()