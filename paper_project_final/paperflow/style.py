"""Paper figure style: register TeX Gyre Heros (Helvetica clone) and set rcParams."""

from __future__ import annotations

from pathlib import Path


def apply_paper_style(font_dir: Path | str | None = None) -> None:
    """Register TeX Gyre Heros fonts and set matplotlib rcParams."""
    import matplotlib
    import matplotlib.font_manager as fm

    if font_dir is None:
        font_dir = Path(__file__).resolve().parent.parent / "fonts"
    else:
        font_dir = Path(font_dir)

    for otf in sorted(font_dir.glob("*.otf")):
        fm.fontManager.addfont(str(otf))
    for ttf in sorted(font_dir.glob("*.ttf")):
        fm.fontManager.addfont(str(ttf))

    matplotlib.rcParams["font.family"] = "sans-serif"
    matplotlib.rcParams["font.sans-serif"] = [
        "TeX Gyre Heros",
        "Helvetica",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["mathtext.fontset"] = "custom"
    matplotlib.rcParams["mathtext.rm"] = "TeX Gyre Heros"
    matplotlib.rcParams["mathtext.it"] = "TeX Gyre Heros:italic"
    matplotlib.rcParams["mathtext.bf"] = "TeX Gyre Heros:bold"
