"""Dávkové porovnání SSR, MSR, MSRCR a MSRCP na fotografiích."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

import cv2
import numpy as np
from matplotlib.figure import Figure

from retinex import apply_all


PROJECT = Path(__file__).resolve().parent
LABELS = {
    "01_okno.jpg": "Okno\nv protisvětle",
    "02_nocni_ulice.jpg": "Noční ulice\nv Praze",
    "03_papriky.jpg": "Barevné\npapriky",
    "04_astronaut.jpg": "Šálek kávy",
}
# Výřezy z pracovních snímků v poměrných souřadnicích (x0, y0, x1, y1).
DETAILS = {
    "01_okno.jpg": ("Okenní rám", (0.18, 0.19, 0.44, 0.49), ("Originál", "SSR", "MSR")),
    "03_papriky.jpg": ("Žlutá paprika", (0.055, 0.12, 0.32, 0.46), ("Originál", "MSRCR", "MSRCP")),
}


def load_rgb(path):
    """Načte vvstupní obrázek a omezí delší stranu na 1000 pixelů."""

    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        raise ValueError(f"Soubor se nepodařilo načíst jako obrázek: {path}")
    height, width = bgr.shape[:2]
    scale = 1000 / max(height, width)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path, rgb):
    """Uloží výsledek jako PNG."""
    
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError(f"Nepodařilo se vytvořit PNG: {path}")
    encoded.tofile(path)


def draw_table(rows, path):
    """Vykreslí řádky s názvem scény a sloupce se snímky jednotlivých metod."""

    count = len(rows)
    columns = len(rows[0][1])
    # Výška řádku zohledňuje poměr stran. Všechny metody zabírají stejnou šířku.
    heights = []
    for _, panels in rows:
        h, w = next(iter(panels.values())).shape[:2]
        heights.append(min(3.0, max(1.2, 2.7 * h / w)) + 0.31)
    figure = Figure(figsize=(1.28 + 2.8 * columns, 0.3 + sum(heights)), dpi=200)
    grid = figure.add_gridspec(
        count, columns + 1, height_ratios=heights, width_ratios=[0.43] + [1] * columns,
        left=0.012, right=0.993, bottom=0.022, top=1 - 0.28 / figure.get_figheight(),
        wspace=0.028, hspace=0.14,
    )
    previous_headers = ()
    for row, (label, panels) in enumerate(rows):
        label_ax = figure.add_subplot(grid[row, 0])
        label_ax.set_axis_off()
        label_ax.text(0.94, 0.5, label, ha="right", va="center", fontsize=10,
                      color="#263645", linespacing=1.35, transform=label_ax.transAxes)
        headers = tuple(panels)
        for col, (name, rgb) in enumerate(panels.items(), start=1):
            ax = figure.add_subplot(grid[row, col])
            ax.imshow(rgb, interpolation="antialiased")
            ax.set_axis_off()
            if headers != previous_headers:
                ax.set_title(name, fontsize=11, weight="bold", color="#263645", pad=5)
        previous_headers = headers
    figure.savefig(path, facecolor="white")
    figure.clear()


def detail_row(images, specification):
    """Vytvoří řádek s výřezem z pracovního snímku a vybranými metodami."""

    label, (x0, y0, x1, y1), methods = specification
    height, width = images["Originál"].shape[:2]
    left, right = round(x0 * width), round(x1 * width)
    top, bottom = round(y0 * height), round(y1 * height)

    return label, {name: images[name][top:bottom, left:right] for name in methods}


def compare(input_dir, output_dir):
    """Porovná metody na všech snímcích ve složce a uloží výsledky do výstupní složky."""

    if not input_dir.is_dir():
        raise ValueError(f"Vstupní složka neexistuje: {input_dir}")
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Vyber pro výsledky jinou složku než pro vstupní fotografie.")

    # Seřadí soubory podle názvu, připravý výstupní adresář.
    paths = sorted(
        (p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
        key=lambda p: p.name.casefold(),
    )
    if not paths:
        raise ValueError(f"Ve složce nejsou žádné soubory JPG ani PNG: {input_dir}")
    demo = input_dir.resolve() == (PROJECT / "images").resolve()
    stems = Counter(p.stem.casefold() for p in paths)
    use_extensions = max(stems.values()) > 1
    rows, details = [], []
    output_dir.mkdir(parents=True, exist_ok=True)

    # Selhání při čtení snímku nebo výpočtu nepřepíše předchozí výsledky.
    with TemporaryDirectory(dir=output_dir) as temporary:
        stage = Path(temporary)

        # Zpracuje všechny snímky a uloží výsledky do dočasné složky.
        for index, path in enumerate(paths, start=1):
            print(f"[{index}/{len(paths)}] {path.name}", flush=True)

            # Načte snímek a aplikuje všechny metody.
            rgb = load_rgb(path)
            methods = apply_all(rgb)

            # Uloží výsledné obrázky do podsložky pojmenované podle vstupního souboru.
            folder = stage / (path.name if use_extensions else path.stem)
            folder.mkdir()
            for name, result in methods.items():
                save_rgb(folder / f"{name.lower()}.png", result)

            # Připraví řádek s názvem scény a sloupci se snímky jednotlivých metod.
            panels = {"Originál": rgb, **methods}
            label = LABELS.get(path.name) if demo else None
            rows.append((label or fill(path.stem.replace("_", " "), width=14), panels))
            if demo and path.name in DETAILS:
                details.append(detail_row(panels, DETAILS[path.name]))

        # Vykreslí tabulku s výsledky a detailní výřezy.
        draw_table(rows, stage / "porovnani.png")
        if details:
            draw_table(details, stage / "detaily.png")
        for file in stage.rglob("*.png"):
            if file.is_file():
                target = output_dir / file.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                file.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT / "images", help="Složka s JPG a PNG.")
    parser.add_argument("--output", type=Path, default=PROJECT / "results", help="Složka pro výsledky.")
    args = parser.parse_args()
    try:
        compare(args.input, args.output)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Chyba: {error}\n")
    print(f"Tabulka uložena.")


if __name__ == "__main__":
    main()
