#!/usr/bin/env python
"""Plot the terminal blocks of a HydroMech3D H-matrix."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle


BACKGROUND_COLOR = "#ffffff"
DENSE_COLOR = "#d45757"
DENSE_EDGE_COLOR = "#f3b8b8"
LOW_RANK_BIN_COLORS = (
    "#ffffff",
    "#f5f7f8",
    "#edf1f2",
    "#e5ebed",
    "#dbe4e7",
)
LOW_RANK_EDGE_COLOR = "#c7d3d9"
LABEL_COLOR = "#58636c"
MATRIX_EDGE_COLOR = "#8a949c"


def _load_structure(path):
    with path.open("r", encoding="utf-8") as stream:
        structure = json.load(stream)
    if structure.get("format") != "HydroMech3D H-matrix structure":
        raise ValueError(f"{path} is not a HydroMech3D H-matrix structure file")
    if structure.get("version") != 1:
        raise ValueError(
            f"unsupported H-matrix structure version: {structure.get('version')}"
        )
    required = {
        "operator",
        "receiver entities",
        "source entities",
        "blocks",
        "statistics",
    }
    missing = sorted(required.difference(structure))
    if missing:
        raise ValueError(f"structure file is missing: {', '.join(missing)}")
    return structure


def plot_structure(structure, output_path, dpi=220):
    receiver_count = int(structure["receiver entities"])
    source_count = int(structure["source entities"])
    blocks = structure["blocks"]

    dense_rectangles = []
    low_rank_rectangles = []
    low_rank_labels = []
    for block in blocks:
        x = int(block["source begin"])
        y = int(block["receiver begin"])
        width = int(block["source end"]) - x
        height = int(block["receiver end"]) - y
        if width <= 0 or height <= 0:
            raise ValueError("block bounds must define a positive rectangle")
        rectangle = Rectangle((x, y), width, height)
        if block["type"] == "low rank":
            rank = int(block["rank"])
            if rank <= 0:
                raise ValueError("low-rank blocks must have positive rank")
            low_rank_rectangles.append(rectangle)
            low_rank_labels.append((x, y, width, height, rank))
        elif block["type"] == "dense":
            dense_rectangles.append(rectangle)
        else:
            raise ValueError(f"unsupported block type: {block['type']}")

    matrix_aspect = source_count / receiver_count
    if matrix_aspect >= 1.0:
        figure_size = (8.0, max(3.2, 8.0 / matrix_aspect))
    else:
        figure_size = (max(3.2, 8.0 * matrix_aspect), 8.0)
    figure, matrix_axis = plt.subplots(figsize=figure_size)
    figure.patch.set_facecolor(BACKGROUND_COLOR)
    matrix_axis.set_facecolor(BACKGROUND_COLOR)

    if dense_rectangles:
        dense_collection = PatchCollection(
            dense_rectangles,
            facecolor=DENSE_COLOR,
            edgecolor=DENSE_EDGE_COLOR,
            linewidth=0.24,
            antialiased=True,
        )
        matrix_axis.add_collection(dense_collection)

    if low_rank_rectangles:
        ranks = [label[4] for label in low_rank_labels]
        minimum_rank = min(ranks)
        rank_span = max(ranks) - minimum_rank
        bin_count = len(LOW_RANK_BIN_COLORS)
        if rank_span == 0:
            low_rank_facecolors = [LOW_RANK_BIN_COLORS[0]] * len(ranks)
        else:
            low_rank_facecolors = [
                LOW_RANK_BIN_COLORS[
                    min(
                        bin_count - 1,
                        (rank - minimum_rank) * bin_count // (rank_span + 1),
                    )
                ]
                for rank in ranks
            ]
        low_rank_collection = PatchCollection(
            low_rank_rectangles,
            facecolor=low_rank_facecolors,
            edgecolor=LOW_RANK_EDGE_COLOR,
            linewidth=0.24,
            antialiased=True,
        )
        matrix_axis.add_collection(low_rank_collection)

    # A rank is useful only when the text fits cleanly inside the block. The
    # structure JSON remains the complete, machine-readable source for ranks.
    for x, y, width, height, rank in low_rank_labels:
        normalized_width = width / source_count
        normalized_height = height / receiver_count
        normalized_short_side = min(normalized_width, normalized_height)
        if normalized_short_side < 0.035:
            continue
        x_padding = min(0.06 * width, 0.006 * source_count)
        y_padding = min(0.08 * height, 0.006 * receiver_count)
        matrix_axis.text(
            x + x_padding,
            y + height - y_padding,
            str(rank),
            ha="left",
            va="bottom",
            color=LABEL_COLOR,
            fontsize=4.0,
            fontfamily="monospace",
            fontweight="normal",
            clip_on=True,
        )

    matrix_axis.set_xlim(0, source_count)
    matrix_axis.set_ylim(receiver_count, 0)
    matrix_axis.set_aspect("equal", adjustable="box")
    matrix_axis.margins(0)
    matrix_axis.set_axis_off()
    matrix_axis.add_patch(
        Rectangle(
            (0, 0),
            source_count,
            receiver_count,
            facecolor="none",
            edgecolor=MATRIX_EDGE_COLOR,
            linewidth=0.8,
        )
    )
    figure.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.995)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.015,
        facecolor=BACKGROUND_COLOR,
    )
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description="Plot a HydroMech3D H-matrix structure JSON file."
    )
    parser.add_argument("structure", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=220)
    arguments = parser.parse_args()

    structure = _load_structure(arguments.structure)
    output_path = arguments.output
    if output_path is None:
        output_path = arguments.structure.with_suffix(".png")
    plot_structure(structure, output_path, dpi=arguments.dpi)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
