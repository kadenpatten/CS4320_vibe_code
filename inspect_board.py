"""
Run the observation pipeline on a saved capture.

Usage:
    python inspect_board.py                  # data/board_capture.*
    python inspect_board.py board_capture1   # data/board_capture1.*
    python inspect_board.py board_capture1 --save-golden
"""

import argparse
from collections import Counter
from pathlib import Path

import cv2

from observation.board import classify_board
from observation.capture import load_capture
from observation.cells import value_name
from observation.grid import GridGeometry
from observation.visualize import draw_classification


DATA = Path("data")
DEBUG = Path("debug")
GOLDEN = Path("tests") / "golden"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "capture",
        nargs="?",
        default="board_capture",
        help="capture name in data/ (without extension)"
    )
    parser.add_argument(
        "--save-golden",
        action="store_true",
        help="save the classification as the expected test output "
             "(only after checking the debug image by eye)"
    )
    args = parser.parse_args()

    DEBUG.mkdir(exist_ok=True)

    capture = load_capture(
        DATA / f"{args.capture}.png",
        DATA / f"{args.capture}.json"
    )

    print("\n=== CAPTURE INFORMATION ===")
    print("Image dimensions:", capture.image.shape)
    print("Loaded chunks:", len(capture.metadata["chunks"]))

    geometry = GridGeometry()
    board = classify_board(capture, geometry)

    print("\n=== CLASSIFICATION ===")
    counts = Counter(board.cells.values())

    for value, count in sorted(counts.items()):
        print(f"{value_name(value):>9}: {count}")

    print("Frontier cells:", len(board.frontier()))

    cv2.imwrite(
        str(DEBUG / f"{args.capture}_grid.png"),
        geometry.draw_grid(capture)
    )
    cv2.imwrite(
        str(DEBUG / f"{args.capture}_classified.png"),
        draw_classification(capture, board, geometry)
    )

    print("\n=== OUTPUT ===")
    print(DEBUG / f"{args.capture}_grid.png")
    print(DEBUG / f"{args.capture}_classified.png")

    if args.save_golden:
        GOLDEN.mkdir(parents=True, exist_ok=True)
        path = GOLDEN / f"{args.capture}.json"
        board.save(path)
        print(path)


if __name__ == "__main__":
    main()
