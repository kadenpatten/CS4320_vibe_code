from pathlib import Path

import cv2

from observation.capture import load_capture
from observation.grid import GridGeometry
from observation.tiles import (
    make_tile_patches,
    create_contact_sheet
)


DATA = Path("data")
DEBUG = Path("debug")

DEBUG.mkdir(exist_ok=True)

# Load Chrome capture.
capture = load_capture(
    DATA / "board_capture.png",
    DATA / "board_capture.json"
)

print("\n=== CAPTURE INFORMATION ===")

print("Image dimensions:", capture.image.shape)
print("Loaded chunks:", len(capture.metadata["chunks"]))

print("Minimum chunk:",
      capture.min_chunk_x,
      capture.min_chunk_y)

print("\n=== GRID RECONSTRUCTION ===")

geometry = GridGeometry()

cells = geometry.extract_cells(capture)

print("Extracted cells:", len(cells))

# Draw predicted grid over the original image.
grid_image = geometry.draw_grid(capture)

cv2.imwrite(
    str(DEBUG / "grid_overlay.png"),
    grid_image
)

# Select cells whose centers fall inside world chunk 0x0.
center_cells = []

for (x, y), image in cells.items():

    world_x = 24 + 25 * x + 12.5
    world_y = 24 + 25 * y + 12.5

    if 0 <= world_x < 512 and 0 <= world_y < 512:
        from observation.tiles import TilePatch

        center_cells.append(
            TilePatch(x, y, image)
        )

print("Cells in central chunk:", len(center_cells))

create_contact_sheet(
    center_cells,
    str(DEBUG / "central_chunk_tiles.png"),
    columns=20,
    scale=3
)

print("\n=== OUTPUT ===")
print("debug/grid_overlay.png")
print("debug/central_chunk_tiles.png")

print("\nObservation pipeline completed.")
