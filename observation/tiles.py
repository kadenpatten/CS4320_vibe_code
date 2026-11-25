from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TilePatch:
    x: int
    y: int
    image: np.ndarray


def make_tile_patches(cells):
    return [
        TilePatch(
            x=coords[0],
            y=coords[1],
            image=image
        )
        for coords, image in cells.items()
    ]


def create_contact_sheet(
    patches,
    output_path,
    columns=20,
    scale=3
):
    """
    Create a visual sheet of extracted tiles.

    Each tile is labeled with its global coordinates.
    """

    if not patches:
        raise ValueError("No tile patches supplied")

    tile_size = 25
    label_height = 20

    rows = (len(patches) + columns - 1) // columns

    sheet = np.full(
        (
            rows * (tile_size * scale + label_height),
            columns * tile_size * scale,
            3
        ),
        255,
        dtype=np.uint8
    )

    for index, patch in enumerate(patches):
        row = index // columns
        col = index % columns

        x = col * tile_size * scale
        y = row * (tile_size * scale + label_height)

        image = patch.image

        if image.shape[2] == 4:
            alpha = image[..., 3:4].astype(np.float32) / 255.0
            image = (
                image[..., :3] * alpha + 255.0 * (1.0 - alpha)
            ).astype(np.uint8)

        enlarged = cv2.resize(
            image,
            (tile_size * scale, tile_size * scale),
            interpolation=cv2.INTER_NEAREST
        )

        sheet[
            y:y + tile_size * scale,
            x:x + tile_size * scale
        ] = enlarged

        cv2.putText(
            sheet,
            f"{patch.x},{patch.y}",
            (x, y + tile_size * scale + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (0, 0, 0),
            1
        )

    cv2.imwrite(output_path, sheet)

    return sheet
