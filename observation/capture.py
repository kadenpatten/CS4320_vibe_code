import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class BoardCapture:
    image: np.ndarray  # BGRA; unrevealed cells are fully transparent.
    metadata: dict

    @property
    def min_chunk_x(self):
        return self.metadata["min_chunk_x"]

    @property
    def min_chunk_y(self):
        return self.metadata["min_chunk_y"]

    @property
    def chunk_size(self):
        return self.metadata["chunk_size"]

    def image_to_world_pixel(self, x, y):
        """Convert composite image pixels to global world pixels."""

        world_x = x + self.min_chunk_x * self.chunk_size
        world_y = y + self.min_chunk_y * self.chunk_size

        return world_x, world_y

    def world_pixel_to_image(self, x, y):
        """Convert global world pixels to composite image pixels."""

        image_x = x - self.min_chunk_x * self.chunk_size
        image_y = y - self.min_chunk_y * self.chunk_size

        return image_x, image_y

    def composite(self, background=(255, 255, 255)):
        """
        Flatten the BGRA capture onto a solid background,
        giving a BGR image that looks like the page does.
        """

        alpha = self.image[..., 3:4].astype(np.float32) / 255.0
        color = self.image[..., :3].astype(np.float32)
        bg = np.array(background, dtype=np.float32)

        return (color * alpha + bg * (1.0 - alpha)).astype(np.uint8)


def load_capture(image_path, metadata_path):
    image_path = Path(image_path)
    metadata_path = Path(metadata_path)

    # Keep the alpha channel: transparency is how unrevealed
    # cells are distinguished from revealed ones.
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    if image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(
            f"Expected a BGRA image with an alpha channel: {image_path}"
        )

    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    expected_width = (
        metadata["max_chunk_x"] -
        metadata["min_chunk_x"] + 1
    ) * metadata["chunk_size"]

    expected_height = (
        metadata["max_chunk_y"] -
        metadata["min_chunk_y"] + 1
    ) * metadata["chunk_size"]

    if image.shape[1] != expected_width:
        raise ValueError("Image width does not match metadata")

    if image.shape[0] != expected_height:
        raise ValueError("Image height does not match metadata")

    return BoardCapture(image, metadata)
