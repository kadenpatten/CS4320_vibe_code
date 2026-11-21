import json
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass
class BoardCapture:
    image: object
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


def load_capture(image_path, metadata_path):
    image_path = Path(image_path)
    metadata_path = Path(metadata_path)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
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
