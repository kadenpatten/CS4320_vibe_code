from dataclasses import dataclass
import math

import cv2


@dataclass
class GridGeometry:
    pitch: int = 25
    global_origin_x: int = 24
    global_origin_y: int = 24

    def world_pixel_to_cell(self, x, y):
        """
        Convert global world pixel coordinates
        into global Minesweeper cell coordinates.
        """

        cell_x = math.floor(
            (x - self.global_origin_x) / self.pitch
        )

        cell_y = math.floor(
            (y - self.global_origin_y) / self.pitch
        )

        return cell_x, cell_y

    def cell_to_world_pixel(self, cell_x, cell_y):
        """
        Return the top-left grid boundary of a cell.
        """

        x = self.global_origin_x + cell_x * self.pitch
        y = self.global_origin_y + cell_y * self.pitch

        return x, y

    def extract_cells(self, capture):
        """
        Extract complete tile interiors from the composite image.

        Returns:
            Dictionary:
                (global_cell_x, global_cell_y) -> image crop
        """

        image = capture.image
        height, width = image.shape[:2]

        world_origin_x = (
            capture.min_chunk_x * capture.chunk_size
        )

        world_origin_y = (
            capture.min_chunk_y * capture.chunk_size
        )

        cells = {}

        # Enumerate a generous range, then discard
        # cells that aren't completely inside the image.

        first_x = math.floor(
            (world_origin_x - self.global_origin_x) /
            self.pitch
        ) - 1

        last_x = math.ceil(
            (world_origin_x + width - self.global_origin_x) /
            self.pitch
        ) + 1

        first_y = math.floor(
            (world_origin_y - self.global_origin_y) /
            self.pitch
        ) - 1

        last_y = math.ceil(
            (world_origin_y + height - self.global_origin_y) /
            self.pitch
        ) + 1

        for cell_y in range(first_y, last_y + 1):
            for cell_x in range(first_x, last_x + 1):

                world_x, world_y = self.cell_to_world_pixel(
                    cell_x, cell_y
                )

                # Exclude the one-pixel grid boundary.
                x0 = world_x + 1 - world_origin_x
                y0 = world_y + 1 - world_origin_y

                x1 = world_x + self.pitch - world_origin_x
                y1 = world_y + self.pitch - world_origin_y

                if (
                    x0 < 0 or y0 < 0 or
                    x1 > width or y1 > height
                ):
                    continue

                crop = image[y0:y1, x0:x1].copy()

                cells[(cell_x, cell_y)] = crop

        return cells

    def draw_grid(self, capture):
        """Draw predicted grid lines over the captured image."""

        output = capture.image.copy()
        height, width = output.shape[:2]

        world_x = (
            capture.min_chunk_x * capture.chunk_size
        )

        world_y = (
            capture.min_chunk_y * capture.chunk_size
        )

        # Find the first grid line inside the image.
        start_x = (
            self.global_origin_x -
            world_x
        ) % self.pitch

        start_y = (
            self.global_origin_y -
            world_y
        ) % self.pitch

        for x in range(start_x, width, self.pitch):
            cv2.line(
                output,
                (x, 0),
                (x, height - 1),
                (0, 255, 0),
                1
            )

        for y in range(start_y, height, self.pitch):
            cv2.line(
                output,
                (0, y),
                (width - 1, y),
                (0, 255, 0),
                1
            )

        return output
