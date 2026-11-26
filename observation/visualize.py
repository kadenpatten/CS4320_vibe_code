import cv2
import numpy as np

from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED
from observation.grid import GridGeometry


# BGR outline colors for the non-number classes.
SPECIAL_STYLE = {
    FLAG: ("F", (0, 140, 255)),
    MINE: ("M", (0, 0, 255)),
    OCCLUDED: ("?", (255, 0, 255)),
}

LABEL_COLOR = (255, 0, 255)


def draw_analysis(capture, analysis, geometry=None, scale=3, crop=True):
    """
    Render solver output on the capture: certainly-safe cells in green,
    certain mines in red, and other frontier cells shaded by mine
    probability with the percentage printed on them.
    """

    geometry = geometry or GridGeometry()

    image = cv2.resize(
        capture.composite(),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST
    )

    boxes = []

    for (cx, cy), p in analysis.probabilities.items():
        wx, wy = geometry.cell_to_world_pixel(cx, cy)
        ix, iy = capture.world_pixel_to_image(wx, wy)
        x0, y0 = ix * scale + 1, iy * scale + 1
        x1 = x0 + geometry.pitch * scale - 2
        y1 = y0 + geometry.pitch * scale - 2

        boxes.append((x0, y0, x1, y1))

        if p == 0.0:
            color = (0, 170, 0)
        elif p == 1.0:
            color = (0, 0, 220)
        else:
            # Blend from green (low risk) to red (high risk).
            color = (0, int(200 * (1 - p)), int(220 * p))

        overlay = image[y0:y1, x0:x1].copy()
        overlay[:] = color
        image[y0:y1, x0:x1] = cv2.addWeighted(
            image[y0:y1, x0:x1], 0.55, overlay, 0.45, 0
        )

        if 0.0 < p < 1.0:
            cv2.putText(
                image,
                f"{round(p * 100)}",
                (x0 + 6, y0 + geometry.pitch * scale // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                1,
                cv2.LINE_AA
            )

    if crop and boxes:
        pad = geometry.pitch * scale * 2
        arr = np.array(boxes)
        x0 = max(arr[:, 0].min() - pad, 0)
        y0 = max(arr[:, 1].min() - pad, 0)
        x1 = min(arr[:, 2].max() + pad, image.shape[1])
        y1 = min(arr[:, 3].max() + pad, image.shape[0])
        image = image[y0:y1, x0:x1]

    return image


def draw_classification(capture, board, geometry=None, scale=3, crop=True):
    """
    Render the capture enlarged, with each classified cell's predicted
    value printed in its top-left corner so it can be checked against
    what is drawn underneath. Unrevealed cells are left unlabeled.

    If `crop` is True, the output is cropped to the revealed area.
    """

    geometry = geometry or GridGeometry()

    image = capture.composite()
    image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST
    )

    revealed = []

    for (cx, cy), value in board.cells.items():
        if value == UNKNOWN:
            continue

        wx, wy = geometry.cell_to_world_pixel(cx, cy)
        ix, iy = capture.world_pixel_to_image(wx, wy)
        x0, y0 = ix * scale, iy * scale
        x1, y1 = x0 + geometry.pitch * scale, y0 + geometry.pitch * scale

        revealed.append((x0, y0, x1, y1))

        if value in SPECIAL_STYLE:
            text, color = SPECIAL_STYLE[value]
            cv2.rectangle(image, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), color, 2)
        else:
            text, color = str(value), LABEL_COLOR

        cv2.putText(
            image,
            text,
            (x0 + 4, y0 + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    if crop and revealed:
        pad = geometry.pitch * scale
        arr = np.array(revealed)
        x0 = max(arr[:, 0].min() - pad, 0)
        y0 = max(arr[:, 1].min() - pad, 0)
        x1 = min(arr[:, 2].max() + pad, image.shape[1])
        y1 = min(arr[:, 3].max() + pad, image.shape[0])
        image = image[y0:y1, x0:x1]

    return image
