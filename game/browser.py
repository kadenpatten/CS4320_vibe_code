"""
Selenium driver for 1000mines.com infinite mode.

Facts about the page this relies on (measured on the live site):

* The board is a set of 512x512 <canvas> chunks inside #anchor, with
  ids like "-1x0". Only chunks near the viewport exist; panning
  creates and removes them.
* #anchor's on-screen position is the world origin, so a cell's
  screen position is anchor + 24 + 25 * cell (+12.5 for its center).
* Dragging pans the board. Left-click reveals, right-click flags.
  Clicking an already revealed number does nothing (no chording).
* #status holds #mode, #high, #score, #things and #helth. Lives are
  shown as hearts ("♥♥♥"), and as "♡×0" once the game is over.
  There is no game-over dialog.
* Buttons #new-game-<level> (inside a hover menu) start a new game.
"""

import base64
import time
from dataclasses import dataclass

import cv2
import numpy as np
from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.common.actions.action_builder import ActionBuilder
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

from observation.capture import BoardCapture
from observation.grid import GridGeometry


URL = "https://www.1000mines.com/#infinite"

LEVELS = ("beginner", "master", "ultimate", "impossible", "deathmatch")

CHUNK_SIZE = 512

# Evaluated through the DevTools protocol rather than execute_script:
# returning the image strings via execute_script leaks them in this
# page's JS heap (~0.2 MB per capture) until the tab crashes.
_GRAB_JS = """
(() => {
  const anchor = document.querySelector('#anchor');
  const rect = anchor.getBoundingClientRect();
  return {
    anchor: [rect.x, rect.y],
    chunks: [...anchor.querySelectorAll('canvas')].map(c => ({
      id: c.id, width: c.width, height: c.height,
      data: c.toDataURL('image/png'),
    })),
  };
})()
"""

_STATUS_JS = """
const text = id => document.getElementById(id)?.textContent ?? '';
return [text('mode'), text('high'), text('score'), text('things'), text('helth')];
"""

_LAYOUT_JS = """
const rect = sel => {
  const e = document.querySelector(sel);
  return e ? e.getBoundingClientRect().toJSON() : null;
};
return {
  viewport: [innerWidth, innerHeight],
  controls: rect('.game-controls'),
  status: rect('#status'),
};
"""


@dataclass(frozen=True)
class GameStatus:
    mode: str
    high_score: int
    score: int
    things: int
    lives: int

    @property
    def over(self):
        return self.lives == 0


def parse_lives(text):
    """'♥♥♥' -> 3, '♡×0' -> 0, '♥×5' -> 5."""

    if "×" in text:
        return int(text.split("×", 1)[1].strip() or 0)

    return text.count("♥")


def _to_int(text):
    digits = "".join(ch for ch in text if ch.isdigit())
    return int(digits) if digits else 0


class Browser:
    """One Chrome window playing 1000mines.com."""

    def __init__(self, headless=False, width=1400, height=1000):
        options = webdriver.ChromeOptions()

        if headless:
            options.add_argument("--headless=new")

        options.add_argument(f"--window-size={width},{height}")
        self.driver = webdriver.Chrome(options=options)
        self.geometry = GridGeometry()

        # Cached page geometry. The layout only changes if the window
        # is resized; the anchor only moves when the board is panned.
        self._layout = None
        self._anchor = None

    # --- Lifecycle -----------------------------------------------------

    def open(self, level="beginner"):
        """Load the site and start a new infinite game at `level`."""

        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")

        self.driver.get(URL)
        WebDriverWait(self.driver, 20).until(
            lambda d: d.find_elements(By.CSS_SELECTOR, "#anchor canvas")
        )

        # Dismiss the "Choose your game" dialog if it appears.
        try:
            button = self.driver.find_element(
                By.CSS_SELECTOR, '[aria-label="Play Infinite"]'
            )
            if button.is_displayed():
                button.click()
        except NoSuchElementException:
            pass

        self.new_game(level)

    def new_game(self, level="beginner"):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")

        # The buttons live in a hover menu, so click them from script.
        self.driver.execute_script(
            f"document.getElementById('new-game-{level}').click()"
        )
        WebDriverWait(self.driver, 10).until(
            lambda d: self.status().mode == level and not self.status().over
        )
        time.sleep(0.5)  # Let the opening area render.
        self._layout = None
        self._anchor = None

    def close(self):
        self.driver.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- Reading -------------------------------------------------------

    def status(self):
        mode, high, score, things, lives = self.driver.execute_script(
            _STATUS_JS
        )

        return GameStatus(
            mode=mode.strip().lower(),
            high_score=_to_int(high),
            score=_to_int(score),
            things=_to_int(things),
            lives=parse_lives(lives),
        )

    def capture(self):
        """Stitch the currently loaded canvas chunks into a BoardCapture."""

        result = self.driver.execute_cdp_cmd("Runtime.evaluate", {
            "expression": _GRAB_JS,
            "returnByValue": True,
        })

        if "exceptionDetails" in result:
            raise RuntimeError(f"capture failed: {result['exceptionDetails']}")

        grab = result["result"]["value"]
        self._anchor = tuple(grab["anchor"])
        chunks = []

        for chunk in grab["chunks"]:
            if (chunk["width"], chunk["height"]) != (CHUNK_SIZE, CHUNK_SIZE):
                raise RuntimeError(f"unexpected chunk size: {chunk['id']}")

            x, y = map(int, chunk["id"].split("x"))
            png = base64.b64decode(chunk["data"].split(",", 1)[1])
            image = cv2.imdecode(
                np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED
            )
            chunks.append((x, y, image))

        if not chunks:
            raise RuntimeError("no board chunks loaded")

        min_x = min(c[0] for c in chunks)
        max_x = max(c[0] for c in chunks)
        min_y = min(c[1] for c in chunks)
        max_y = max(c[1] for c in chunks)

        # Unloaded chunks inside the bounding box stay transparent and
        # would classify as UNKNOWN. metadata["loaded"] lists the real
        # chunks so callers can discard cells outside them.
        image = np.zeros(
            ((max_y - min_y + 1) * CHUNK_SIZE,
             (max_x - min_x + 1) * CHUNK_SIZE, 4),
            np.uint8,
        )

        for x, y, chunk in chunks:
            top = (y - min_y) * CHUNK_SIZE
            left = (x - min_x) * CHUNK_SIZE
            image[top:top + CHUNK_SIZE, left:left + CHUNK_SIZE] = chunk

        metadata = {
            "chunk_size": CHUNK_SIZE,
            "min_chunk_x": min_x,
            "max_chunk_x": max_x,
            "min_chunk_y": min_y,
            "max_chunk_y": max_y,
            "chunks": [{"id": f"{x}x{y}", "x": x, "y": y}
                       for x, y, _ in chunks],
            "loaded": sorted((x, y) for x, y, _ in chunks),
        }

        return BoardCapture(image, metadata)

    # --- Geometry ------------------------------------------------------

    def anchor(self, refresh=False):
        """Viewport position of the world origin (cached between pans)."""

        if refresh or self._anchor is None:
            self._anchor = tuple(self.driver.execute_script(
                "const r = document.querySelector('#anchor')"
                ".getBoundingClientRect(); return [r.x, r.y];"
            ))

        return self._anchor

    def cell_center(self, cell):
        """Viewport coordinates of a cell's center."""

        ax, ay = self.anchor()
        wx, wy = self.geometry.cell_to_world_pixel(*cell)
        half = self.geometry.pitch / 2

        return ax + wx + half, ay + wy + half

    def _clickable_area(self):
        """
        (left, top, right, bottom) of the region where clicks land on
        the board, plus the status panel rect to avoid.
        """

        if self._layout is None:
            self._layout = self.driver.execute_script(_LAYOUT_JS)

        layout = self._layout
        width, height = layout["viewport"]
        top = 120

        if layout["controls"]:
            top = max(top, layout["controls"]["bottom"] + 20)

        return (80, top, width - 40, height - 60), layout["status"]

    def is_clickable(self, cell, margin=0):
        (left, top, right, bottom), status = self._clickable_area()
        x, y = self.cell_center(cell)

        if not (left + margin <= x <= right - margin
                and top + margin <= y <= bottom - margin):
            return False

        if status and (status["left"] - 20 <= x <= status["right"] + 20
                       and y <= status["bottom"] + 20):
            return False

        return True

    # --- Acting --------------------------------------------------------

    def _drag(self, x0, y0, x1, y1, steps=10):
        # Selenium animates each pointer move over 250 ms by default;
        # a short duration per step keeps a pan well under a second.
        actions = ActionBuilder(self.driver, duration=20)
        pointer = actions.pointer_action
        pointer.move_to_location(int(x0), int(y0))
        pointer.pointer_down()

        for i in range(1, steps + 1):
            pointer.move_to_location(
                int(x0 + (x1 - x0) * i / steps),
                int(y0 + (y1 - y0) * i / steps),
            )

        pointer.pointer_up()
        actions.perform()
        self.anchor(refresh=True)

    def pan_to(self, cell, max_drags=200):
        """
        Drag the board until `cell` is near the middle of the view.

        Each drag spans up to nearly the whole board area, centered on
        the view so both ends stay on the board. Far cells take several
        drags; this keeps going as long as the board actually moves.
        """

        (left, top, right, bottom), status = self._clickable_area()

        # Drags must start and end on the board itself; one starting on
        # the status panel (top right) doesn't pan. Use the full-width
        # band below the panel.
        if status:
            top = max(top, status["bottom"] + 20)

        cx, cy = (left + right) / 2, (top + bottom) / 2
        max_dx = (right - left) - 40
        max_dy = (bottom - top) - 40
        stuck = 0

        for _ in range(max_drags):
            if self.is_clickable(cell, margin=100):
                return

            x, y = self.cell_center(cell)
            dx = max(-max_dx, min(max_dx, cx - x))
            dy = max(-max_dy, min(max_dy, cy - y))
            before = self.anchor()

            self._drag(cx - dx / 2, cy - dy / 2, cx + dx / 2, cy + dy / 2)

            if self.anchor() == before:
                stuck += 1
                if stuck >= 3:
                    break
                time.sleep(0.2)
            else:
                stuck = 0

        if not self.is_clickable(cell):
            raise RuntimeError(
                f"could not bring cell {cell} into view "
                f"(cell at {self.cell_center(cell)}, anchor {self.anchor()})"
            )

    def _click(self, cell, button):
        if not self.is_clickable(cell):
            self.pan_to(cell)

        x, y = self.cell_center(cell)
        actions = ActionBuilder(self.driver, duration=0)
        actions.pointer_action.move_to_location(int(x), int(y))

        if button == "left":
            actions.pointer_action.click()
        else:
            actions.pointer_action.context_click()

        actions.perform()

    def reveal(self, cell):
        self._click(cell, "left")

    def flag(self, cell):
        self._click(cell, "right")

    def home(self):
        self.driver.execute_script("document.getElementById('ctl-home').click()")
        time.sleep(0.3)
        self.anchor(refresh=True)
