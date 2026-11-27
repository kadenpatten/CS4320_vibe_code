"""
Selenium driver for 1000mines.com classic mode.

Facts about the page this relies on (measured on the live site):

* The board is a CSS grid of <div role="button"> cells, each with
  data-x / data-y (0-based) and data-state: "closed", "flagged",
  "empty", "1".."8", or "bombExploded". Unopened mines are not
  revealed in the DOM, during play or after a loss.
* One mine ends the game. The button above the board
  ([aria-label="New game"]) has a background image whose file name gives
  the game state: smile.svg while playing, glasses.svg after a win,
  sad.svg after a loss. Those names are left over from the classic
  smiley; the pictures are a compass, a star with a checkmark, and a red
  shield. We keep the file names as the state ("face").
* The two counters beside the face are rows of digit images named
  "<digit>.<hash>.svg": mines left (total - flags) and seconds.
* "Game" opens a menu of buttons: New, Beginner, Intermediate,
  Expert, Custom, Standard mode, No guessing mode, Exit.
* Options (all on by default): Opening Move, Area Open, Question
  Marks. With question marks on, right-clicking a flag gives "?", so
  the bot never right-clicks.

The board is read from the cells' data-state, which is exactly what
the page draws in each cell (the SVG tile is chosen from it).
"""

import re
import time
from collections import Counter
from dataclasses import dataclass

from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait

from observation.board import BoardState
from observation.cells import UNKNOWN, FLAG, MINE, OCCLUDED


URL = "https://www.1000mines.com/#classic"

# level -> (width, height, mines)
LEVELS = {
    "beginner": (9, 9, 10),
    "intermediate": (16, 16, 40),
    "expert": (30, 16, 99),
}

MODES = ("standard", "no-guessing")

_STATES = {
    "closed": UNKNOWN,
    "flagged": FLAG,
    "empty": 0,
    "bombExploded": MINE,
    **{str(n): n for n in range(1, 9)},
}

_READ_JS = """
(() => {
  const name = el => {
    const m = (el.style.backgroundImage || '').match(/\\/([^\\/.]+)\\.[0-9a-f]+\\.svg/);
    return m ? m[1] : '';
  };
  const face = document.querySelector('[aria-label="New game"]');
  const bar = face ? face.parentElement : null;
  const counter = i => bar && bar.children[i]
    ? [...bar.children[i].children].map(name).join('') : '';
  return {
    cells: [...document.querySelectorAll('[data-state][data-x][data-y]')]
      .map(e => [+e.dataset.x, +e.dataset.y, e.dataset.state]),
    face: face ? name(face) : '',
    minesLeft: counter(0),
    seconds: counter(2),
  };
})()
"""


def parse_state(state):
    """data-state -> cell value. Unrecognized states return None."""

    if state in _STATES:
        return _STATES[state]

    lowered = state.lower()

    if "question" in lowered:
        return UNKNOWN

    if "bomb" in lowered or "mine" in lowered:
        return MINE

    return None


def bounded_board(values, width, height):
    """
    BoardState for a finite board: the cells plus a one-cell ring of
    OCCLUDED around it. The solver treats OCCLUDED as a revealed
    non-mine with no number, which is exactly how a wall behaves, so
    edge numbers get full constraints and the solver needs no changes.
    """

    cells = {
        (x, y): OCCLUDED
        for x in range(-1, width + 1)
        for y in range(-1, height + 1)
        if not (0 <= x < width and 0 <= y < height)
    }
    cells.update(values)

    return BoardState(cells)


def _to_int(text):
    return int(text) if text.isdigit() else None


@dataclass
class ClassicState:
    board: BoardState      # Padded with an OCCLUDED ring (see bounded_board).
    width: int
    height: int
    total_mines: int
    mines_left: int        # From the counter: total minus flags.
    seconds: int
    face: str
    unrecognized: tuple    # data-state values parse_state didn't know.

    def cell(self, cell):
        return self.board.cells.get(cell)

    def in_bounds(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def count(self, value):
        """
        Number of on-board cells with `value`. Counted once per state
        (a state is a snapshot; its board is never modified).
        """

        counts = self.__dict__.get("_counts")

        if counts is None:
            counts = Counter(
                v for c, v in self.board.cells.items() if self.in_bounds(c)
            )
            self.__dict__["_counts"] = counts

        return counts[value]

    @property
    def lost(self):
        return self.face == "sad" or self.count(MINE) > 0

    @property
    def won(self):
        """Every non-mine cell is open."""

        unopened = self.count(UNKNOWN) + self.count(FLAG)
        return not self.lost and unopened == self.total_mines

    @property
    def over(self):
        return self.lost or self.won

    @property
    def started(self):
        return self.count(UNKNOWN) + self.count(FLAG) < self.width * self.height


class ClassicBrowser:
    """One Chrome window playing classic Minesweeper on 1000mines.com."""

    def __init__(self, headless=False, width=1400, height=1000):
        options = webdriver.ChromeOptions()

        if headless:
            options.add_argument("--headless=new")

        options.add_argument(f"--window-size={width},{height}")
        self.driver = webdriver.Chrome(options=options)
        self.level = None
        self.mode = None
        self.total_mines = None

    # --- Lifecycle -----------------------------------------------------

    def open(self, level="expert", mode="standard"):
        self.driver.get(URL)
        WebDriverWait(self.driver, 20).until(
            lambda d: d.find_elements(By.CSS_SELECTOR, "[data-state][data-x]")
        )

        # Dismiss the "Choose your game" dialog if it appears.
        for button in self.driver.find_elements(
            By.CSS_SELECTOR, '[aria-label="Play Classic"]'
        ):
            if button.is_displayed():
                button.click()
                time.sleep(0.5)

        self.set_level(level, mode)

    def _button(self, text):
        """The visible <button> whose text is exactly `text`, or None."""

        for button in self.driver.find_elements(
            By.XPATH, f"//button[normalize-space(.)='{text}']"
        ):
            if button.is_displayed():
                return button

        return None

    def _menu(self, item):
        """
        Open the Game menu and click `item` in it. These need real
        (WebDriver) clicks; a script-dispatched .click() is ignored.
        """

        game = self._button("Game")

        if game is None:
            raise RuntimeError("Game menu button not found")

        if game.get_attribute("aria-expanded") != "true":
            game.click()

        # The menu items render after the click.
        WebDriverWait(self.driver, 5).until(lambda d: self._button(item))
        self._button(item).click()

    def set_level(self, level, mode="standard"):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {tuple(LEVELS)}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")

        self._menu("No guessing mode" if mode == "no-guessing" else "Standard mode")
        time.sleep(0.2)
        self._menu(level.capitalize())

        width, height, mines = LEVELS[level]
        WebDriverWait(self.driver, 10).until(
            lambda d: len(self._raw()["cells"]) == width * height
        )
        self.level, self.mode, self.total_mines = level, mode, mines
        self.new_game()

    def new_game(self):
        self.driver.find_element(By.CSS_SELECTOR, '[aria-label="New game"]').click()
        WebDriverWait(self.driver, 10).until(
            lambda d: not (s := self.read()).started and s.face != "sad"
        )

    def settle(self):
        """Let any end-of-game redraw (face, revealed mines) finish."""

        time.sleep(0.2)

    def close(self):
        self.driver.quit()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- Reading -------------------------------------------------------

    def _raw(self):
        result = self.driver.execute_cdp_cmd("Runtime.evaluate", {
            "expression": _READ_JS,
            "returnByValue": True,
        })

        if "exceptionDetails" in result:
            raise RuntimeError(f"read failed: {result['exceptionDetails']}")

        return result["result"]["value"]

    def read(self):
        raw = self._raw()
        values = {}
        unrecognized = set()

        for x, y, state in raw["cells"]:
            value = parse_state(state)

            if value is None:
                unrecognized.add(state)
                value = OCCLUDED

            values[(x, y)] = value

        width = max(x for x, _ in values) + 1
        height = max(y for _, y in values) + 1
        mines_left = _to_int(raw["minesLeft"])

        return ClassicState(
            board=bounded_board(values, width, height),
            width=width,
            height=height,
            total_mines=self.total_mines,
            mines_left=self.total_mines if mines_left is None else mines_left,
            seconds=_to_int(raw["seconds"]) or 0,
            face=raw["face"],
            unrecognized=tuple(sorted(unrecognized)),
        )

    # --- Acting --------------------------------------------------------

    def _element(self, cell):
        x, y = cell
        return self.driver.find_element(
            By.CSS_SELECTOR, f'[data-x="{x}"][data-y="{y}"]'
        )

    def reveal(self, cell):
        self._element(cell).click()

    def screenshot(self, path):
        self.driver.save_screenshot(str(path))
