# AI usage log

Running notes for the one-page AI usage summary. Tool: Claude Code (Claude
Opus) in the terminal, working directly in this repository.

## Representative prompts

- "Let's hear your plan for classifying cells" → the AI proposed reading the
  game's JavaScript state or classifying pixels; we chose pixels.
- "Instead of a simulator, could we just use selenium and use the 1000mines
  site itself?" → Selenium driver for the live site.
- "Let's switch to the 1000mines classic board" → the AI explored the live
  page's DOM before writing the classic-mode driver.
- "What approach do you suggest?" (for the ML) → the hybrid plan: exact
  solver plus a learned guess policy, trained in a simulator.

## AI output that was corrected or rejected

| What the AI did | What was wrong | How it was caught / fixed |
|---|---|---|
| Exact template matching for digit cells | Failed: the browser adds ±2 pixel noise and glyph shapes differ between machines | Replaced by color/alpha classification, validated on hand-checked golden boards |
| Hand-picked test coordinates for known cells | Off by one column from the printed grid | Tests failed; coordinates re-read from the debug image |
| Memory note framing deliberate mine detonation as a scoring strategy | Wrong objective: the game is infinite, so lives must be preserved | **Rejected by the user**; rewritten as "survival is the goal" |
| Captured the board with `execute_script` returning image strings | Leaked ~0.2 MB per capture until the browser tab crashed | Diagnosed from heap growth; switched to the DevTools protocol (`Runtime.evaluate`) |
| Explosion detector: "lots of yellow" | Read a pale-yellow landmark sprite as exploded mines | Bot saved the impossible capture; detector tightened (pure yellow + white-hot) and a regression test added |
| `pan_to` gave up after 6 drags; drags started on the status panel | Bot crashed far from the origin | Large drags, stuck detection, drag band below the panel |
| Classic menu clicked from JavaScript (`element.click()`) | The page ignores script clicks on menu items; level never changed | Debug screenshots; switched to real WebDriver clicks |
| Summary script picked the newest `*_expert` run folder | Picked the simulated run instead of the live one (both end in `_expert`) | Noticed 1000 games instead of 100; reran with explicit folders |
| Trained the first guess model on expert games only | It beat the solver on expert (+1.6 points) but lost 9.2 points on beginner: it opened at (3,3) instead of the corner, never having seen a 9x9 board | Caught by evaluating every level, not just the training level; retrained one model on all levels with board size and mine count as features |
| Hand-written ML feature/policy tests | Two expectations were wrong (miscounted the kinds of empty-board cells; miscounted a number's neighbors) | Tests failed while the code was right; expectations corrected. Pattern: the AI's hand-worked examples were less reliable than its code |
| Hand-written exact-counting tests | Two examples were wrong (a "pinned" mine that wasn't pinned; a "50/50" that was symmetric) while the brute-force tests passed | Test failed; examples redone and checked by hand and by brute force |

## AI suggestions we kept, with evidence

- Simulator validated against the live site before use (39/100 live vs 35.6%
  over 1000 simulated expert games).
- Exact mine counting: +2.65 win-rate points on 10,000 paired expert games
  (McNemar p ≈ 1e-24).
