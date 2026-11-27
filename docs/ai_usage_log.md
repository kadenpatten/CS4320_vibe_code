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
| First idea for the rollout reference: play candidates out on the simulator's true mine layout | At play time that leaks the answer (the policy would never click a mine), making the "ceiling" meaningless | Caught in design before running; rollouts sample layouts from the exact posterior instead (`ml/sampling.py`, tested against brute force) |
| Measured the rollout policy by playing whole games with it | 0.3 games/s, and 10 samples per guess was too noisy to separate candidates; a useful test would take many hours | Redesigned: record decisions with paired rollout values per candidate and estimate headroom with a split-half estimator; the same data serves as training labels |
| Hand-written ML feature/policy tests | Two expectations were wrong (miscounted the kinds of empty-board cells; miscounted a number's neighbors) | Tests failed while the code was right; expectations corrected. Pattern: the AI's hand-worked examples were less reliable than its code |
| Explained the result log's "face glasses" / "face sad" as smiley faces with sunglasses or a frown | The AI had inferred the pictures from the site's image file names (`glasses.svg`, `sad.svg`) without looking; the site actually shows a star with a checkmark and a red shield | **Caught by the user**; screenshots of the button confirmed it, and the driver's comments were corrected (the file names still identify win/loss correctly) |
| Hand-written exact-counting tests | Two examples were wrong (a "pinned" mine that wasn't pinned; a "50/50" that was symmetric) while the brute-force tests passed | Test failed; examples redone and checked by hand and by brute force |

## AI suggestions we kept, with evidence

- Simulator validated against the live site before use (39/100 live vs 35.6%
  over 1000 simulated expert games).
- Exact mine counting: +2.65 win-rate points on 10,000 paired expert games
  (McNemar p ≈ 1e-24).
- Measuring headroom before building a stronger learner ("How much
  improvement do you think we could get doing per-level models? What
  alternatives do you see?"): the AI proposed a rollout reference with a
  split-half estimator. It showed no measurable headroom on expert
  (−0.3 points per game on later guesses, CI −1.0 to +0.4), which saved a
  ~5 hour rollout-labelled training run that would have fit noise.
- Live check before trusting a surprising number: a 10-game live run with
  the model won only 6/10; rather than change anything, the AI inspected the
  losses (three forced 50/50s) and ran 100 games per policy (model 93%,
  solver 88%), consistent with the simulator.
