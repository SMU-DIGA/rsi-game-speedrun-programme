# <img src="logos/emblem.svg" width="46" align="absmiddle" alt=""> Recursive Self-Improvement for Game Speedrunning

**[Live ladder and videos](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/)** · [中文](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/) · Contact: [xrwang@smu.edu.sg](mailto:xrwang@smu.edu.sg)

An LLM writes a program that plays a game from the screen with keyboard and mouse, tests it on levels it has not seen, and rewrites it round after round from its own failures. This repository is the public scoreboard of that work: a ladder of five games, from Super Mario Bros. up to Minecraft's Ender Dragon and Sekiro, with every clear, failure and recording.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ladder.en.dark.svg">
  <img alt="Recursive Self-Improvement for Game Speedrunning · Ladder" src="ladder.en.svg">
</picture>

| Rung | Game | | Segments | Cleared |
|---|---|---|---|---|
| 05 | Sekiro: Shadows Die Twice | real time on Windows | 34 | 33 |
| 04 | Minecraft | survival | 13 | 7 (dragon from nothing: once, with help from the LLM) |
| 03 | Stardew Valley | 1.6 · real time on Windows | 31 | 31 |
| 02 | Celeste Classic | PICO-8 | 31 | 31 (average pass rate 100%) |
| 01 | Super Mario Bros. | NES | 32 | 32 (average pass rate 77%) |

## Latest

- 🔴 **Sekiro**: fighting the **final boss** now: Emma and Isshin Ashina. _(live since 12-31)_
- 🔴 **Minecraft**: the first test of three games in a row **was not passed**. Two of the three did not clear and were stopped after 32 and 37 in-game hours, with 16 and 21 deaths; the third is still running, for the record only. Three practice games also run, all from an empty inventory, and the program is updated when a problem turns up. In two of them the LLM led the player directly for a stretch when it was stuck, so those two do not count as the program alone. _(live since 12-30 21:15)_
- **2027-01-01** Stardew Valley: our best official run of the Mines speedrun is now 3 h 40 min 38 s.
- **2027-01-01** Stardew Valley: the first official run of the Mines speedrun, from a new save to floor 50 in 5 h 36 min 05 s.
- **2027-01-01** Stardew Valley: for the first time the program went from a new save to floor 50 of the Mines on one unchanged code, in 5 h 48 min.
- **2026-12-31** Sekiro: Lone Shadow Vilehand beaten, and the castle top reached with full health.
- **2026-12-31** Sekiro: the Guardian Ape beaten in fight number 524, in 230 seconds, without a death.
- **2026-12-30** Stardew Valley: in the first practice save for the Mines speedrun the program reached floor 50.

All 159 dispatches, per-level results and recordings: [the ladder site](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/).

## What is here

- **Results**: pass rates on unseen random variants for every level and room, and how each game was scored, on [the site](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/).
- **[Sekiro: from the well to the Ashina Depths](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/sekiro.html#en)**: step by step, with every pitfall and fix.
- **[Stardew Valley: Mines floor 1 → 120, the wedding, moving to Ginger Island, floor 10 of its volcano](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/stardew.html#en)**: step by step, with every pitfall and fix.
- **Code**: the programs that cleared [Super Mario Bros.](code/mario) and [Celeste Classic](code/celeste), one file per level or room.

## Contact

[xrwang@smu.edu.sg](mailto:xrwang@smu.edu.sg)

---

<sub>Game logos from Wikimedia Commons (mostly public domain; Celeste logo © Maddy Makes Games, CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:Celeste_video_game_logo.png). Trademarks belong to their owners and are used only to identify the games. Stardew Valley logo © ConcernedApe, taken from the game's cover art. The ladder emblem is an original design.</sub>
