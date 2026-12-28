# <img src="logos/emblem.svg" width="46" align="absmiddle" alt=""> Recursive Self-Improvement for Game Speedrun

**[Live ladder and videos](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/)** · [中文](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/) · Contact: [xrwang@smu.edu.sg](mailto:xrwang@smu.edu.sg)

An LLM writes a program that plays a game from the screen with keyboard and mouse, tests it on levels it has not seen, and rewrites it round after round from its own failures. This repository is the public scoreboard of that work: a ladder of five games, from Super Mario Bros. up to Minecraft's Ender Dragon and Sekiro, with every clear, failure and recording.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ladder.en.dark.svg">
  <img alt="Recursive Self-Improvement for Game Speedrun · Ladder" src="ladder.en.svg">
</picture>

| Rung | Game | | Segments | Cleared |
|---|---|---|---|---|
| 05 | Sekiro: Shadows Die Twice | real time on Windows | 29 | 28 |
| 04 | Minecraft | survival | 13 | 7 (dragon from nothing: once, with help from the LLM) |
| 03 | Stardew Valley | 1.6 · real time on Windows | 31 | 31 |
| 02 | Celeste Classic | PICO-8 | 31 | 31 (average pass rate 100%) |
| 01 | Super Mario Bros. | NES | 32 | 32 (average pass rate 77%) |

## Latest

- 🔴 **Minecraft**: two whole games **played by the program alone** are running, both from an empty inventory. The LLM does not operate them; only the program is updated on the way. One has 0 deaths, the other 1; both have been in the Nether, neither has blaze rods yet. The goal is for the program alone to clear several games in a row. _(live since 12-28 17:55)_
- **2026-12-28** Minecraft: the first game from an empty inventory to a dead Ender Dragon, with help from the LLM.
- **2026-12-28** Sekiro: into the Gun Fort, and the Long-arm Centipede Giraffe beaten twice in a row without a death.
- **2026-12-28** Sekiro: the Folding Screen Monkeys caught, the Mortal Blade received.
- **2026-12-27** Sekiro: the Armored Warrior is beaten, kicked off the bridge.
- **2026-12-27** Sekiro: Genichiro Ashina beaten 11 times by Dec 27.
- **2026-12-27** Minecraft: the first blaze rods in a whole game from an empty inventory, 7 of them, then lost in a death on the way home.

All 147 dispatches, per-level results and recordings: [the ladder site](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/).

## What is here

- **Results**: pass rates on unseen random variants for every level and room, and how each game was scored, on [the site](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/).
- **[Sekiro: from the well to the Gun Fort](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/sekiro.html#en)**: step by step, with every pitfall and fix.
- **[Stardew Valley: Mines floor 1 → 120, the wedding, moving to Ginger Island, floor 10 of its volcano](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/stardew.html#en)**: step by step, with every pitfall and fix.
- **Code**: the programs that cleared [Super Mario Bros.](code/mario) and [Celeste Classic](code/celeste), one file per level or room.

## Contact

[xrwang@smu.edu.sg](mailto:xrwang@smu.edu.sg)

---

<sub>Game logos from Wikimedia Commons (mostly public domain; Celeste logo © Maddy Makes Games, CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:Celeste_video_game_logo.png). Trademarks belong to their owners and are used only to identify the games. Stardew Valley logo © ConcernedApe, taken from the game's cover art. The ladder emblem is an original design.</sub>
