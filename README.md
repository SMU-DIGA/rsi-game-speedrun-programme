# <img src="logos/emblem.svg" width="46" align="absmiddle" alt=""> Recursive Self-Improvement for Game Speedrunning

**[Live ladder and videos](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/)** · [中文](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/) · Contact: [xrwang@smu.edu.sg](mailto:xrwang@smu.edu.sg)

An LLM writes a program that plays a game from the screen with keyboard and mouse, tests it on levels it has not seen, and rewrites it round after round from its own failures. This repository is the public scoreboard of that work: a ladder of five games, from Super Mario Bros. up to Minecraft's Ender Dragon and Sekiro, with every clear, failure and recording.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ladder.en.dark.svg">
  <img alt="Recursive Self-Improvement for Game Speedrunning · Ladder" src="ladder.en.svg">
</picture>

| Rung | Game | | Segments | Cleared |
|---|---|---|---|---|
| 05 | Sekiro: Shadows Die Twice | real time on Windows | 32 | 31 |
| 04 | Minecraft | survival | 13 | 7 (dragon from nothing: once, with help from the LLM) |
| 03 | Stardew Valley | 1.6 · real time on Windows | 31 | 31 |
| 02 | Celeste Classic | PICO-8 | 31 | 31 (average pass rate 100%) |
| 01 | Super Mario Bros. | NES | 32 | 32 (average pass rate 77%) |

## Latest

- 🔴 **Minecraft**: eight whole games **played by the program alone** are running side by side, all from an empty inventory; the LLM does not operate them. Three of them are the judged test, three in a row, started on Dec 29 at 07:20: unseen worlds, a frozen program, no updates on the way, and every result will be published. The other five are practice, where the program is updated when a problem turns up; in one of them the program got 7 blaze rods by itself and stored them back in the Overworld. None has an ender pearl yet. _(live since 12-29 07:20)_
- **2026-12-29** Stardew Valley: one version of the program reached volcano floor 10 on five new days in a row.
- **2026-12-29** Sekiro: the Corrupted Monk's illusion in Mibu Village beaten in the thirty-second fight.
- **2026-12-29** Stardew Valley: one version of the program reached volcano floor 10 on three new days in a row, one of them on the first try.
- **2026-12-28** Sekiro: Mist Noble killed.
- **2026-12-28** Sekiro: Snake Eyes Shirahagi beaten in 46 s without a death.
- **2026-12-28** Minecraft: the first game from an empty inventory to a dead Ender Dragon, with help from the LLM.

All 152 dispatches, per-level results and recordings: [the ladder site](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/).

## What is here

- **Results**: pass rates on unseen random variants for every level and room, and how each game was scored, on [the site](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/).
- **[Sekiro: from the well to the Ashina Depths](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/sekiro.html#en)**: step by step, with every pitfall and fix.
- **[Stardew Valley: Mines floor 1 → 120, the wedding, moving to Ginger Island, floor 10 of its volcano](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/stardew.html#en)**: step by step, with every pitfall and fix.
- **Code**: the programs that cleared [Super Mario Bros.](code/mario) and [Celeste Classic](code/celeste), one file per level or room.

## Contact

[xrwang@smu.edu.sg](mailto:xrwang@smu.edu.sg)

---

<sub>Game logos from Wikimedia Commons (mostly public domain; Celeste logo © Maddy Makes Games, CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:Celeste_video_game_logo.png). Trademarks belong to their owners and are used only to identify the games. Stardew Valley logo © ConcernedApe, taken from the game's cover art. The ladder emblem is an original design.</sub>
