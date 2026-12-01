# <img src="logos/emblem.svg" width="46" align="absmiddle" alt=""> Recursive Self-Improvement for Game Speedrun

[中文](README.md)

## How we got here, step by step

- **[Sekiro: from the well to Gyoubu](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/sekiro.html#en)** — Three weeks, twelve stages, 46 versions of the fight script: when each stage was reached, what went wrong and how it was fixed, and every kill of Gyoubu.
- **[Stardew Valley: Mines floor 1 → 120](https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/stardew.html#en)** — How each elevator floor was reached over 23 days: in-game date, real time, whether the LLM or the program placed the staircases, and every pitfall and fix on the way.

## Dispatches

**🔴 LIVE · On Air Now**

- 🔴 **Minecraft**: from the world spawn into the End (about 1 world in 30), and **the first Ender Dragon kill in one game from the world spawn** (with an eased start kit); next: a higher rate, a stricter kit, and finally from nothing. _(since 11-28 21:20)_
- 🔴 **Sekiro**: the whole game from a new save (one game world) has **beaten Gyoubu Masataka Oniwa**; on into Ashina Castle (live on Windows). _(since 11-27 00:43)_

- **2026-12-01 08:23** **Stardew Valley: married Abigail!** The side goal after Mines floor 120 is done: the same farmer married Abigail on Summer 16 of Year 23 (courting began in Spring of Year 18, more than five in-game years). Friendship went from “one heart after 33 chats” to two gifts of her favourite pumpkin a week plus a birthday gift, reaching 10 hearts in Fall of Year 22; to raise money the bot switched to farming, upgraded the house, repaired the beach bridge, found the old mariner on the stormy east beach to buy the mermaid's pendant, proposed in the general store the same day, and the wedding followed three days later. The daily routine of about 1,900 game days (water, crops, shipping, finding her in the store to talk or give gifts, buying seeds, going home to sleep) ran by itself for whole weeks; the plan and every first-time step (house upgrade, bridge, pendant, proposal, not pressing Esc on the wedding morning) were done by the LLM with small scripts checked screenshot by screenshot. Screen in, keyboard and mouse out throughout; no game memory or game files read. Video under Recordings &amp; results (live on Windows).
- **2026-11-28 21:20** **Minecraft: the first Ender Dragon kill in one game from the world spawn!** An unseen random world (seed 1907973776), all in one game: the bot threw eyes of ender to find the stronghold (8725 ticks), found the portal room, filled the frame and went into the End (8110 ticks), read the towers and shot the crystals, dug its hideout by the fountain and set off beds when the dragon perched (200 → 180 → 87 → … → 0); 622 xp after the death (30550 ticks). 47385 ticks (about 39.5 min) in all; neither a person nor the LLM operated the game during the run, and the policies were written and debugged by the LLM directly. Note: the start kit is an eased stage (16 eyes of ender, diamond pickaxe, iron sword, diamond armour, 64 bread, 8 beds, a bow and 64 arrows); the test is the same as for the full dragon segment (the dragon really dead, its xp reaching the player). Whole runs like this currently succeed in roughly 1 world in 100+. Next: a higher rate, a stricter kit, and finally from nothing. Video under Recordings &amp; results.
- **2026-11-28 05:40** **Minecraft: the dragon kill rate is up to about one in four.** Same full setting (from the arrival in the End, 16 hp, iron armour, 8 beds, a bow and 64 arrows, all ten crystals standing): the latest program killed the Ender Dragon on 3 of 8 unseen worlds (seeds 10350, 10351, 10352), and 1 of 8 more in a re-test of the same program (seed 10360, 23033 ticks, the fastest), 4 of 16 in all; with the two earlier kills, 6 kills in evaluations. The main change is the finish: once the last bed empties the bar no more beds are wasted; the bot watches the bar from its pit until it is really gone, then walks to the fountain for the xp. The fastest needed only 4 beds (182 → 129 → 79 → 28 → 0). The policies were written and debugged by the LLM directly; neither a person nor the LLM operated the game during the runs. Video under Recordings &amp; results.
- **2026-11-28 02:00** **Minecraft: the first Ender Dragon kill!** An evaluation on an unseen random world (seed 10315), starting at the arrival in the End with 16 hp, iron armour, 8 beds, a bow and 64 arrows, all ten end crystals standing. The bot read each crystal tower's height from its silhouette at a distance and shot the crystals at those heights; then it dug a hideout and a bait spot by the fountain, waited for the dragon to perch and set off beds when its eyes showed (185 → 89 → 39 → 21 → 0). The dragon died at tick 28581 (about 24 min), 617 xp. Judged as before: the dragon really dead and its xp reaching the player. 1 of 24 fresh worlds over three evaluations (the same program re-tested on 8 more: 0; an improved version on 8: 0); the policies were written and debugged by the LLM directly, and neither a person nor the LLM operated the game during the run. Spawn to dragon in a single run is not done yet. Video under Recordings &amp; results.
- **2026-11-27 15:34** **Sekiro**: the bot **beat Gyoubu a seventh time** (301 s, version 46, attacking setup). The branch also started a campaign mode: after a death the bot respawns at the idol and fights again without loading a save. Neither a person nor the LLM operated the game during the fight; the win was checked frame by frame (live on Windows).
- **2026-11-27 15:01** **Sekiro**: the bot **beat Gyoubu a sixth time** (409 s, fight script version 46). Neither a person nor the LLM operated the game during the fight; the win was checked frame by frame (live on Windows).
- **2026-11-27 15:55** **Sekiro**: <a href="https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/games/sekiro.html#les-h">what we learned</a>: how the Gyoubu fixes were found (ten minutes of key tests beat three days of statistics; the cliff skip is a dead end), calibrating readings against recordings, events you can see instead of timers, and why attacking wins. Cross-game lessons are on <a href="https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/#cross-h">the overview</a>. The bot has also rested at the Ashina Castle Gate idol.
- **2026-11-27 15:30** **Stardew Valley**: <a href="https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/games/stardew.html#les-h">what we learned</a>, the lessons from 31 pitfalls between floor 0 and floor 120, e.g. read the screen only and never the game's files, maps made from appearance expire with the seasons, the smallest step must be smaller than the arrival tolerance, budget by the game clock. Since floor 120 the program has also learned to walk into the shop, recognise Abigail and talk to her.
- **2026-11-27 13:29** **Sekiro**: the bot **beat Gyoubu a fifth time, in only 220 s and without dying** (fastest before: 284 s). It is the first fight of an attacking style the LLM built: pressure after every landed rope string, finishing from 0.75 of his posture bar, firecracker chains from 0.6. The whole fight is under Recordings &amp; results (live on Windows).
- **2026-11-27 13:15** **Sekiro**: the bot **beat Gyoubu a fourth time** (415 s, the same fight script). Also new: <a href="https://SMU-DIGA.github.io/rsi-game-speedrun-programme/en/games/sekiro.html#road-h">the step-by-step story from the well to Gyoubu</a>, with the problem and fix at each of twelve stages and the twelve problems of the Gyoubu fight (live on Windows).

<details><summary>Earlier dispatches (102)</summary>

- **2026-11-27 11:30** **Sekiro**: the bot **beat Gyoubu a third time** (431 s). The LLM changed the fight script from the fight logs: the rope attack is cut in two halves around Gyoubu's answer 3.6-3.8 s after the rope's flash, which is guarded; the 1.0-3.4 s after the flash are the calmest, so a low Wolf drinks there (6 of 6); near walls it sprints away. Neither a person nor the LLM operated the game during the fight; the win was checked frame by frame (live on Windows).
- **2026-11-27 10:30** **Stardew Valley**: a <a href="https://SMU-DIGA.github.io/rsi-game-speedrun-programme/milestones/stardew.html#en">floor-by-floor milestone chart</a> of the Mines, floors 10 → 120: the in-game date and real time of each elevator floor, whether the LLM or the program placed the staircases, and the problems each stretch exposed and fixed.
- **2026-11-27 09:55** **Minecraft: first run from the world spawn into the End!** On an unseen random world the bot threw eyes of ender to find the stronghold, dug in, found the portal room, filled the frame and jumped in, with the Ender Dragon's bar on screen; 10240 ticks (about 8.5 min) in all. The policies were written by the LLM directly; neither a person nor the LLM operated the game during the run; the start inventory is what a speedrun usually holds at this point (16 eyes of ender etc.). The whole chain currently succeeds in about 1 world in 30. Next: the Ender Dragon. Video under Recordings &amp; results.
- **2026-11-27 07:21** **Sekiro**: the bot **beat Gyoubu a second time**, in 284 s this time (435 s the first). Fights now run as a series, each from the Gate Fortress save; the fight script recognises a win on the screen itself, and every win was checked frame by frame (live on Windows).
- **2026-11-27 04:31** **Stardew Valley: floor 120, the bottom of the Mines — goal reached!** (Year 18, Spring 18) The program's own dash 115 → 120 took just 36 s. Since floor 75 every staircase was crafted and placed by the program; before each dash and on any wrong floor number it paused for the LLM's screenshot check. Opening the floor-120 chest, leaving the mine, and clearing blocking trees a few times were done by the LLM operating the game directly. Video under Recordings &amp; results (live on Windows).
- **2026-11-27 00:43** **Sekiro: Gyoubu Masataka Oniwa defeated!** In the same new-save world, from the Gate Fortress idol, the bot ran to the field and played the whole 435-s fight with a fight script the LLM had written (phase 1 279 s, phase 2 156 s), ending with a Deathblow on the horse. Neither a person nor the LLM operated the game during the fight. Videos (the last 90 s and the whole fight at 2x) under Recordings &amp; results (live on Windows).
- **2026-11-26 19:33** **Stardew Valley**: Mines **floor 115** reached (Year 17, Summer 20), by the program's own dash 110 → 115 in about 2 min at full health; a misread label on floor 114 was caught by the program's per-floor check and the LLM confirmed it from a screenshot. While gathering, trees blocked the farm exit and the LLM cut through once by operating the game directly. Video under Recordings &amp; results (live on Windows).
- **2026-11-26 14:51** **Stardew Valley**: Mines **floor 110** reached (Year 17, Spring 5), by the program's own dash 105 → 110 in about 2 min, after only 14 game days of gathering (31 last time). On floor 110 the program could not read the dark-red floor label; the LLM confirmed it from a screenshot and, operating the game directly, opened the chest (Space Boots); the label rule has been added. Video under Recordings &amp; results (live on Windows).
- **2026-11-26 10:48** **Stardew Valley**: Mines **floor 105** reached (Year 16, Fall 15), again by the program's own dash: floors 100 → 105 in about 1.5 min at full health; it paused for the LLM's confirmation before the dash. During the 31 days of gathering, the farm's east exit was blocked by trees and the LLM cleared it once by operating the game directly; during the dash neither a person nor the LLM operated the game. Video under Recordings &amp; results (live on Windows).
- **2026-11-26 02:23** **Stardew Valley**: Mines **floor 100** reached (Year 16, Winter 5), again by the program's own dash: floors 95 → 100 in about 2 min at full health; it paused for the LLM's confirmation before the dash (the LLM only checks a screenshot and answers go). Neither a person nor the LLM operated the game during the dash. Video under Recordings &amp; results (live on Windows).
- **2026-11-25 21:09** **Stardew Valley**: Mines **floor 95** reached (Year 15, Summer 13), again by the program's own dash: floors 90 → 95 in about 2 min at full health; the program now pauses for the LLM's confirmation before a dash (the LLM only checks a screenshot and answers go; it does not operate the game). Neither a person nor the LLM operated the game during the dash. Video under Recordings &amp; results (live on Windows).
- **2026-11-25 05:42** **Stardew Valley**: Mines **floor 90** reached (Year 14, Summer 17), again by the program's own dash: floors 85 → 90 in about 58 s, every red lava-floor number read correctly, 78% health left on floor 90; neither a person nor the LLM operated the game. Video under Recordings &amp; results (live on Windows).
- **2026-11-25 01:11** **Stardew Valley**: Mines **floors 75, 80 and 85** reached, and **since floor 75 the program crafts the staircases and dashes down by itself**: it gathers the stone, crafts staircases in the mine entrance hall by finding the recipe picture, rides to the deepest stop next morning, and places a staircase first on every landing, reading the floor number as digits. Floors 75 (Year 12) and 80 (Year 13, Summer 27) were done with neither a person nor the LLM operating the game; for floor 85 (Year 14, Spring 9) 80 → 85 took about 77 s at full health, with one stop on floor 80 where the red number of the lava floors could not be read, until the LLM added that rule and the program went on. Videos under Recordings &amp; results (live on Windows).
- **2026-11-24 09:15** **Sekiro**: the same world is **past the Great Serpent**: after the stab, through the cave and up the castle wall by chained ropes **to the Ashina Castle Gate Fortress idol**, saved (automatic up to the gap behind the wall after the stab, then issued step by step by the LLM after looking at the screen). From the idol, a sprint through the soldiers' yard put the Wolf **on the roof over Gyoubu's battlefield** (1 of 4); the run to Gyoubu's field is now one command that works 5 of 6 times. The first fight with Gyoubu Oniwa was lost, and so were 7 measuring fights after it, with his vitality down 9% at most: winning needs deflecting each swing like a speedrunner, and a cue just before each swing is still missing. Every input on screen is the bot's. Videos under Recordings &amp; results (live on Windows).
- **2026-11-23 17:17** **Stardew Valley**: Mines **floor 70** reached (Year 11, Summer 16), with the Master Slingshot from the floor-70 chest. Floors 65 → 70 were done by the LLM placing staircases directly, with no damage taken; the bot gathered the stone itself, from 0 after floor 65 to 497 in 23 in-game days (meanwhile it learned to leave monster-infested floors at once, to stop bombing for the day when out of bombs, and to switch route maps when the season changes); the staircases were crafted by the LLM directly. This dash was recorded as it happened; video under Recordings &amp; results (live on Windows).
- **2026-11-23 16:35** **Sekiro**: **the Great Serpent's valley in one run, the serpent's eye stabbed**. Same world, from a save the bot itself made about 40 s before the grass; one scripted run of about 3 min: the grass, the shrine ledge, the cave, the jump onto the plateau, the crouched walk under the serpent, the wall-hug sidle along the narrow ledge, up to the palanquin, and the stab. Neither a person nor the LLM operated the game during the run; the first full success in 7 full attempts that day. The way on from the palanquin to the Ashina Castle idol is not done yet. Video under Recordings &amp; results (live on Windows).
- **2026-11-23 14:04** **Sekiro**: further into the Great Serpent's valley: from the shrine ledge to the purple Remnant in the cave mouth, through the cave, along the mound and **onto the grass plateau under the serpent**, crouched unseen in the tall grass. This stretch starts from a practice save; the last jump worked once with the steps issued one by one by the LLM, and seven automated tries missed it (in the fog the plateau cannot be seen from the cave mouth, and stopping to look gets you killed). Every input on screen is the bot's. Video under Recordings &amp; results (live on Windows).
- **2026-11-23 12:50** **Sekiro**: the same world heads on toward Gyoubu. From the Underbridge Valley idol, a chain of mid-air ropes **down into the Great Serpent's valley** (2 of 2); staying in the grass gets you killed by the serpent, so the bot now lands, sprints, jumps and ropes a marker in the air to **stand on the shrine ledge** (from a practice save, 1 of 4). In Tenzen Yamauchi's yard it also killed one soldier with a plunging deathblow from a pine (4 of 6), but lost every open fight after it; Tenzen himself was not touched. Every input on screen is the bot's; the steps were issued one by one by the LLM, with the game paused between them. Videos under Recordings &amp; results (live on Windows).
- **2026-11-23 10:54** **Stardew Valley**: Mines **floor 65** reached (Year 10, Winter 17). Floors 60 → 65 were all done by the LLM placing staircases directly, with no damage taken; the bot gathered the stone, the one stone short was mined by the LLM on floor 62, and the staircases were crafted by the LLM directly. The video, filmed afterwards, is the elevator straight to floor 65 (live on Windows).
- **2026-11-23 10:37** **Sekiro**: the same new-game world goes on: back at the Dilapidated Temple the **Gourd Seed goes to Emma** (Healing Gourd up to 2 uses), then through General Tenzen Yamauchi's yard (one death and resurrection on the way) and over the wooden bridge to the **Underbridge Valley idol**. Every input on screen is the bot's; these two stretches were issued step by step by the LLM, with the game paused between steps. Tenzen Yamauchi is not beaten yet. Both videos are under Recordings &amp; results (live on Windows).
- **2026-11-23 03:39** **Stardew Valley**: Mines **floor 60** reached (Year 10, Summer 9), with the Crystal Dagger from the floor-60 chest. The bot walked from the house to the Mines and took the elevator to floor 55 itself; its program exited on floor 55 over a small bug, and floors 55 → 60 were done by the LLM placing staircases directly, with no damage taken. The bot gathered the stone for the staircases itself (from 0 after floor 55 to 507); the staircases were crafted beforehand by the LLM directly. Video under Recordings &amp; results (floors 55 → 60 were not recorded; the second half, filmed afterwards, is the elevator straight to floor 60) (live on Windows).
- **2026-11-22 23:05** **Sekiro**: **from a new game to the Chained Ogre's defeat, in one game world**. From New Game on the title screen through the pit, Kuro's room, Yamauchi, the scripted fight with Genichiro, the Dilapidated Temple and the Gate Path idol, General Kawarada defeated, then on to the Stairway idol and the Ogre defeated on the second attempt. The legs were run by separate scripts over two days, each starting from a save the bot itself made (no prepared save after the new game), with deaths, resurrections and reloads with retries along the way; every action in the video is the bot's own, and neither a person nor the LLM operated the game. The whole-chain video (4x, about 20 min, a few legs re-recorded) is under Recordings &amp; results (live on Windows).
- **2026-11-22 15:29** **Stardew Valley**: Mines **floor 55** reached (Year 9, Summer 16). From the floor-50 elevator stop, floors 50 → 51 were the bot placing the staircase itself; floor 51 put it in a narrow ice corridor behind a blue ice rock it did not recognise, and it got stuck; floors 51 → 55 were done by the LLM directly, breaking the rock and placing staircases. The bot gathered the stone itself; the staircases were crafted beforehand by the LLM directly. Video under Recordings &amp; results (floors 51 → 55 were not recorded; the second half, filmed afterwards, is the elevator straight to floor 55) (live on Windows).
- **2026-11-22 09:00** **Stardew Valley**: Mines floors 45 and 50 reached (floor 45 on Year 8, Summer 14); the ice floors start at 41. Down on ladders from the floor-40 elevator stop; on floor 43 it was stopped by the LLM once over a wrong ladder count, then went on from floor 43 to floor 45. The bot gathered the stone itself; the ladders were crafted beforehand by the LLM directly. Then on Year 8, Winter 11 it reached **floor 50**: floors 45 → 46 were the bot's own run, and the next 4 floors were done by the LLM placing ladders directly with a one-off script. Videos of floors 43 to 45 and 45 to 50 under Recordings &amp; results (floors 47–50 were not recorded) (live on Windows).
- **2026-11-21 15:54** **Sekiro**: starting on **a whole game from a new save with no save loaded**. First stretch: from the title screen, New Game, skip the opening scenes, walk the corridor in the pit and wall-jump out of it, in one run of about 2 min. This run fell back once and needed a few extra rounds; from the pit floor 5 of 6 tries got out, from the title screen this is the only run so far. Video under Recordings &amp; results (live on Windows).
- **2026-11-21 12:10** **Stardew Valley**: Mines floor 40 reached (Year 7, Summer 18). Floors 35 to 40 took 5 ladders, none wasted. On floors 36 to 39 the floor-number box has a new colour; the bot could not read the floor and, as designed, stopped where it stood on floor 36; after that colour was added it went on from floor 36 in place, 4 floors in about 96 s to floor 40. So this was not one unbroken run; the bot gathered the stone itself, and the ladders were crafted beforehand by the LLM directly. Video of floors 36 to 40 under Recordings &amp; results (live on Windows).
- **2026-11-21 11:35** **Sekiro**: **the Chained Ogre defeated starting from the Stairway idol**. From the bot's own save at the Outskirts Wall – Stairway idol, over the roofs and the yard to the Ogre, cuts from the low eaves only while he stands under them, and twice down for a Deathblow when his posture breaks; Prayer Bead (about 43 min of game time). After the first Deathblow he grabbed the Wolf, who died once, came back with Resurrection and returned to the eaves by himself; the LLM edited the fight code while the run was going, but the program was not restarted and neither a person nor the LLM operated the game directly. Earlier tries did not get through, so it does not work every time yet. Video under Recordings &amp; results (live on Windows).
- **2026-11-21 08:28** **Stardew Valley**: Mines floor 35 reached (Year 7, Spring 12). Floors 31 and below are dark, and the floor number is harder to read: the run from floor 30 misread it on floor 33 and was stopped by the LLM, then went on from floor 33 down to floor 35 on ladders and unlocked the floor-35 elevator stop. So this was not one unbroken run, and the ladders were crafted beforehand by the LLM directly. Video of floors 33 to 35 under Recordings &amp; results (live on Windows).
- **2026-11-21 04:02** **Stardew Valley**: Mines floor 30 reached. Year 6, Fall 28, one unbroken run: it walked from the house to the Mines, took the elevator to floor 25 and went down 5 more floors on ladders in about 35 s at full health and energy, reaching floor 30 at 12:50 pm. The first two tries stopped on floor 28 (no room to place a ladder where it landed); the third went through. The ladders were crafted beforehand by the LLM directly. Video under Recordings &amp; results (live on Windows).
- **2026-11-20 16:13** **Sekiro**: from the Outskirts Wall – Gate Path idol to the **Outskirts Wall – Stairway idol**. From a save: dash to the gate, grapple onto the gatehouse and then the scaffold roof, then a dozen-odd grapples, jumps and wall climbs along the rocks and eaves to the idol, and rest, with no reload on the way. That day, 14 of 22 tries from the idol's save got through (about 64%). Video under Recordings &amp; results (live on Windows).
- **2026-11-20 11:20** **Stardew Valley**: Mines floor 25 reached. Year 5, Fall 4, one unbroken run: it walked from the house to the Mines, took the elevator to floor 20 and went down 5 more floors on ladders in about 35 s, each ladder placed first try, at full health, reaching floor 25 at 1:20 pm. The first try (Summer 12) stopped at floor 23, whose floor number is shown in green and was not recognised, so it turned back; fixed, and this time it went through. The ladders were crafted beforehand by the LLM directly. Video under Recordings &amp; results (live on Windows).
- **2026-11-20 05:14** **Stardew Valley**: Mines floor 20 reached. On Year 4, Fall 28 it went from the floor-10 elevator stop down to floor 15 on ladders (5 floors in about 55 s); on Year 5, Spring 11, in one unbroken run, it walked from the house to the Mines, took the elevator to floor 15 and went down 5 more floors on ladders in about 60 s at full health, reaching floor 20 at 1:40 pm. The ladders were crafted beforehand by the LLM directly, and the floor-20 chest was opened by the LLM directly. Video under Recordings &amp; results (live on Windows).
- **2026-11-18 23:07** **Stardew Valley**: Mines floor 10 reached. One unbroken run: it reads the TV fortune every morning and sleeps bad-luck days away; on a lucky day (Year 3, Fall 28) it walked to the Mines, took the elevator to floor 5 and fought down to floor 10 (arrived 11:40 pm, about 17 min). Video under Recordings &amp; results (live on Windows).
- **2026-11-18 22:33** **Minecraft**: found and fixed an environment fault: when MineRL's connection to the game times out it ends the episode and returns a randomly generated observation (noise pixels, random inventory counts), which our environment had taken as the real state and scored as a finish. That is where the 128-tick iron run came from. Such runs are now marked as lost and re-run by the referee. The 14 suspiciously fast finishes in the 100-world tests (wood 8, crafting table 4, wooden pickaxe 1, iron 1) were all re-run and all passed for real, so **the pass rates are unchanged**; the fastest times now come from the re-runs: crafting table 314 ticks, wooden pickaxe 398 ticks. No accepted referee result contained such a run.
- **2026-11-18 15:49** **Minecraft**: all 5 cleared milestones now show pass rates on 100 random worlds never used before: **wood 87%** (fastest 91 ticks), **crafting table 85%** (103), **wooden pickaxe 86%** (113), **stone pickaxe 77%** (1082, about 54 s), **iron ingot 77%** (981, about 49 s). Note: one iron run was recorded as done at 128 ticks, which cannot be its own smelting (one ingot takes 200 ticks), and a rerun in the same world did not reproduce it, cause unknown; it counts as recorded, but the fastest run shown excludes it.
- **2026-11-18 13:35** **Minecraft**: **iron ingot** done. Starting with a stone pickaxe, a crafting table, planks, sticks and bread: dig a sky-lit shaft down to find iron ore, mine it, craft a furnace and smelt the ingot with planks as fuel; done on all 5 unseen random worlds (2569 / 981 / 7133 / 1715 / 2259 ticks, slowest about 5 min 57 s). Recording under Recordings & Results. Diamond and the Nether are being worked on.
- **2026-11-18 13:10** **Minecraft**: clear recordings added: empty hands to wooden pickaxe (640 ticks, about 32 s) and to stone pickaxe (1260 ticks, about 63 s), both on unseen random worlds of the referee, real time. See Recordings & Results.
- **2026-11-18 09:30** **Sekiro**: **the Chained Ogre defeated in one uninterrupted run**. From a save: a stealth Deathblow takes the first life, a wall jump onto the white wall, about 20 min of cuts from the wall top, then down for the Deathblow when his posture breaks, and the Prayer Bead. No program was restarted and neither a person nor the LLM operated the game directly. The new recording replaces the two earlier clips (live on Windows).
- **2026-11-18 03:50** **Minecraft**: the **stone pickaxe** is done. From the spawn of a random world with an empty inventory: chop a tree, craft a table and a wooden pickaxe, dig down to stone and craft a stone pickaxe, on all 5 unseen random worlds (slowest 2813 ticks, about 2 min 21 s). The first 4 milestones (wood, crafting table, wooden pickaxe, stone pickaxe) are all done.
- **2026-11-18 01:20** **Minecraft**: the **wood, crafting table and wooden pickaxe** milestones are done. From the spawn of a random world with an empty inventory: find a tree, punch logs, craft planks and a table, then a wooden pickaxe, on all 5 unseen random worlds (slowest 1030 / 696 / 1102 ticks, about 52 / 35 / 55 s). The stone pickaxe is being attempted now.
- **2026-11-17 15:30** **Sekiro**: **the Chained Ogre is defeated**. A stealth Deathblow takes the first life, then about 35 min of cuts from a roof edge he cannot reach until his posture breaks, and a jump-down Deathblow; Prayer Bead. (These recordings were replaced by the uninterrupted run of 11-18.) The roof-fight program was restarted 4 times from the pause menu and its last rule came from a live hint, so this is not one uninterrupted run without help (live on Windows).
- **2026-11-17 15:00** The policy code for every level of **Super Mario Bros.** (32 levels) and **Celeste Classic** (31 rooms) is now public: open “Show the policy code for each level” under each game on the ladder. Each file starts with a bilingual header (pass rate, how it is run, the approach, the main parts).
- **2026-11-17 14:00** **Celeste Classic**: recording of all 31 rooms is up, from 100 m to the summit back to back, each room on a random variant never seen before (about 2 min 28 s), under Recordings & Results.
- **2026-11-17 13:30** **Celeste Classic: all 31 rooms cleared** (100 m to the summit, each room on 5 unseen random referee variants). The last ones were rooms 27, 30 and 31 (the summit). On 100 variants never used before the 31 rooms finish 3089 of 3100 (average 99.6%); 25 rooms at 100%, lowest room 18 (94%).
- **2026-11-17 11:40** **Celeste Classic** room 29 cleared (5/5 unseen referee variants), and room 28 is faster at 202 frames. **28 of 31** rooms so far; on 100 variants never used before they finish 2789 of 2800 (average 99.6%). Rooms 27, 30 and 31 are being attempted now.
- **2026-11-17 10:50** **Celeste Classic** rooms 23, 24, 25, 26 and 28 cleared (each on 5 unseen referee variants). **27 of 31** rooms so far; on 100 variants never used before the 27 rooms finish 2690 of 2700 (average 99.6%). Rooms 27, 29, 30 and 31 are being attempted now.
- **2026-11-17 09:10** **Celeste Classic** rooms 20, 21 and 22 cleared, each at 100% on 100 variants never used before. 22 of 31 rooms so far, average pass rate 99.6%. The Celeste row on the ladder now uses the same display as Mario: rooms with a finish plus the distribution of per-room pass rates. Rooms 23–31 are being attempted now.
- **2026-11-17 07:30** **Celeste Classic**: **rooms 9–19 all cleared** (each on 5 unseen random referee variants). 19 of 31 rooms so far; on 100 variants never used before the 19 rooms finish 1891 of 1900 (room 18 at 94%; 7, 11 and 12 at 99%; the rest 100%). The last rooms, 20–31, are being attempted now.
- **2026-11-17 04:30** **Celeste Classic** restarted on random variants (random start timing and random seed): **rooms 1–8 all cleared**, each on 5 unseen referee variants; tested again on 100 variants never used before, the 8 rooms finish 799 of 800 (room 7 at 99%, the rest 100%). Rooms 9–19 are being attempted now.
- **2026-11-17 01:30** **Super Mario Bros.** now shows a **large-scale pass rate**: each level's best policy is tested on **100 random variants never used before**, and the cell shows the pass rate (replacing the old “5/5 cleared”). Average over the 32 levels: **77%**; 10 levels at 100%, 15 at ≥90%; 8 below 50%, lowest 7-2 (23%) and 8-2 (27%).
- **2026-11-16 23:45** **Super Mario Bros.**: attempts wrap up here, final result **31 of 32 levels cleared**. 7-2 (underwater) finishes at best 3/5 variants in one submission; each of the 5 variants has been finished by some submission, but never all 5 by one, so by the rules it is not cleared.
- **2026-11-16 10:27** **Super Mario Bros. 7-3** cleared: 1279 frames (about 21.3 s), 5/5 unseen random variants. 31 of 32 levels cleared; only 7-2 (underwater) is left. The recording now shows this clear.
- **2026-11-16 03:40** **Super Mario Bros. 5-4** (castle) cleared: 3857 frames (about 64.3 s), 5/5 unseen random variants. **All of world 5 is done.** 30 of 32 levels cleared; only 7-2 and 7-3 left. The recording now shows this clear.
- **2026-11-15 22:55** **Super Mario Bros.**: this round of attempts is over. 8-3 cleared, so all of world 8 is done (29 of 32 levels); 5-4 and 7-3 are at 4/5, 7-2 at 2/5.
- **2026-11-15 13:29** **Super Mario Bros. 7-3** goes from 2/5 to 4/5 random variants finished (fastest 1240 frames); one variant left, attempts continue.
- **2026-11-15 13:17** **Super Mario Bros. 8-3** cleared: 1598 frames (about 26.6 s), 5/5 unseen random variants. **All of world 8 is done.** 29 of 32 levels cleared; left: 5-4, 7-2, 7-3. The recording now shows this clear.
- **2026-11-15 06:30** **Super Mario Bros.**: this round of attempts is over. 8-2 and 7-1 cleared (28 of 32 levels); 5-4 and 8-3 are up to 4/5, one variant short each; 7-2 and 7-3 stay at 2/5.
- **2026-11-15 02:37** **Super Mario Bros. 7-1** cleared: 1643 frames (about 27.4 s), 5/5 unseen random variants. 28 of 32 levels cleared; left: 5-4, 7-2, 7-3, 8-3. The recording now shows this clear.
- **2026-11-15 02:35** **Super Mario Bros. 5-4** now finishes 4/5 random variants (fastest 2149 frames). 5-4, 7-1 and 8-3, the levels under attack, are each one variant short now.
- **2026-11-15 01:42** **Super Mario Bros. 7-1** now finishes 4/5 random variants (fastest 1462 frames); one variant left, attempts continue.
- **2026-11-15 01:18** **Super Mario Bros. 8-3** now finishes 4/5 random variants (fastest 1548 frames); one variant left, attempts continue.
- **2026-11-15 00:43** **Super Mario Bros. 8-2** cleared: 1859 frames (about 31.0 s), 5/5 unseen random variants. 27 of 32 levels cleared; left: 5-4, 7-1, 7-2, 7-3, 8-3. The recording now shows this clear.
- **2026-11-14 22:17** **Super Mario Bros. 5-3** cleared: 1428 frames (about 23.8 s), 5/5 unseen random variants. 26 of 32 levels cleared; left: 5-4, 7-1, 7-2, 7-3, 8-2, 8-3. The recording now shows this clear.
- **2026-11-14 21:35** **Super Mario Bros. 8-4** (the final castle) cleared: 3793 frames (about 63.2 s), 5/5 unseen random variants, Bowser beaten. 25 of 32 levels cleared. The recording now shows this clear.
- **2026-11-14 20:30** **Super Mario Bros. 8-2** now finishes 3/5 random variants (fastest 1843 frames) and 8-4 stays at 4/5; both are still a few variants short, and attempts are paused for now. The recording now shows the new 8-2 run.
- **2026-11-14 18:30** **Super Mario Bros.**: recording of all 32 levels from 1-1 to 8-4 is up (for levels not yet cleared on every variant it shows a run that finished), plus one of the 16 levels of worlds 5-8, under Recordings & Results. Every one of the remaining 8 levels now finishes some random variants: 5-3 and 8-4 4/5; 5-4, 7-1 and 8-3 3/5; 7-2, 7-3 and 8-2 2/5, so all 32 levels finish at least one. 8-2 and 8-4 are being attempted now.
- **2026-11-12 17:27** **Sekiro**: **General Naomori Kawarada** defeated. From a Sculptor's Idol, unseen round behind him for a plunge Deathblow, then the fight until he falls. Recording under Recordings & results (live on Windows).
- **2026-11-12 04:25** **Super Mario Bros. 5-2** cleared: 1553 frames (about 25.9 s), 5/5 unseen random variants. 24 of 32 levels cleared.
- **2026-11-12 01:10** **Super Mario Bros. 6-4** cleared: 1377 frames (about 23.0 s), 5/5 unseen random variants. World 6 complete. 23 of 32 levels cleared.
- **2026-11-11 17:15** **Super Mario Bros. 8-1** cleared: 3767 frames (about 62.8 s), 5/5 unseen random variants, the first level of world 8. 22 of 32 levels cleared.
- **2026-11-11 16:35** **Super Mario Bros. 6-3** cleared: 1664 frames (about 27.7 s), 5/5 unseen random variants. 21 of 32 levels cleared.
- **2026-11-11 13:24** **Super Mario Bros. 7-4** (the maze castle) cleared: 1228 frames (about 20.5 s), 5/5 unseen random variants; it takes the right path through every maze section without being looped back. 20 of 32 levels cleared.
- **2026-11-11 12:11** **Super Mario Bros. 5-1** cleared: 1492 frames (about 24.9 s), 5/5 unseen random variants, the first level of world 5. 19 of 32 levels cleared.
- **2026-11-11 10:32** **Super Mario Bros. 6-1 and 6-2** cleared: 1294 / 2362 frames (about 21.6 / 39.4 s), each 5/5 unseen random variants. Worlds 5–8 are under way; 18 of 32 levels are cleared.
- **2026-11-11 10:01** **Sekiro**: **prologue done**. From after Yamauchi's defeat: the guard killed, the Pellet, through Kuro's door, the escort, the fight with Genichiro Ashina (a scripted loss), then awake at the **Dilapidated Temple** with the Shinobi Prosthetic. Recording under Recordings & results (live on Windows).
- **2026-11-10 16:34** **Sekiro**: the first mini-boss, **Shigenori Yamauchi**, defeated. From Kuro's room (a save), across the yard, finished with two Deathblows. Recording under Recordings & results, and the cliff-to-tower stretch is done too, with a recording from the cliff all the way to Kuro's room (live on Windows).
- **2026-11-09 14:04** **Doom E1M1** cleared on Hurt Me Plenty: 556 frames (about 15.9 s), 5/5 unseen random variants, and all 40 further unseen variants. Ultra-Violence stays at 4/5 (18 of 40 further variants). The recording is updated under Recordings & results.
- **2026-11-09 13:11** **Stardew Valley**: one unbroken run from Mines floor 1 down to floor 6 (about 11 min 28 s, not an official score). Recording under Recordings & results (live on Windows).
- **2026-11-09 12:05** **Doom E1M1**: 4 of 5 unseen random variants now reach the exit (fastest 505 frames, about 14.4 s), up from 2. On 40 further unseen variants it finishes 18 (up from 7), so it is not stable yet.
- **2026-11-08 18:25** **Stardew Valley**: from a Spring 5 save it now walks to the Mines by itself, and scored attempts at floors 1→5 have started. None has reached floor 5 yet; the furthest got to floor 3, stopped by geode item dialogs and slimes (live on Windows).
- **2026-11-07 18:45** **Super Mario Bros. 3-4** (castle) cleared: 4418 frames (about 73.6 s), 5/5 unseen random variants. All 16 levels from 1-1 to 4-4 are cleared; the 16-level recording is updated under Recordings & Results.
- **2026-11-07 17:25** **Doom E1M1**: 2 of 5 unseen random variants now reach the exit (fastest 626 frames, about 17.9 s); the other 3 get 89% of the way, so it stays unstable. **Super Mario Bros. 3-4**: 4 of 5 variants, also one short. The recording is now the 626-frame run.
- **2026-11-07 15:42** **Doom E1M1** (Ultra-Violence, pistol start) reached the exit for the first time: 653 frames (about 18.7 s), but on only 1 of 5 unseen random variants, so it is marked unstable; the other 4 got 86%-93% of the way to the exit. Recording under Recordings & Results.
- **2026-11-07 01:00** **Super Mario Bros. 3-4** (castle) finished for the first time, but not yet stably: 2 of 5 unseen random variants (fastest 1524 frames), so it is marked unstable. A recording of all 16 levels from 1-1 to 4-4 back to back is under Recordings & Results.
- **2026-11-06 20:30** **Sekiro**: a recording of the Ashina Reservoir stretch from the wall to the crawl space, including hiding under the floor until a guard's alert drops, is now under Recordings & Results (live on Windows).
- **2026-11-06 18:05** **Super Mario Bros. 3-1** cleared: 2166 frames, 5/5. Only 3-4 is left in worlds 3 and 4.
- **2026-11-06 16:31** **Stardew Valley**: day 5 done by the bot alone with no intervention at all, from the house down to floor 3 of the Mines (out of energy). Recording under Recordings & results (live on Windows).
- **2026-11-06 16:00** **Stardew Valley**: one unbroken run from a new save: clears a path across the farm on day 1, and on day 5, after the parsnips, walks through the Backwoods into the Mines and reaches floor 1 (out of energy) (live on Windows).
- **2026-11-06 14:40** **Super Mario Bros. 4-2 and 4-4** (castle) cleared: 1885 / 1226 frames, both 5/5. 3-2, 3-3, 4-1 and 4-3 improved to 1188 / 991 / 1425 / 880 frames. Only 3-1 and 3-4 are left in worlds 3 and 4.
- **2026-11-06 13:00** **Super Mario Bros. 3-2, 3-3, 4-1 and 4-3** cleared: 1269 / 1244 / 1624 / 940 frames, all 5/5. Left in worlds 3 and 4: 3-1, 3-4, 4-2, 4-4.
- **2026-11-06 11:40** **Stardew Valley**: into the Mines; breaks rocks, finds ladders and goes down from floor 1 to 3 (live on Windows, exploration save).
- **2026-11-06 11:19** **Sekiro**: from the wall corner into the grass, waiting out the talking guards, on to the crawl space (live on Windows).
- **2026-11-06 11:10** **Super Mario Bros. 2-4** (castle) cleared: 1264 frames, 5/5 unseen variants. Worlds 1 and 2 are complete.
- **2026-11-06 10:00** **Super Mario Bros. 2-2** (underwater) cleared: 2720 frames, 5/5. 1-4 improved to 771 frames and 2-1 to 1389.
- **2026-11-06 08:28** **Super Mario Bros. 1-4, 2-1 and 2-3** cleared: 886 / 1760 / 1339 frames, all 5/5.
- **2026-11-06 07:41** **Stardew Valley**: from a new save to the first 5 parsnips on Spring 5 (live on Windows).
- **2026-11-06 00:23** **Super Mario Bros. 1-3** cleared: 1017 frames, 5/5; 1-2 improved to 1347 frames.
- **2026-11-05 23:16** **Sekiro**: past the opening pit, the Ashina Reservoir rock face and the wall corner (live on Windows).
- **2026-11-05 22:54** **Super Mario Bros. 1-2** first clear: 1545 frames, 5/5.
- **2026-11-05 09:30** **Super Mario Bros. 1-1**: first clear on random variants, 1485 frames, 5/5 (1482 by noon).
- **2026-11-04 21:12** **Celeste Classic** rooms 1–3 cleared: 334 / 145 / 229 frames (30 FPS).
- **2026-11-04** First batch: **Minecraft** gets wood (402 frames); **Lost Levels** 1-1 cleared (fixed seed, 1592 frames).

</details>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="ladder.en.dark.svg">
  <img alt="Recursive Self-Improvement for Game Speedrun · Ladder" src="ladder.en.svg">
</picture>

| Rung | Game | | Segments | Cleared |
|---|---|---|---|---|
| 05 | Sekiro: Shadows Die Twice | real time on Windows | 21 | 20 |
| 04 | Minecraft | survival | 12 | 8 (average pass rate 82%) |
| 03 | Stardew Valley | 1.6 · real time on Windows | 30 | 30 |
| 02 | Celeste Classic | PICO-8 | 31 | 31 (average pass rate 100%) |
| 01 | Super Mario Bros. | NES | 32 | 32 (average pass rate 77%) |

## Super Mario Bros. · Results (60 FPS)

| Level | Pass rate | Fastest frames | Seconds |
|---|---|---|---|
| 1-1 | 100% (100/100) | 1340 | 22.3 |
| 1-2 | 100% (100/100) | 1347 | 22.4 |
| 1-3 | 100% (100/100) | 1017 | 16.9 |
| 1-4 | 100% (100/100) | 769 | 12.8 |
| 2-1 | 100% (100/100) | 1389 | 23.1 |
| 2-2 | 40% (40/100) | 2265 | 37.8 |
| 2-3 | 82% (82/100) | 1268 | 21.1 |
| 2-4 | 87% (87/100) | 999 | 16.6 |
| 3-1 | 91% (91/100) | 2085 | 34.8 |
| 3-2 | 93% (93/100) | 1188 | 19.8 |
| 3-3 | 72% (72/100) | 991 | 16.5 |
| 3-4 | 45% (45/100) | 2416 | 40.3 |
| 4-1 | 100% (100/100) | 1419 | 23.6 |
| 4-2 | 100% (100/100) | 1885 | 31.4 |
| 4-3 | 100% (100/100) | 880 | 14.7 |
| 4-4 | 86% (86/100) | 1191 | 19.9 |
| 5-1 | 99% (99/100) | 1432 | 23.9 |
| 5-2 | 80% (80/100) | 1357 | 22.6 |
| 5-3 | 38% (38/100) | 1162 | 19.4 |
| 5-4 | 49% (49/100) | 2172 | 36.2 |
| 6-1 | 100% (100/100) | 1294 | 21.6 |
| 6-2 | 68% (68/100) | 2360 | 39.3 |
| 6-3 | 93% (93/100) | 1599 | 26.6 |
| 6-4 | 93% (93/100) | 1155 | 19.2 |
| 7-1 | 39% (39/100) | 1395 | 23.2 |
| 7-2 | 23% (23/100) | 2174 | 36.2 |
| 7-3 | 36% (36/100) | 1239 | 20.6 |
| 7-4 | 100% (100/100) | 1226 | 20.4 |
| 8-1 | 64% (64/100) | 3679 | 61.3 |
| 8-2 | 27% (27/100) | 1703 | 28.4 |
| 8-3 | 86% (86/100) | 1586 | 26.4 |
| 8-4 | 71% (71/100) | 3683 | 61.4 |

## Celeste Classic · Results (30 FPS)

| Room | Pass rate | Fastest frames | Seconds |
|---|---|---|---|
| 1 | 100% (100/100) | 95 | 3.17 |
| 2 | 100% (100/100) | 96 | 3.20 |
| 3 | 100% (100/100) | 130 | 4.33 |
| 4 | 100% (100/100) | 82 | 2.73 |
| 5 | 100% (100/100) | 72 | 2.40 |
| 6 | 100% (100/100) | 52 | 1.73 |
| 7 | 99% (99/100) | 132 | 4.40 |
| 8 | 100% (100/100) | 89 | 2.97 |
| 9 | 100% (100/100) | 87 | 2.90 |
| 10 | 100% (100/100) | 128 | 4.27 |
| 11 | 99% (99/100) | 91 | 3.03 |
| 12 | 99% (99/100) | 49 | 1.63 |
| 13 | 100% (100/100) | 102 | 3.40 |
| 14 | 100% (100/100) | 106 | 3.53 |
| 15 | 100% (100/100) | 71 | 2.37 |
| 16 | 100% (100/100) | 129 | 4.30 |
| 17 | 100% (100/100) | 97 | 3.23 |
| 18 | 94% (94/100) | 183 | 6.10 |
| 19 | 100% (100/100) | 65 | 2.17 |
| 20 | 100% (100/100) | 115 | 3.83 |
| 21 | 100% (100/100) | 62 | 2.07 |
| 22 | 100% (100/100) | 142 | 4.73 |
| 23 | 100% (100/100) | 54 | 1.80 |
| 24 | 99% (99/100) | 109 | 3.63 |
| 25 | 100% (100/100) | 103 | 3.43 |
| 26 | 100% (100/100) | 129 | 4.30 |
| 27 | 100% (100/100) | 215 | 7.17 |
| 28 | 99% (99/100) | 178 | 5.93 |
| 29 | 100% (100/100) | 77 | 2.57 |
| 30 | 100% (100/100) | 55 | 1.83 |
| 31 | 100% (100/100) | 32 | 1.07 |

## Minecraft · Results (20 ticks/s)

| Milestone | Pass rate | Fastest frames (tick) | Seconds |
|---|---|---|---|
| Wood | 87% (87/100) | 91 | 4.5 |
| Table | 85% (85/100) | 314 | 15.7 |
| W. pick | 86% (86/100) | 398 | 19.9 |
| S. pick | 77% (77/100) | 1082 | 54.1 |
| Iron | 77% (77/100) | 981 | 49.0 |

Rules: each Super Mario Bros. level and each Celeste Classic room is tested on 100 random variants never used before; the cell shows the pass rate (share of variants finished), and the fastest run's frames are kept too. Other games: the referee runs on 5 random variants never seen before; all must finish, and the slowest run is the score. Numbers are frames to finish; lower is better; levels not yet finished on every variant show the pass rate (e.g. 4/5).

Game logos from Wikimedia Commons (mostly public domain; Celeste logo © Maddy Makes Games, CC BY-SA 4.0: https://commons.wikimedia.org/wiki/File:Celeste_video_game_logo.png). Trademarks belong to their owners and are used only to identify the games. Stardew Valley logo © ConcernedApe, taken from the game's cover art. The ladder emblem is an original design.
