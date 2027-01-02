# A structure out of noise: predictions, committed before the measured run

> NOT PART OF THE MODEL. Exploratory. Script: `emerge_test.py`.

**The owner (2027-01-01):** "Enough noise and random chance would cause a structure like ours to emerge which holds then begins to shape the noise around it. Either that or randomly it would already be there many times over."

**What had been seen before this commit.** Trial runs with other random numbers, to choose the two settings (J = 2.9, Z = 0.0045). At most settings tried order came at once or not within 6000 rounds; the settings lie in the narrow range between. So the
test is whether the owner's story holds *there*, not that it holds for any noise. The large field was tried only at a setting not used here; shaping was not measured.

| mark | counts as a hit |
|---|---|
| **Chance makes one** | small field: emerges in at least 80% of 40 runs; median wait at least 3 times the median growing time; spread/mean of the wait above 0.5 |
| **It holds** | planted by hand: size 2 grows in at most 20%, size 10 in at least 80% (small ones are lost, large enough ones hold) |
| **It shapes the noise** | at least 80% of what noise puts beside a structure fits it (chance 20%) |
| **Many times over** | large field: median of at least 3 structures at takeover; small field: one in at least half of the runs |
| **Control** | when pieces do not care who is beside them: none in 8 |

**This side's expectation:** all hit; "it shapes the noise" close to its mark. That partners prefer to be neighbours is put in.

---

# Result (added after the run; predictions above unchanged, commit aac0b3c)

Output: `emerge_output.txt`; picture `emerge.png`. **Correction:** the first run (`emerge_output_first.txt`) reported the control as "emerged in 8 of 8". That was a bug: runs in which nothing took over were counted as emerged. Fixed and run again on
the same random numbers; only that line changed, to 0 of 8.

| mark | result | verdict |
|---|---|---|
| Chance makes one | 40 of 40; median wait 470 rounds (50 to 2600), growing 90; spread/mean 0.90 | **hit** |
| It holds | size 2: 3 of 40 grow; size 4: 1; size 6: 26; sizes 8 and 10: 40 of 40 | **hit** |
| It shapes the noise | 95% of what lands beside it fits (chance 20%), and lands there 9.8 times as often | **hit** |
| Many times over | large field: median 7 at takeover; small field: one structure in only 9 of 40 | **MISS** (the large-field half is met, the small-field half is not) |
| Control | 0 of 8 | **hit** |

Known physics (nucleation: how frost, crystals and raindrops begin). That partners prefer to be neighbours is put in, and the settings were searched for.

