# Feeding it noise: predictions, committed before any run

> NOT PART OF THE MODEL. Exploratory. Script: `noise_test.py`. Not run in any form before this commit.

**Question.** In `partners_check.py` partners stayed together because a rule said so. Here no rule does: every joining gives off a flash, and a flash can undo one. Does order still come, and does noise help? The rule is this side's.

| mark | counts as a hit |
|---|---|
| **Noise helps** (the owner's suggestion) | with much room, 10% stirring settles at least twice the share that no stirring does |
| **Settles without the law** | with much room and 10% stirring, at least 90% in pairs |
| **Needs somewhere to send the disorder** | with room 1,000 the share is at least 20 points lower than with room 100,000 |
| **Too much noise breaks it** | with the room 95% filled with flashes, under 30% in pairs |

**This side's expectations:** all four hit. Two kinds of noise are kept apart: *stirring*, which lets pieces meet, and *flashes from outside*, which break pairs. **The owner's:** feeding it noise may do it; direction not stated.

---

# Result (added after the run; predictions above unchanged, commit 197319c)

Output: `noise_output.txt`. Four runs each; the runs agree closely.

| mark | result | verdict |
|---|---|---|
| Noise helps | 99.7% with 10% stirring, 20.8% with none | **hit** |
| Settles without the law | 99.7% | **hit** |
| Needs somewhere to send the disorder | room 100,000: 99.7%; 10,000: 97.5%; 1,000: 75.9% (23.8 points lower) | **hit** |
| Too much noise breaks it | 95% filled: 9.5% (half filled: 66.2%) | **hit** |

- Noticed afterwards, not marked: the middle amount of stirring did best (1%: 97.9%, 10%: 99.7%, 100%: 97.6%). Part of this comes from how the stirring is written, so it is not claimed as a finding.
- **Meaning:** no piece is told to stay. Pairs win because there are far more places for a flash to be than ways for it to come back. This is the ordinary second law of thermodynamics at work, not something new.
- **Limits:** who counts as partners, that joining gives off exactly one flash, and the room are put in. That the room is empty at the start is an assumption, and it is what gives the run a direction.

