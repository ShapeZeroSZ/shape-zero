# The √2 for each doubling: a proof

> **NOT PART OF THE MODEL.** Exploratory. **Known before:** Biss, Christensen, Dugger and Isaksen, *Eigentheory of Cayley-Dickson algebras* (arXiv 0905.2987, 2009): Corollary 4.8 gives the bound, by the same argument as Part 1, and
> Remark 4.9 with Theorem 8.3 that it is reached. The prediction was the owner's, made before it was measured and, as far as this side knows, without knowing of that paper. Part 2 was worked out here (2027-01-01) before the paper was read.
> Steps checked by machine: `root_two_proof.py`.

**Statement.** At 2^k parts, k ≥ 3, the largest possible |xy| for x and y of size 1 is exactly (√2)^(k−3). So each doubling past 8 multiplies it by √2, for ever.

**The rule.** (p + qℓ)(r + sℓ) = (pr − s\*q) + (sp + qr\*)ℓ. Write C for the largest stretch before a doubling. At 8 parts C = 1, since there |xy| = |x||y|.

## Part 1. It can never exceed √2 per doubling

Take x = p + qℓ and y = r + sℓ of size 1. Write |p| = cos u, |q| = sin u, |r| = cos v, |s| = sin v. Turning a part into its mirror does not change its size, so

    |pr − s*q| ≤ C (cos u cos v + sin u sin v) = C cos(u − v)
    |sp + qr*| ≤ C (cos u sin v + sin u cos v) = C sin(u + v)

Therefore |xy|² ≤ C² [cos²(u − v) + sin²(u + v)] ≤ 2C². Equality needs u = v = 45°: **the equal split.**

## Part 2. It always reaches it

Look for four elements a, b, c, d, all of one size, with no plain part (so x\* = −x), with a⊥c, d⊥b, d⊥a, c⊥b (so those pairs change sign when swapped), and

    ac = db = P,        da = cb = Q,        P and Q both stretched by the full C.          (★)

**Start, 8 parts.** Three keys a, b, c not in one three, and d = −(ac)b. Then (★) holds with C = 1. At 4 parts there is no such d without a plain part, which is why it does not begin sooner.

**Step.** Put A = a + bℓ, B = b − aℓ, C′ = c + dℓ, D = d − cℓ, each √2 larger than before. They have no plain part and the same right angles. By the rule and (★):

    A C′ = (ac + db) + (da − bc)ℓ = 2P + 2Qℓ          D B = (db + ac) + (da + cb)ℓ = 2P + 2Qℓ
    D A  = (da + cb) + (bd + ca)ℓ = 2Q − 2Pℓ          C′B = (cb + da) + (−ac − db)ℓ = 2Q − 2Pℓ

using bc = −cb, bd = −db and ca = −ac from the right angles.

So (★) holds again with P′ = 2P + 2Qℓ and Q′ = 2Q − 2Pℓ. Since |P| = |Q|, |P′| = |Q′| = 2√2 |P|, while the product of the sizes of the two factors grew only by 2. **The stretch grew by exactly √2**, and the four new elements are ready for the next doubling. ∎

## What it means for the construction

- The owner's "square root of 2 applied over and over" is a theorem, not a pattern that happened to hold to 128 parts.
- It comes from the equal split, and it starts at 8 because three independent keys are needed before grouping matters.
- It says nothing about the world by itself.
