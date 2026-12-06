# Tender Risk Calculator — plain-language explanation

*A Hybrid Statistical-Machine Learning Framework Based on Multiple Benford's Law for Anomaly
Detection in Government Procurement Data: Evidence from India*

## What the tool does

It takes a government tender (or a whole file of them) and produces a **risk score from 0 to
100**, saying how statistically unusual that tender looks next to a large set of past tenders.
It is a **screening aid for a human auditor**, not a fraud detector — nothing in this project
decides that a tender is fraudulent, because there is no confirmed-fraud data to learn that
from.

## The three ideas it combines

**1. Value bands (HDBSCAN clustering).** Past tenders cluster into a small number of typical
value ranges — most of our Assam data sits around ₹70 lakh to ₹1 crore, with a smaller, higher
band around ₹7-14 crore. A tender that doesn't belong to any of these dense bands, or that sits
at an extreme edge of its own band, is unusual by *size*.

**2. Isolation Forest.** This looks at a tender's full profile at once — its value, category,
buyer, how many tenderers bid, whether the value is suspiciously round, how rare its leading
digits are. It works by asking "how few yes/no questions does it take to separate this tender
from everything else?" Tenders that get isolated quickly are flagged.

**3. Autoencoder.** This is a small neural network trained only on normal-looking tenders. It
learns to compress and then reconstruct a tender's profile. A tender that it reconstructs badly
is one that doesn't fit the patterns the network learned — another kind of "this doesn't look
like a typical tender" signal.

These three scores are each turned into a percentile against the baseline, then blended
(40% Isolation Forest, 40% autoencoder, 20% value-band density) into the single 0-100 risk
score. **Low** is below the 80th percentile, **Medium** is 80-95, **High** is above the 95th —
so, by construction, about one in twenty baseline tenders is High.

## Benford's Law — used separately, and only on files

Benford's Law says that in many naturally occurring collections of numbers, the first digit is
1 far more often than 9 (about 30% vs 5%), and this extends to the first two digits as well.
Genuine, unmanipulated tender values tend to follow this pattern; clumsy manipulation (copying
a figure, inflating by a clean multiplier, fabricating round numbers) tends to break it.

This is a test on a **distribution**, so it only makes sense on many values at once — which is
why the app does **not** run it in Single Tender mode, and only runs it when a file is
uploaded. The app runs the standard chi-square goodness-of-fit test for the first digit and the
first two digits, reports a conforms / does-not-conform verdict, and withholds a verdict if the
file is too small to trust (under about 100 rows for the first-digit test, 1,000 for the
first-two-digit test).

## Why no single tool was used alone

- Benford's Law alone only looks at digit patterns across a whole file — it cannot point at one
  suspicious tender, and it can be fooled by (or can itself flag) things that have nothing to
  do with fraud, like administrative rounding conventions.
- A clustering or outlier-detection model alone only looks at how a value compares statistically
  to others — it says nothing about digit patterns.

Combining them means a tender (or a file) that looks wrong from *either* angle gets surfaced,
and the reasons shown for each tender explain *which* angle triggered it.

## What the evaluation numbers mean (and don't mean)

Since the data has no confirmed-fraud labels, the `results/` folder evaluates the tool with a
**synthetic-injection study**: known manipulations (inflated values, fabricated round numbers,
digits that violate Benford's Law) are injected into held-out tenders, and the project measures
how often the tool's score catches them, compared to plain Benford's Law and to a clustered
version of it. This tells us how well the tool catches *those specific, synthetic
manipulations* — it is evidence the approach works as designed, not a measurement of real-world
fraud detection accuracy, which cannot be measured without real fraud labels.

One genuinely interesting result from this study, worth mentioning to a mentor directly: making
a tender's value larger by a random multiplier spread across a wide range of magnitudes (e.g.
2x to 10x) can make the file's digits look *more* Benford-like, not less — because that kind of
multiplication is a scale-invariant operation, and Benford's Law itself arises from
scale-invariance. Real tender data in this dataset already departs from strict Benford
conformity (administrative rounding, budget brackets), so plain Benford's Law actually gets
*worse* at catching this particular manipulation as more of a file is manipulated this way. The
full results document explains this and shows that the row-level risk score (which compares a
tender to its buyer and value-band peers, not just its digits) does not have this weakness.

## Honest limitations, for the paper and the mentor meeting

- No confirmed-fraud labels exist for this data, so no precision/recall against real fraud can
  be claimed — only against synthetic injections.
- Tender value here is the *estimated* value, not the awarded value, so some "unusual" results
  may reflect budgeting practice rather than anything about the award itself.
- The baseline is specific to Assam state tenders from two fiscal years; it would need
  refitting on a different state or a longer time span before being trusted there.
