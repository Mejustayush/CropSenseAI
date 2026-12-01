# CODS 2026 submission - decisions needed before 13 August (AoE)

Draft paper is written: `paper/cods2026/main.tex`, ACM `sigconf`, currently sized for the
Main Track archival limit (8 pages + 2 for references). It can be cut to the 4-page YRS
limit quickly if that is the choice.

All deadlines are **13 August 2026, AoE**. Submission is via OpenReview, one manuscript to
**one track only** - submitting the same work to two tracks is rejection without review.

---

## 1. Which track? (the main decision)

| | **Main Track - Archival** | **Young Researchers' Symposium** |
|---|---|---|
| Length | 8 pages + 2 refs | **4 pages max**, refs excluded |
| Published in ACM proceedings? | Yes | **Yes** - "eligible to be published", and we may withhold if we later want to send a fuller version elsewhere |
| Review | "rigorous... judged both for **novelty of the described approaches** and suitability for real-world applications" | Work-in-progress, completed work, or novel perspectives on existing literature |
| First author must be a student? | No | **Yes** - I qualify (B.Tech) |
| Travel grant | Partial, for students with accepted papers | Partial, for **all** students with accepted papers |
| Best paper award | Yes | Yes |
| Extras | - | Mentorship events; top-10 papers get an invite-only session with the keynote speakers |

**Question 1a: Main Track or YRS?**

My reading, for your judgement:

- The honest weakness for the **Main Track** is the word *novelty*. We do not propose a new
  method. LoRA, DoRA, IA3 and EWC are all established. Our contribution is an experimental
  design that makes an existing effect *identifiable* (the trainable-base-without-penalty
  arm), the finding that the Fisher penalty **changes sign with the shift regime**, and an
  operational rule. That is empirical and methodological novelty, and the CFP does invite
  "experimental research and benchmarking" and "Deployments and Lessons Learned" - but a
  reviewer could reasonably say there is no new approach.
- **YRS at 4 pages is now much more attractive than it first appeared.** It is publishable
  in the same proceedings, it carries the travel grant and mentorship, and the acceptance
  bar is explicitly friendlier to work-in-progress. The cost is that 4 pages cannot carry
  the full 9-cell decomposition and both datasets at the depth the 8-page version does.

**Question 1b: if Main Track, archival or non-archival?**
Non-archival is explicitly a "fast-track route to get feedback for preliminary ideas that
do not yet have the maturity to be submitted to the archival track", and accepted
non-archival papers are **presented but not published**. If we go Main Track, archival is
the only option worth taking - otherwise YRS dominates it, since YRS *is* published.

---

## 2. Disclosure of LLM assistance (must be settled, not optional)

The CFP requires a disclosure section if a language model played a significant role in
ideation or writing, and states that **failing to disclose is grounds for desk rejection
and disciplinary action against the authors**. The section goes in the appendix and does
not count toward the page limit.

I have drafted that section honestly (Appendix A of the draft). It states that an LLM was
used for drafting and editing the manuscript, assembling result tables from our own logs,
literature search and citation verification, and code review; and that the research
questions, experimental design, dataset and protocol choices, and interpretation are ours,
with every number produced by our code on our data.

**Question 2: please review the wording of Appendix A and confirm it is accurate and
sufficient before we submit.** I would rather over-disclose than risk the paper.

---

## 3. Things that could get the paper desk-rejected

**Question 3a: double-anonymity.** Required for **all tracks** this year. The draft has no
names, no affiliation, no acknowledgements, no funding source. Two things I need you to
confirm:
- Is it acceptable that we describe the **UP Rabi dataset as in-house**? Saying "our
  institution's ground-truth shapefile" is fine, but any wording that identifies the group
  is a desk-reject risk.
- We must refer to any of our own prior work **in the third person**, and must not cite or
  link extended versions. Is there any prior write-up of this work I should know about?

**Question 3b: author list is frozen at submission.** "No change in either the set of
authors or the ordering of authors will be permitted after a paper is submitted." Please
confirm the final list and order now. Currently: myself, then you and Prof. Mitra - please
confirm order.

**Question 3c: conflicts of interest** must be declared in OpenReview. Anyone at IIT
Kharagpur, co-authors from the last 36 months, and advisor relationships all count. I will
need your list of conflicts as well as mine.

**Question 3d: dual submission.** The archival track requires work not published, accepted,
or under review elsewhere. We prepared an AGU abstract on these results but **did not
submit it** (that deadline passed). I believe there is no conflict, but please confirm you
are content.

---

## 4. Scientific questions where your call changes the paper

**Question 4a: should we run the lambda sweep before submitting?**
This is our biggest exposure. Every Fisher result uses lambda = 1000, chosen once and never
tuned. Our headline is that the penalty is **negative under shift and positive without it**
- and a reviewer can fairly say that a sign flip at a single untuned constant is the
signature of a badly set regularisation strength, not a real regime effect. Our defence is
that the direction replicates across three adapter families and two datasets, which one bad
constant would not produce. A coarse sweep on one backbone is feasible in the time left.

**Question 4b: how much of the shift-diagnosis section should we claim?**
Following your suggestion, Section 4 now shows *how* we establish that shift exists: MLLS
showing it is covariate and not label shift, and the EDL uncertainty gap collapsing (and
inverting on one backbone). Those numbers are already measured. The third piece, a
label-free pre-flight score usable before any target label is spent, is implemented
(`24_shift_diagnostics.py`) but **has not been run yet**. Options: run it this week and
report it, or soften Section 4 to describe only what is already measured.

**Question 4c: is the Rabi framing right?**
The best Rabi result is 59.26% against a 56.82% majority floor - only +2.4 points. The
paper therefore quotes the **22-point loss** caused by adaptation rather than any Rabi
accuracy, since the loss is a large effect and does not depend on the floor. Are you
comfortable with that framing?

**Question 4d: reproducibility.** The CFP says "the reproducibility factor will play an
important role in the assessment of each submission" and encourages releasing code and
data during review. DACIA5 is public (Zenodo); the UP Rabi data is ours. Do we release the
code, and can we release any part of the Rabi data or a simulated equivalent?

---

## 5. Practical

**Question 5a:** who creates the OpenReview submission and acts as contact author?

**Question 5b:** the conference is 13-16 December at DA-IICT Gandhinagar, and at least one
author of an accepted paper **must register and present in person**. Is that feasible, and
is there funding beyond the partial student travel grant?

**Question 5c:** ACM is covering the article processing charges for all papers, so
publication is open access at no cost to us. No action needed, noted for completeness.

---

## My recommendation, for what it is worth

Submit to **YRS**, at 4 pages. It is published in the same proceedings, it carries the
travel grant and the mentorship track, the first-author student requirement fits me exactly,
and the review bar is better matched to a contribution that is empirical rather than a new
method. The 8-page Main Track version we have drafted then becomes the basis for a fuller
paper later, which the YRS rules explicitly allow us to preserve by withholding the short
version from publication.

If you judge the capacity-versus-risk result strong enough to stand as a novel contribution,
the Main Track archival draft is already written and I will polish it instead.
