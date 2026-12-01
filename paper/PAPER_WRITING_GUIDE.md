# Paper Writing Guide

Standing rules for every paper written in this project. Sourced from supervisor
review of the CODS 2026 manuscript (Priyanka Mam, AI Dept, IIT Kharagpur) and from
reading published work in the target style. **Read this file before writing or
editing any paper section.** Append every new instruction as it arrives; do not
paraphrase an instruction away.

Last updated: 16 August 2026.

---

## 1. Voice and person

| Rule | Source | Example |
|---|---|---|
| **Strict third person.** No `we`, `our`, `us` anywhere. | 16 Aug | `We benchmark` becomes `This paper benchmarks` |
| **Active voice.** Third person does not mean passive. Give every sentence a concrete subject. | 16 Aug | not `it was grouped by centroid`, but `Grouping is by field centroid` |
| Acceptable subjects | | `This paper`, `The experiments`, `Section 4`, `The dataset`, `The harness`, the method's own name |

The two rules pull against each other and both must hold. `X was measured` satisfies
third person but fails active voice. `This paper measures X` satisfies both.

## 2. Citations

- **Bare numeric only.** `\cite{key}` attached to the claim. **Never** `Author et
  al.~\cite{key}`, because author names consume column space. *(Decision of 16 Aug,
  which reverses an earlier decision to use narrative citations. If this reverses
  again, record the date.)*
- Rebuild the sentence so its subject is the **finding or the method**, not the
  authors. Dropping a name from `Shang et al. show X` leaves a dangling verb.
- A **method name** is not an author citation. `LoRA adds a low-rank
  correction~\cite{hu2022lora}` is correct and preferred, because the name is how a
  reader identifies the method.
- One style throughout. Mixed styles were an explicit complaint.

```
WRONG   Shang et al.~\cite{shang2026benchmark} assign each split to a separate US
        state and find every model degrades sharply.
RIGHT   Assigning each evaluation split to a separate US state makes every model
        tested degrade sharply~\cite{shang2026benchmark}.
```

## 3. Structure of Introduction and Related Work

Fixed order, both sections:

1. Basic overview of the problem being solved.
2. How the problem has been solved in existing literature, **with citations**, and
   introducing every new term at first use.
3. Where the gap lies. State it explicitly, in its own short paragraph.
4. How this work addresses it, **in bullet points**, one contribution per bullet.
   Each bullet says what the contribution is *and* how it differs from existing work.
5. One or two lines pointing at the remaining sections.

Do not open the Introduction with a single country or dataset when the study uses
more than one. Motivation may name a country; the framing must not.

## 4. Claims

- **Every claim is either backed by a number in this paper or by a citation.** No
  third option.
- No overclaiming. Check any sentence containing `only`, `sole`, `never`, `always`,
  `entirely`, `the first`, `proves`, `settles`, `guarantees`.
- **Check claims against the paper's own tables before submitting.** A caught example:
  the abstract said the anchor was *"the only source of gain"* under a skewed prior,
  while Table 2 showed capacity at $+2.08$ and $+0.44$ for two of three families. The
  claim held for one family only.
- Never contradict an earlier statement. Re-read whole sections for consistency, not
  single sentences.

## 5. Limitations

- **One or two sentences maximum** wherever a limitation is raised mid-text.
- The substantive discussion of limitations belongs at the **end** of the paper.
- Do not stack qualifications. A six-sentence caveat in Related Work was cut to two.

## 6. Language

The single largest source of review comments. Target register is that of a published
applied-ML paper, for example the work of the AI Department at IIT Kharagpur, which
uses short declarative sentences, one idea each, and plain vocabulary.

| Do | Do not |
|---|---|
| One idea per sentence | Five clauses in one sentence |
| Plain words | Literary or ornamental vocabulary |
| Name the thing | Refer back with `that`, `this`, `it` when the referent is two lines up |
| Define a term at first use | Assume the reader infers arithmetic or structure |

Banned or flagged constructions, all from actual review comments:

- **No mid-sentence colons.** Colons are permitted only to introduce a list or a
  displayed equation.
- **No spaced double dashes (` -- `).** Rewrite as ordinary punctuation. `--` is fine
  inside a number range and as a table's not-applicable marker.
- **No em dashes.** Use hyphens.
- **No vague nouns doing real work.** `the same code` and `a Romanian multi-year set`
  both drew the question *"what does this stand for?"* Say `the same adapter
  configuration, trained with the same hyperparameters` and `the DACIA5 dataset`.
- **Sentences over 40 words are suspect.** Mean sentence length should sit near 23
  words.
- Avoid `that` where it can be deleted without loss.

## 7. Flow

The complaint `it's improved but still flow is missing` is about ordering, not
grammar. Each paragraph should have one job, and the reader should be able to state
what the previous paragraph established before starting the next.

- A paragraph that both introduces a method and qualifies it is doing two jobs.
- A forward reference (`Section 6 measures this`) is preferable to a mid-paragraph
  digression.
- Absolute numbers quoted across incomparable settings need one sentence saying they
  are not comparable, placed immediately, not later.

## 8. Checks to run before sending any version

Scripts live in the session scratchpad; reproduce them if lost.

```
first person count            must be 0
inline "et al." count         must be 0
\cite keys vs bib entries     must match, no unused, no missing
dangling \ref                 must be none
unbalanced environments       must be none
em dashes                     must be 0
table column counts           spec vs every row
sentence length               mean near 23, list every sentence over 40 words
page count                    body within limit, references excluded
```

## 9. Open instruction log

Append each new supervisor instruction here with its date, even if it is already
folded into the rules above. This is the audit trail.

- **16 Aug 2026.** Avoid overclaims or back them with literature. Third person. Active
  voice. Limitations one to two sentences, bulk at the end. Introduction and Related
  Work follow problem, literature, gap, bullets. One uniform citation style.
- **16 Aug 2026.** `What this code and set stands for?` Ambiguous nouns must be named.
- **16 Aug 2026.** `Read an already published paper thoroughly to be aware of writing
  style before writing your own.`
- **16 Aug 2026.** `Some of the lines are quite absurd. So much ambiguities and
  redundancies are there.` Applies to the whole manuscript, not to marked lines only.
- **16 Aug 2026.** Citation format decided as bare numeric `[5]`, not `Author et al.`,
  to save space. Reverses the earlier narrative-citation decision.
- **16 Aug 2026.** Do not open the Introduction on India when two datasets are used.
- **16 Aug 2026.** Abstract needs one line of societal motivation.
- **16 Aug 2026.** Contributions in bullet points, with a one to two line pointer to
  the other sections.
- **16 Aug 2026, marked PDF, Related Work.** Prefer `providing` over `emitting`. Define
  every abbreviation at first use, e.g. PEFT. Say what a named benchmark is, e.g. GLUE.
  Never leave `the two` or `both` without naming what they refer to. Open the
  differentiating paragraph with `To address these challenges, this work...` and give
  the reasons as bullet points. Move the limitation paragraph to the last paragraph of
  its section. Cite any claim about what prior work did or did not evaluate.

- **16 Aug 2026, marked PDF, Section 3.** Open a data section with a short introduction
  to each dataset, then cite the table and figure. Do not restate in the body what a
  figure already shows. Drop redundant table entries such as `(all distinct)`. A table
  comparing datasets should carry band and feature information. Explain any asymmetry
  in the table, e.g. why the two datasets use different numbers of foundation models.
  A question mark in the margin means the sentence is ambiguous, unsupported or
  unnecessary, so rephrase or delete it rather than defend it.

- **16 Aug 2026, marked PDF, Section 4.** Lead a section with what it establishes, then
  say why that matters; do not lead with the dependency. Table column headers must be
  words, not abbreviations invented for the table (`src`, `Corr.`). Name what a fold is
  a fold of. Cite the origin of any named statistical quantity, e.g. Jeffreys
  divergence. Do not write `the division of labour Section 7 sets out`; state the
  division, then point at the section.

- **16 Aug 2026, marked PDF, Section 5.** Cite a method the first time it is adopted,
  not only where it is described. Say *where* a component is attached, not just that it
  is attached. Every design choice needs either a citation or a stated intuition, and
  `why?` in the margin means neither is present. Enumerate a promised count explicitly
  with First and Second. Name any earlier work referred to, including one's own
  unpublished analysis. Define every symbol at first use, e.g. what $n$ counts. Long
  quotations from a cited paper are not needed where the term alone suffices.

- **16 Aug 2026, marked PDF, Sections 6 to 8.** No sentence anywhere begins with
  `Because`; recast as `X, so Y`. Never describe the paper's own earlier numbers as
  previously reported or superseded, since it invites doubt about the rest. Say what a
  count counts (`cells`, `eight`). Explain any averaging in the caption rather than
  asserting it. Do not name our own component after another paper's method (`L2-SP` is
  theirs; ours is a uniform anchor). A term that is already standard in the field needs
  no gloss, so do not explain `support set`, `probe` or `fold`.

- **16 Aug 2026, full line-by-line audit.** Rules derived from 35 findings. Never
  introduce a phenomenon by a name the reader has not been given (`the 2024 collapse`).
  Keep table row order identical across every table and the prose. State a fact once;
  if two consecutive paragraphs make the same point, one is redundant. Do not name a
  dataset before it is described. Do not put a quantitative claim in a heading without
  substantiating it in the text. Any forward dependency on a later section must be
  declared where it occurs. A term used once and never defined (`the aligned index`)
  is either defined or removed.

### Recurring defects to check for by name

These came up repeatedly across sections, so grep for them before sending.

| Defect | Test |
|---|---|
| Undefined abbreviation | every acronym expanded at first use |
| Unnamed benchmark or dataset | `GLUE`, `DACIA5`, `BreizhCrops` each get a clause saying what they are |
| Dangling `the two`, `both`, `these`, `it` | name the referent if it is more than one line back |
| Uncited claim about prior work | `evaluated mainly on`, `never measured`, `omit` all need a citation |
| Vague capacity language | say `capacity, that is, how far each can move the decision boundary`, not `how much they can express` |
