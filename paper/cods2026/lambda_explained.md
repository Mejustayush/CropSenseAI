# Complete Guide to λ (Lambda) in Your Paper

## 1. Where Does Lambda Come From?

Lambda (λ) originates from **Elastic Weight Consolidation (EWC)**, a technique introduced by Kirkpatrick et al. (2017) for continual learning. The core idea of EWC is:

> *When you learn a new task, don't forget the old one. Penalise the model for moving its weights away from where they were when it was good at the old task.*

Your paper takes this idea and applies it specifically to the **classification head** (a 2-layer MLP) that sits on top of frozen foundation model embeddings. The foundation models themselves are **never touched**.

---

## 2. The Equation — Line by Line

From your paper ([Equation 1, line 496–498](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L495-L498)):

```
ℒ = CE(y, f(x)) + (λ/2) Σᵢ Fᵢ (θᵢ − θ*ᵢ)²
```

Let's break this apart piece by piece:

### Part 1: `CE(y, f(x))` — The Normal Training Loss
- This is the **cross-entropy loss**, the standard loss for classification.
- `y` = the true label (e.g., "Wheat", "Mustard")
- `f(x)` = the model's prediction for input `x`
- This part says: *"Learn to classify the target data correctly."*

### Part 2: `(λ/2) Σᵢ Fᵢ (θᵢ − θ*ᵢ)²` — The Anchor Penalty
This is the **Fisher-anchored regularisation** term. Let's unpack each symbol:

| Symbol | What it is | Meaning |
|--------|-----------|---------|
| `θᵢ` | Current weight `i` of the head | Where the weight is **now** (during target training) |
| `θ*ᵢ` | Source-trained weight `i` | Where the weight **was** after training on the source dataset — the "anchor point" |
| `(θᵢ − θ*ᵢ)²` | Squared displacement | How far each weight has drifted from its source value |
| `Fᵢ` | Diagonal Fisher information for weight `i` | How **important** this weight was for the source task (estimated from the source data) |
| `λ` | Regularisation strength | A single scalar knob controlling **how strongly** the anchor pulls |
| `Σᵢ` | Sum over all head weights | The penalty applies to every weight in the head |
| `λ/2` | Coefficient (the 2 is conventional) | Standard convention matching the derivative of a squared term |

### In Plain English:
> *"Train on the target data (CE loss), but for each weight in the classification head, pull it back toward where it was on the source data. Pull harder on weights that were important for the source task (high Fᵢ) and pull with overall strength λ."*

---

## 3. What is Lambda, Specifically?

**λ is a hyperparameter** — a single number you set before training. It is **not learned** from data.

It plays the same role as the coefficient in weight decay or L2 regularisation. In fact, if you removed the Fisher terms (all `Fᵢ = 1`), the anchor term would literally be L2 regularisation toward `θ*` instead of toward zero.

### The Three Regimes of λ in Your Paper

Your paper treats λ as having three discrete values that define the **three experimental arms**:

| λ value | Treatment name | What happens |
|---------|---------------|--------------|
| **λ → ∞** | "Adapter only" | The head's base weights are **frozen** completely. Only the adapter (LoRA/DoRA/IA³) learns. The head cannot move at all — infinite pull back to source. |
| **λ = 0** | "Adapter + head" | The head's base weights are **fully free** to update. No anchor at all. The adapter and head both learn freely. |
| **λ = 1000** | "Adapter + anchored head" | The head's base weights **can move but are pulled back** toward their source values. This is the Fisher-anchored variant your paper introduces. |

> [!IMPORTANT]
> This is a beautiful design choice: the three experimental conditions are **not** three different methods — they are **three points on a single continuous axis** (the λ axis). This makes the comparison clean and interpretable as a "dose-response" curve.

---

## 4. Why λ = 1000 and Not Something Else?

From [lines 510–526](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L510-L526):

**λ = 1000 sounds huge, but the Fisher values are tiny.** Here's the key calculation the paper gives:

- Mean Fisher value on Rabi data: `F̄ = 2.8 × 10⁻³`
- Effective regularisation strength = `λ × F̄ / 2 = 1000 × 0.0028 / 2 ≈ 1.4`

So the **effective** penalty is ≈ 1.4, which is a moderate regulariser — comparable to a weight decay of 1.4.

### But the Fisher Is Not Uniform — That's the Point!

The Fisher is **strongly skewed**: its maximum is ~227× its mean. This means:

- **Most weights**: penalty ≈ 1.4 (moderate, can move somewhat)
- **The most important weights**: penalty ≈ 1.4 × 227 ≈ **318** (held extremely tightly)

> [!TIP]
> This is why Fisher weighting matters more than a simple uniform penalty. A uniform L2 penalty would hold all weights equally. The Fisher-weighted anchor holds **important** weights tightly and lets **unimportant** weights move freely. The paper flags that they didn't verify this by comparing against a uniform (isotropic) anchor — they list it as future work.

---

## 5. What is the Fisher Information (Fᵢ)?

### Intuition
The Fisher information for weight `θᵢ` measures: **"How much does the loss change if I wiggle this weight slightly?"**

- **High Fᵢ**: This weight is critical — small changes cause big loss changes on the source task. *Don't let it move.*
- **Low Fᵢ**: This weight doesn't matter much — changing it barely affects source performance. *Let it adapt freely.*

### How It's Computed (Diagonal Empirical Fisher)
```
Fᵢ = (1/N) Σₙ (∂ log p(yₙ | xₙ; θ) / ∂θᵢ)²
```

In practice:
1. Take the source-trained head weights θ*
2. Pass each source training example through
3. Compute the gradient of the log-likelihood with respect to each weight
4. Square those gradients and average over all source examples
5. You get one number per weight — that's your diagonal Fisher

### The Caveat Your Paper Honestly States
From [lines 219–225](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L219-L225): The **true** Fisher information is the curvature of the loss landscape (second derivative). The **empirical** Fisher (which is what's actually computed) doesn't exactly capture curvature — Künstner et al. (2019) showed this formally. Your paper acknowledges this and treats the Fisher as a "fixed, source-derived, per-parameter weighting" — a practical tool, not a theoretically exact second-order method.

---

## 6. The Big Finding: Lambda's Effect Flips Across Regimes

This is the core result. Here's how the three λ values perform in each regime:

### Regime 1: Strong Shift (DACIA5 temporal — different years)

| Treatment | Mean Accuracy | vs Probe |
|-----------|--------------|----------|
| λ → ∞ (adapter only) | 0.6856–0.7078 | +19.9 to +22.1 |
| **λ = 0 (adapter + free head)** | **0.7827–0.7960** | **+29.6 to +30.9** |
| λ = 1000 (adapter + anchored head) | 0.7700–0.7873 | +28.3 to +30.1 |

**Winner: λ = 0** (let everything move freely). The anchor is a **small cost** here because the source weights are stale — anchoring to wrong weights hurts.

### Regime 2: Mild Shift (DACIA5 spatial — different regions, same year)

| Treatment | Mean Accuracy | vs Probe |
|-----------|--------------|----------|
| λ → ∞ (adapter only) | 0.7232–0.7335 | +0.4 to +2.2 |
| λ = 0 (adapter + free head) | 0.7744–0.7867 | +5.5 to +6.7 |
| **λ = 1000 (adapter + anchored head)** | **0.7728–0.7906** | **+5.3 to +7.1** |

**Winner: λ = 1000** (anchored head). The source weights are still roughly right, so anchoring helps prevent overshooting.

### Regime 3: Skewed Prior (UP Rabi — 56.9% Wheat)

| Treatment | Mean Accuracy | vs Probe |
|-----------|--------------|----------|
| **λ → ∞ with IA³ (adapter only)** | **0.5976** | **+0.81** |
| λ = 0 (adapter + free head) | 0.3764–0.4001 | −18.9 to −21.3 |
| λ = 1000 (adapter + anchored head) | 0.3894–0.4970 | −9.2 to −20.0 |

**Winner: λ → ∞ with IA³** — meaning *don't adapt the head at all*, and use the weakest adapter. Adaptation **destroys** accuracy here because the few-shot support set has a balanced class distribution while the test set is 57% Wheat.

---

## 7. The Decomposition — Capacity vs. Anchor

From [Table 4](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L679-L707), your paper separates the total effect into two components:

```
capacity effect = (λ=0 result) − (λ→∞ result)
anchor effect   = (λ=1000 result) − (λ=0 result)
```

| Regime | Capacity Effect | Anchor Effect |
|--------|----------------|---------------|
| Strong shift | **+9 to +28 pts** ✅ | −1 to −2 pts ❌ |
| Mild shift | +4 to +5 pts | ≈ 0 (neutral) |
| Skewed prior | −20 pts ❌ | **+2 to +10 pts** ✅ |

> [!CAUTION]
> **The capacity and anchor effects trade places.** Under strong shift, capacity is the hero and the anchor is a drag. Under a skewed prior, capacity is catastrophic and the anchor is the only thing that helps. This is the paper's central finding.

---

## 8. How to Explain This to Anyone

### To Your Professor (2-minute version):
> "We have a classification head sitting on frozen foundation model embeddings. When we fine-tune with a few target labels, we test three strategies: freeze the head (only adapt via a lightweight adapter), let the head update freely, or let it update but pull it back toward its source-trained values using a Fisher-weighted penalty — that's our λ term. Lambda controls the strength of this pull. We found that which strategy wins depends on the regime: when the distribution shift is strong, letting the head move freely (+30.9 points) dominates. When the target class distribution is skewed, even touching the head destroys accuracy (−23.4 points), and the only safe option is the lowest-capacity adapter with the head frozen. The anchor sits in between — it's damage limitation, not improvement."

### To a Reviewer (1-minute version):
> "Lambda parameterises the regularisation strength of a diagonal-Fisher penalty on the classification head's base weights (Eq. 1). The three experimental arms are λ→∞ (head frozen), λ=0 (head free), and λ=1000 (head anchored) — three points on one axis, enabling a clean capacity-vs-anchor decomposition (Table 4). The key finding is that these two effects have opposite signs across our two regimes."

### To a Friend (30-second version):
> "Imagine you trained a model on Romania crops and now want to use it in India with only 20 labelled fields. Lambda controls how tightly the model remembers its Romania training. If the India data is very different (different year), you want λ=0 — forget Romania, learn fresh. If the India data is imbalanced (57% wheat), you want λ=∞ — don't change anything, because with so few labels you'll learn the wrong thing."

---

## 9. Key Quotes from the Paper to Cite

On what λ is ([line 510–511](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L510-L511)):
> *"λ is a hyperparameter setting the strength of the anchor — the same role the coefficient plays in weight decay — and is not learned."*

On the three treatments being one axis ([lines 505–508](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L505-L508)):
> *"Holding the weights is the λ→∞ limit and updating them freely is λ=0, so the three treatments are three points on a single regularisation axis and the comparison between them reads as a dose-response."*

On the effective strength ([lines 516–518](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L516-L518)):
> *"That figure sounds large in isolation and is not, because the Fisher entries are small... the effective coefficient λF̄/2 is approximately 1.4, a moderate regulariser."*

On the sign flip ([lines 736–738](file:///c:/Desktop/ui_crop_clf/paper/cods2026/main.tex#L736-L738)):
> *"Fisher anchoring is damage limitation rather than improvement — most valuable exactly where adaptation is least warranted, mildly harmful where it is most warranted."*
