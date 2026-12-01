# Full Pairwise Model Redundancy Analysis (Sorted by CKA)

This table summarizes the CKA (Centered Kernel Alignment) and SVCCA (Singular Vector Canonical Correlation Analysis) scores across the foundation models. 

**Key:**
- ⚠️ = SVCCA suggests more shared structure than CKA implies (high SVCCA despite low CKA).
- ℹ️ = Prithvi's special status: completely orthogonal linear subspaces (SVCCA ~0.02) despite some structural similarity.

| Model Pair | CKA Score | SVCCA | Recommendation & Discordance Flag |
| :--- | :---: | :---: | :--- |
| **Prithvi vs CROMA** | 0.6739 | 0.022 | EARLY FUSION / MoE <br> ℹ️ *Different linear subspaces despite similar geometry* |
| **CROMA vs AgriFM** | 0.5452 | 0.728 | EARLY FUSION / MoE |
| **GSE vs Tessera** | 0.5148 | 0.822 | EARLY FUSION / MoE |
| **CROMA vs UniverSat** | 0.4898 | 0.682 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **Prithvi vs UniverSat** | 0.4006 | 0.020 | STRONG FUSION candidate |
| **DOFA vs UniverSat** | 0.3927 | 0.804 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **Prithvi vs DOFA** | 0.3727 | 0.023 | STRONG FUSION candidate |
| **AgriFM vs UniverSat** | 0.3144 | 0.722 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **DOFA vs CROMA** | 0.3138 | 0.667 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **Prithvi vs AgriFM** | 0.2581 | 0.057 | STRONG FUSION candidate |
| **Prithvi vs TerraMind** | 0.2488 | 0.026 | STRONG FUSION candidate |
| **DOFA vs TerraMind** | 0.1800 | 0.694 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **CROMA vs TerraMind** | 0.1539 | 0.495 | STRONG FUSION candidate |
| **CROMA vs Tessera** | 0.1481 | 0.443 | STRONG FUSION candidate |
| **Prithvi vs Tessera** | 0.1439 | 0.013 | STRONG FUSION candidate |
| **TerraMind vs UniverSat**| 0.1418 | 0.507 | STRONG FUSION candidate |
| **CROMA vs TerraFM** | 0.1127 | 0.442 | STRONG FUSION candidate |
| **DOFA vs Tessera** | 0.1114 | 0.582 | STRONG FUSION candidate |
| **Prithvi vs TerraFM** | 0.0958 | 0.020 | STRONG FUSION candidate |
| **Tessera vs UniverSat** | 0.0933 | 0.371 | STRONG FUSION candidate |
| **TerraFM vs UniverSat** | 0.0900 | 0.584 | STRONG FUSION candidate |
| **Prithvi vs GSE** | 0.0865 | 0.011 | STRONG FUSION candidate |
| **CROMA vs GSE** | 0.0858 | 0.475 | STRONG FUSION candidate |
| **DOFA vs GSE** | 0.0696 | 0.601 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **DOFA vs TerraFM** | 0.0615 | 0.351 | STRONG FUSION candidate |
| **TerraMind vs Tessera** | 0.0539 | 0.309 | STRONG FUSION candidate |
| **GSE vs UniverSat** | 0.0514 | 0.276 | STRONG FUSION candidate |
| **AgriFM vs Tessera** | 0.0478 | 0.428 | STRONG FUSION candidate |
| **TerraMind vs GSE** | 0.0421 | 0.254 | STRONG FUSION candidate |
| **TerraFM vs Tessera** | 0.0384 | 0.415 | STRONG FUSION candidate |
| **DOFA vs AgriFM** | 0.0295 | 0.702 | STRONG FUSION candidate <br> ⚠️ *SVCCA > CKA* |
| **AgriFM vs TerraMind** | 0.0214 | 0.581 | STRONG FUSION candidate |
| **TerraFM vs GSE** | 0.0208 | 0.424 | STRONG FUSION candidate |
| **AgriFM vs GSE** | 0.0204 | 0.369 | STRONG FUSION candidate |
| **AgriFM vs TerraFM** | 0.0199 | 0.520 | STRONG FUSION candidate |
| **TerraMind vs TerraFM** | 0.0148 | 0.497 | STRONG FUSION candidate |

---

## Key Findings & Verdict

### 1. Verdict: NO PRUNING REQUIRED (Pass)
Not a single pair exceeded the strict CKA > 0.70 redundancy threshold. The most correlated pair is **Prithvi + CROMA at 0.6739**, which is just under the cutoff. This means every model in our 9-model roster is providing at least some orthogonal representation of the global dataset variance.

### 2. The Standout Finding: Prithvi is Uniquely Orthogonal
Prithvi’s SVCCA against every other model is near zero (**0.011 - 0.057**). No other model comes close to this level of isolation. Even when Prithvi shares overall geometric structure with a model (e.g., its highest CKA is 0.674 with CROMA), its SVCCA remains **0.022**.

* **Implication**: Whatever principal linear directions Prithvi uses to separate crops, it shares essentially none of them with the other 8 models. **Prithvi is the strongest, most confident "must-keep" candidate for fusion.**

### 3. CKA is Underselling Redundancy Among the Other 8 Models
A consistent and critical pattern emerged: SVCCA is running dramatically higher than CKA for almost every non-Prithvi pair.
* **Example**: DOFA vs AgriFM (CKA: 0.030, SVCCA: 0.702). CKA alone implies they are "totally unique," but SVCCA reveals they share a substantial aligned principal subspace.
* **Implication**: While these models distribute their overall variance differently (low CKA), a linear fusion head could still double-count their shared top components (high SVCCA). They are less "maximally complementary" than CKA alone suggests.

### 4. The Two Most Confident Redundancies (Where CKA & SVCCA Agree)
There are two pairs where both metrics strongly agree on redundancy:
1. **GSE vs Tessera** (CKA: 0.515, SVCCA: 0.822): Makes sense, as both are cloud-fetched/precomputed via the same temporal summary pipelines. *(Note: These are already flagged as dead/suspicious from DISC tests).*
2. **CROMA vs AgriFM** (CKA: 0.545, SVCCA: 0.728): The most consistent "correlated" pair among the patch-based ViT models. You likely don't need both at full weight in an ensemble.

### 5. TerraMind and TerraFM Remain Strong Fusion Candidates
Both models showed massive gains under DISC adaptation (alongside AgriFM). While they do share some SVCCA overlap with others, their pairwise relationship is exceptionally orthogonal (**TerraMind vs TerraFM: CKA: 0.0148, SVCCA: 0.497**). Because they learn fundamentally different features and both adapted incredibly well, fusing them is highly recommended.
