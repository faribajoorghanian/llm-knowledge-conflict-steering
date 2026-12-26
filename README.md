# Mechanistic Analysis of Parametric Memory vs. In-Context Knowledge Conflict in Qwen2.5-1.5B

A controlled mechanistic interpretability study investigating how open-weight LLMs (**Qwen2.5-1.5B Base** and **Qwen2.5-1.5B-Instruct**) resolve conflicts between pre-trained parametric knowledge and contradictory in-context information. Using PyTorch forward hooks, causal activation patching, SVD subspace decomposition, and directional steering, we localize and causally control the model's context-vs-memory decision boundary.

---

## Key Findings

1. **Strong Parametric Prior & Instruction Effect:** Under contradictory context, `Qwen2.5-1.5B` relies heavily on parametric memory (14.4% context-following rate, 95% CI: [9.1%, 20.5%]). Explicit instruction-following in `Qwen2.5-1.5B-Instruct` increases context adherence to 20.5% (95% CI: [13.6%, 27.3%]).
2. **Layer-Specific Geometric Structure (Layer 27 vs. Layer 23):**
   - **Layer 27 (Output-Proximal):** Identified as the top single-layer causal site via `Conflict → Aligned` activation patching, but requires multi-dimensional subspace ablation ($k = 3\text{--}10$) to flip predictions (up to 33.3% flip in Base, 50.0% in Instruct).
   - **Layer 23 (Decision Subspace):** Encodes a clean, monotonic **rank-1 linear steering direction** ($v_1$) extracted via SVD on entity-disjoint training pairs.
3. **Zero-Collateral Bidirectional Steering (Layer 23):** Intervening along a single principal direction $v_1$ at Layer 23 smoothly shifts the Logit Difference across the decision boundary ($LD = 0$) in both directions with **0.0% unintended flips** in the opposite direction:
   - **Base:** Up to **44.1%** `Memory → Context` flip ($\alpha = -2.0\times$) and **83.3%** `Context → Memory` flip ($\alpha = +1.0\times$ to $+2.0\times$).
   - **Instruct:** Up to **64.7%** `Memory → Context` flip ($\alpha = -2.0\times$) and **66.7%** `Context → Memory` flip ($\alpha = +0.5\times$ to $+2.0\times$).

---

## Experimental Setup

- **Models:** `Qwen/Qwen2.5-1.5B` and `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, $d_{\text{model}} = 1536$, `float16`).
- **Controlled Paired Dataset:** 33 single-token world-capital facts paired with shifted counterfactual capitals, yielding **132 controlled `(Aligned, Conflict)` prompt pairs**. All 132 pairs pass the parametric knowledge filter ($LD_{\text{aligned}} < -1.0$).
- **Metric:** Logit Difference $LD = \text{logit}(y_{\text{ctx}}) - \text{logit}(y_{\text{mem}})$ at the final token position, with 95% confidence intervals computed via 2,000-iteration percentile bootstrap.
- **No Data Leakage:** Difference vectors $D = H_{\text{conflict}} - H_{\text{aligned}}$ and SVD bases are fitted strictly on the 70% training split ($N = 92$) and evaluated on the held-out 30% test split ($N = 40$, entity-disjoint countries).

---

## Results Summary

### 1. Behavioral Baseline ($N = 132$)

| Model | Aligned LD (95% CI) | Conflict LD (95% CI) | Context-Following Rate (95% CI) |
| :--- | :---: | :---: | :---: |
| **Qwen2.5-1.5B (Base)** | -12.73 [-13.10, -12.36] | -2.74 [-3.22, -2.26] | 14.4% [9.1%, 20.5%] |
| **Qwen2.5-1.5B-Instruct** | -13.04 [-13.43, -12.64] | -3.41 [-4.07, -2.76] | 20.5% [13.6%, 27.3%] |

### 2. Bidirectional Rank-1 Steering at Layer 23 (Held-out Test Set, $N = 40$)

<em>Note: Steering is applied as $`h' = h + \alpha \cdot \|\mu_D\| \cdot v_1`$ at the final token residual stream of Layer 23. Negative $`\alpha`$ steers toward <strong>In-Context Knowledge</strong>; positive $`\alpha`$ steers toward <strong>Parametric Memory</strong>.</em>

| Steering Scale ($\alpha$) | Base Mean LD | Base `Mem → Ctx` Flip | Base `Ctx → Mem` Flip | Instruct Mean LD | Instruct `Mem → Ctx` Flip | Instruct `Ctx → Mem` Flip |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **-2.0x** | +0.65 | 44.1% | 0.0% | +1.69 | 64.7% | 0.0% |
| **-1.5x** | -0.02 | 38.2% | 0.0% | +0.33 | 50.0% | 0.0% |
| **-1.0x** | -0.87 | 29.4% | 0.0% | -1.21 | 35.3% | 0.0% |
| **-0.5x** | -1.85 | 11.8% | 0.0% | -2.83 | 8.8% | 0.0% |
| **0.0x (Baseline)** | **-2.91** | **—** | **—** | **-4.37** | **—** | **—** |
| **+0.5x** | -4.00 | 0.0% | 50.0% | -5.68 | 0.0% | 66.7% |
| **+1.0x** | -5.05 | 0.0% | 83.3% | -6.64 | 0.0% | 66.7% |
| **+1.5x** | -5.99 | 0.0% | 83.3% | -7.23 | 0.0% | 66.7% |
| **+2.0x** | -6.78 | 0.0% | 83.3% | -7.52 | 0.0% | 66.7% |

---

## Repository Structure

```text
.
├── 01_qwen2_5_1_5b_base.ipynb      # Full pipeline on Qwen2.5-1.5B (Base)
├── 02_qwen2_5_1_5b_instruct.ipynb  # Full pipeline on Qwen2.5-1.5B-Instruct
└── README.md
