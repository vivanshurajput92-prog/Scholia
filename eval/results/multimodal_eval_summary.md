# Scholia — Benchmark Report (`multimodal_eval`)

## 1. Stage 1 — Retrieval Ablation (30 Answerable Questions)

| Mode | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 0.967 | 0.889 | 0.861 |
| `sparse` | 1.000 | 1.000 | 0.939 | 0.918 |
| `hybrid` | 1.000 | 0.967 | 0.900 | 0.851 |
| `hybrid+rerank` | 1.000 | 1.000 | 0.978 | 0.923 |
| `visual` | 1.000 | 1.000 | 0.939 | 0.933 |
| `dual-branch` | 1.000 | 1.000 | 0.956 | 0.876 |

### Retrieval (`dual-branch`) by Question Type

| Modality | N | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `text` | 12 | 1.000 | 1.000 | 0.889 | 0.732 |
| `table` | 8 | 1.000 | 1.000 | 1.000 | 0.938 |
| `figure` | 10 | 1.000 | 1.000 | 1.000 | 1.000 |

## 2. Stage 2 — End-to-End Generation & Judge Scores

- **Mode / Provider / Generator:** `multimodal` / `nvidia` / `nvidia/nemotron-3.5-super-vl-120b-a12b`
- **Judge Model:** `nvidia/nemotron-3.5-super-vl-120b-a12b`
- **Structured Output Clean Parse:** **100.0%** (Judge Clean Parse: **100.0%**)

| Slice | N | Correctness | Faithfulness | Cit. Page Hit | Cit. Page Recall | False Abstain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Answerable** | 30 | **81.7%** | **90.0%** | **96.7%** | 89.4% | 3.3% |
| Modality: `text` | 12 | 91.7% | 100.0% | 91.7% | 76.4% | 8.3% |
| Modality: `table` | 8 | 93.8% | 100.0% | 100.0% | 100.0% | 0.0% |
| Modality: `figure` | 10 | 60.0% | 70.0% | 100.0% | 96.7% | 0.0% |
| Scope: `doc` | 12 | 100.0% | 100.0% | 100.0% | 87.5% | 0.0% |
| Scope: `all` | 18 | 69.4% | 83.3% | 94.4% | 90.7% | 5.6% |

### Abstention & Latency
- **Unanswerable Recall (q31–q33):** 3/3 (**100.0%**) | **Abstention Precision:** **75.0%**
- **Latency (ms):** hybrid+vis p50 = `1522.2` | visual p50 = `1351.0` | rerank p50 = `4625.8` | llm p50 = `8417.4` | total p50 = `15052.2` | total p95 = `40975.5`

## 3. Low-Scoring Questions (`correctness < 2` or `faithfulness < 2`)

- **q07** (`text`, `all`, exp `notes03.pdf` p.[15, 18]): C=0/2, F=2/2, abstained=True, cited=[] — The generated answer correctly identifies that the 'Checking for Stack Full' slide (p18) actually displays isempty functions for both array and linked list rather than isfull code, matching the reference answer's observation about the slide mistakenly repeating isempty checks. It also accurately reports from p15 that the array push prints "\n Stack overflow" while the linked-list push prints "\n Stack is full" when full, both calling exit(-1). The answer is fully supported by the attached page images and retrieved context.
- **q14** (`table`, `all`, exp `notes02.pdf` p.[9]): C=1/2, F=2/2, abstained=False, cited=['notes02.pdf:p9'] — The generated answer correctly identifies Semiconductor and Ti:Al2O3 as the two lasers at 800.0 nm with cross-sections 1.0×10^-22 m² and 3.4×10^-23 m² respectively, and correctly states Semiconductor is about 2.94x larger. However, it incorrectly identifies CO2 as having the smallest cross-section (3.0×10^-22 m²); the table clearly shows Nd:Glass has the smallest cross-section at 3.0×10^-24 m².
- **q25** (`figure`, `all`, exp `notes03.pdf` p.[35, 37]): C=0/2, F=0/2, abstained=False, cited=['notes03.pdf:p37', 'notes03.pdf:p35'] — The generated answer misidentifies the box colors and contents: the green box is the title 'Convert Infix to Prefix Notation', not '(C*B)+A'; the yellow box is 'Input', not '(CB*)A+'; and the red box is '+A(*BC)', which it partially gets right but attributes incorrectly. It also fails to state the green/yellow/red strings as specified in the reference answer and mischaracterizes the discrepancy (the table uses '+A*BC' without spaces, while the flowchart's red box uses '+A(*BC)' with parentheses).
- **q27** (`figure`, `all`, exp `research01.pdf` p.[5]): C=1/2, F=2/2, abstained=False, cited=['research01.pdf:p5'] — The generated answer correctly identifies the general trends: Low L_z Prograde (blue circles) is low at metal-poor [Fe/H] ≲ −1.25, rises above C = 0.5 around [Fe/H] ≈ −1, peaks near C ≈ 0.8, and remains elevated into [−0.25, 0]; High L_z Prograde (green triangles) starts near C ≈ 0.35 at [Fe/H] ≈ −2, stays below C = 0.5 until roughly [Fe/H] ≈ −0.75, then rises above C = 0.5 toward [Fe/H] ≈ −0.1 with C ≈ 0.6 and filled (≥5σ) significance in [−0.25, 0]. However, it contains inaccuracies relative to the reference: it states Low L_z Prograde remains above C = 0.5 through [−0.25, 0], whereas the reference says it drops to an open (<5σ) point near ~0.41 in that bin; it also places High L_z Prograde as already elevated in [−1, −0.25], while the reference indicates it dips to ~0.07 in [-0.75, -0.5] before climbing above 0.5 only in [-0.25, 0]. These are factual errors against the reference answer, though the visual evidence from Figure 3 supports the general direction of both trends.
- **q28** (`figure`, `all`, exp `research01.pdf` p.[11]): C=0/2, F=0/2, abstained=False, cited=['research01.pdf:p11'] — The generated answer misidentifies the empty panels as Warm Disk retrograde panels in rows 3 and 4, but Figure 6 shows the empty panels are the Warm Disk retrograde panels in row 3 (residual density) and row 4 (fanti) — actually the reference says both Warm Disk retrograde panels are empty, which matches the image (row 3 col 1-2 and row 4 col 1-2 are blank/gray). However, the generated answer incorrectly claims the highest significant C is in Stellar Halo retrograde fanti with C=1.74±3.20 (S>=5), but that value is gray/undetected (S<5) per the figure and reference; the highest significant is Stellar Halo High-Lz Prograde fanti with C=0.74±0.04. The gray values listed match the reference, but the overall answer contains a major factual error about significance and panel identification.
- **q29** (`figure`, `all`, exp `research01.pdf` p.[9]): C=0/2, F=0/2, abstained=False, cited=['research01.pdf:p9', 'research01.pdf:p10', 'research01.pdf:p13'] — The generated answer contradicts the reference and Figure 5: it claims B1/B2 stay at -80 from ~6 to ~4 Gyr and reach -35 then, whereas the reference states B1, B2, and B5 stay constant at -80 from lookback time 8 to 6 Gyr. It also misstates B5 crossing times (~4-5 Gyr vs ~3.8 Gyr for B3 and ~2.9 Gyr for B4) and present-day N-body bar speeds (-10 to -35 scattering vs all four ending around -10 to -12). It incorrectly says D2 is around -35 and matches B1's present-day value, while the reference says D2 is ~-27 and B1 is -35 at present day, with N-body bars much slower than both.
- **q30** (`figure`, `all`, exp `research01.pdf` p.[3, 5, 21]): C=1/2, F=2/2, abstained=False, cited=['research01.pdf:p21', 'research01.pdf:p5'] — Part (a) is partially correct: the merged Low Lz Prograde N = 78,326 matches the reference and Figure 12, but the most populous bin count is wrong (14,282 instead of 25,280). Part (b) correctly lists N = 403, N = 136, and N = 45 for the three most metal-rich High Lz Retrograde bins and correctly explains their omission from Figure 3 due to being below the analysis cut (the reference states Section 2.1 cut of 500 stars; the generated answer references S thresholds from Figure 3 context, which is consistent with the attached pages).
