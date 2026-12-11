# Scholia — Day 5 Text-Only RAG Baseline Report

## 1. Stage 1 — Retrieval Ablation (30 Answerable Questions)

| Mode | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 0.967 | 0.889 | 0.851 |
| `sparse` | 1.000 | 0.967 | 0.939 | 0.900 |
| `hybrid` | 1.000 | 0.933 | 0.906 | 0.836 |
| `hybrid+rerank` | 1.000 | 0.967 | 0.917 | 0.890 |

### Retrieval (`hybrid+rerank`) by Question Type

| Modality | N | Doc Hit@5 | Any Page Hit@5 | Page Recall@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `text` | 12 | 1.000 | 1.000 | 0.931 | 0.917 |
| `table` | 8 | 1.000 | 1.000 | 0.958 | 0.900 |
| `figure` | 10 | 1.000 | 0.900 | 0.867 | 0.850 |

## 2. Stage 2 — End-to-End Generation & Judge Scores

- **Provider / Generator:** `nvidia` / `nvidia/nemotron-3.5-lightning-30b-a3b`
- **Judge Model:** `nvidia/nemotron-3.5-super-vl-120b-a12b`
- **Structured Output Clean Parse:** **97.0%** (Judge Clean Parse: **100.0%**)

| Slice | N | Correctness | Faithfulness | Cit. Page Hit | Cit. Page Recall | False Abstain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All Answerable** | 30 | **35.0%** | **38.3%** | **60.0%** | 47.2% | 40.0% |
| Modality: `text` | 12 | 41.7% | 41.7% | 50.0% | 37.5% | 50.0% |
| Modality: `table` | 8 | 43.8% | 43.8% | 75.0% | 66.7% | 25.0% |
| Modality: `figure` | 10 | 20.0% | 30.0% | 60.0% | 43.3% | 40.0% |
| Scope: `doc` | 12 | 25.0% | 25.0% | 25.0% | 20.8% | 75.0% |
| Scope: `all` | 18 | 41.7% | 47.2% | 83.3% | 64.8% | 16.7% |

### Abstention & Latency
- **Unanswerable Recall (q31–q33):** 3/3 (**100.0%**) | **Abstention Precision:** **20.0%**
- **Latency (ms):** hybrid p50 = `148.1` | rerank p50 = `6045.4` | llm p50 = `3950.9` | total p50 = `10452.3` | total p95 = `19198.2`

## 3. Low-Scoring Questions (`correctness < 2` or `faithfulness < 2`)

- **q01** (`text`, `doc`, exp `notes01.pdf` p.[7, 13]): C=0/2, F=0/2, abstained=True, cited=[] — The question is marked answerable and the reference answer provides the factor of 2 and the radiative-decay-only assumption; the generated answer wrongly abstains and leaks no outside answer, so both correctness and faithfulness are 0.
- **q02** (`text`, `doc`, exp `notes01.pdf` p.[11, 14]): C=0/2, F=0/2, abstained=True, cited=[] — The question is marked answerable, but the model abstained despite sufficient context; it failed to provide the definition of l_g or the two physical issues, so both correctness and faithfulness are 0.
- **q05** (`text`, `doc`, exp `messy01.pdf` p.[5, 7, 9]): C=0/2, F=0/2, abstained=True, cited=[] — The question is answerable from the retrieved context, which explicitly states the rounding was to match the least count and that Δθ = 2° accounts for least-count error in both initial and final readings. The generated answer wrongly abstained and therefore missed all key facts.
- **q06** (`text`, `doc`, exp `messy01.pdf` p.[8, 10]): C=0/2, F=0/2, abstained=True, cited=[] — The question is marked answerable and the reference answer provides the specific d' values (0.24 mm for Δ and 0.28 mm for λ) and the final results. The generated answer abstained despite sufficient evidence in the context, leaking no outside answer but failing to provide the required information; therefore both correctness and faithfulness are 0.
- **q07** (`text`, `all`, exp `notes03.pdf` p.[15, 18]): C=1/2, F=1/2, abstained=False, cited=['notes03.pdf:p18'] — The generated answer correctly identifies that the slide repeats isempty checks (s->top == -1 and top == NULL) rather than isfull, and correctly states the array push prints "Stack overflow". However, it incorrectly states the linked-list push prints "Stack is empty" when full; the retrieved context shows it prints "Stack is full". This is a minor factual error affecting both correctness and faithfulness.
- **q08** (`text`, `all`, exp `notes03.pdf` p.[17, 19, 20]): C=0/2, F=0/2, abstained=True, cited=[] — The question is answerable from the context: array B is a stack struct variable (needs &B to pass stack *), linked-list B is already stack * (passed directly), and printf outputs 30 and 5. The generated answer wrongly abstained and provided no outside answer.
- **q09** (`text`, `all`, exp `notes03.pdf` p.[21, 31]): C=1/2, F=1/2, abstained=False, cited=['notes03.pdf:p31', 'notes03.pdf:p32'] — The generated answer correctly describes the tie-breaking rule for equal precedence but only vaguely references "void* pointers or a union type" without naming the specific struct stackElement, elemType tag macros (INT/FLOAT/STRING), union element fields, items array, or STACKSIZE constant from the reference. It also does not ground these details in the retrieved context, which lacks them entirely.
- **q10** (`text`, `all`, exp `research01.pdf` p.[4]): C=0/2, F=0/2, abstained=True, cited=[] — The question is marked answerable, but the generated answer abstained despite the reference answer containing key facts; this is a wrongful abstention and no outside answer was leaked, so both scores are 0.
- **q13** (`table`, `doc`, exp `notes02.pdf` p.[8, 9]): C=0/2, F=0/2, abstained=True, cited=[] — The question is answerable from the retrieved context: [1] states cross-section depends on the square of wavelength, and [2] provides the laser table. The generated answer wrongly abstained and provided no key facts, so both correctness and faithfulness are 0.
- **q15** (`table`, `doc`, exp `messy01.pdf` p.[5]): C=0/2, F=0/2, abstained=True, cited=[] — The question is answerable from the reference answer, but the generated answer abstained despite IS_UNANSWERABLE being false, and it provided no outside answer; therefore both correctness and faithfulness are 0.
- **q16** (`table`, `all`, exp `messy01.pdf` p.[5]): C=0/2, F=0/2, abstained=False, cited=['messy01.pdf:p5'] — The generated answer misreads Trial 1's right/left differences (7°/7.5° instead of 8°/7°), omits Trial 4 entirely, and computes an incorrect average (7.25° instead of 7.5°). It also wrongly claims Trials 3–5 lack clear separation or are symmetric, contradicting the reference answer that identifies Trials 1 and 4 as differing.
- **q18** (`table`, `all`, exp `notes03.pdf` p.[39]): C=1/2, F=1/2, abstained=False, cited=['notes03.pdf:p39'] — The generated answer correctly states the reverse scan direction and the PREFIX value '-de', but incorrectly reports OPSTACK as '))-' instead of ')' as shown in the retrieved context table.
- **q20** (`table`, `all`, exp `research01.pdf` p.[9, 10, 12]): C=0/2, F=0/2, abstained=False, cited=['research01.pdf:p10'] — The generated answer misstates B2, B4, and B5 parameters (e.g., B4's Ωf is -22 not -35; B5's Ωf is -16 not -35; η values and steady-after details are wrong) and selects incorrect isolating pairs compared to the reference. These errors are not supported by the retrieved context, which lacks Table 2/Section 4.2 data, so the answer relies on outside/hallucinated information.
- **q21** (`figure`, `doc`, exp `messy01.pdf` p.[4]): C=0/2, F=0/2, abstained=True, cited=[] — The question is answerable from the reference answer, but the generated answer abstained despite available context, leaking no outside answer yet failing to provide the required details; thus both correctness and faithfulness are scored 0.
- **q23** (`figure`, `doc`, exp `notes02.pdf` p.[2]): C=0/2, F=0/2, abstained=True, cited=[] — The question is marked answerable, and the reference answer provides specific axis quantities, scales, and x-axis values; the generated answer wrongly abstains and leaks no answer, so both correctness and faithfulness are 0.
- **q24** (`figure`, `doc`, exp `notes02.pdf` p.[13]): C=0/2, F=0/2, abstained=True, cited=[] — The question is marked answerable and the reference answer provides specific details about dashed virtual gain-medium boxes, beam divergence annotations, and gain-regime labels across the three panels. The generated answer abstained despite available context containing figure labels for all three cases, so it wrongly abstained on an answerable question and provided no outside answer.
- **q25** (`figure`, `all`, exp `notes03.pdf` p.[35, 37]): C=0/2, F=0/2, abstained=False, cited=['notes03.pdf:p37'] — The generated answer misidentifies the box contents and strings, contradicting both the reference answer and retrieved context; it also wrongly attributes errors to the yellow and red boxes rather than noting the flowchart's parenthesis discrepancy.
- **q26** (`figure`, `all`, exp `notes03.pdf` p.[10, 11]): C=0/2, F=2/2, abstained=True, cited=[] — The question is answerable from the reference answer but not from the retrieved context; since IS_UNANSWERABLE is false and the model abstained without leaking outside information, it correctly recognized the missing visual evidence.
- **q27** (`figure`, `all`, exp `research01.pdf` p.[5]): C=0/2, F=0/2, abstained=False, cited=['research01.pdf:p5-6'] — The generated answer fails to report the key reference facts: Low L_z Prograde stays <=0.16 below -1.25, peaks ~0.80 with >=5 sigma, then drops to an open (~0.41) point in [-0.25, 0]; High L_z Prograde dips to ~0.07 in [-0.75,-0.5] and climbs above 0.5 to ~0.61 in [-0.25, 0] with all points filled. It instead introduces unsupported values (e.g., C≈0.40±0.07) and outside claims (merged low-Lz C=0.54±0.02, retrograde S<2), making it largely incorrect and not grounded in the retrieved context.
- **q29** (`figure`, `all`, exp `research01.pdf` p.[9]): C=0/2, F=0/2, abstained=False, cited=['research01.pdf:p9', 'research01.pdf:p13', 'research01.pdf:p14'] — The generated answer contradicts the reference answer on all key facts: it misstates the constant window (8–6 Gyr vs. until ~2 Gyr), gives incorrect crossing times (~3–4 Gyr vs. ~3.8 and ~2.9 Gyr), and misrepresents present-day values (claiming N-body bars below -35 vs. reference -10 to -12, and D2 near -25 to -30 vs. reference ~-27). It also relies on unsupported extrapolation rather than the retrieved context.
- **q30** (`figure`, `all`, exp `research01.pdf` p.[3, 5, 21]): C=0/2, F=0/2, abstained=False, cited=['research01.pdf:p21'] — The generated answer misstates the merged Low Lz Prograde count (8017 instead of 78,326) and incorrectly lists the three most metal-rich High Lz Retrograde bins as N = 648, 403, 136 rather than 403, 136, 45. It also invokes S < 5 and C ≈ 0 as the reason for omission from Figure 3, which is not supported by the retrieved context; the reference attributes exclusion to all counts being below the 500-star analysis cut in Section 2.1.
