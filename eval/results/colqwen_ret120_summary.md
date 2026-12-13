# Scholia — Benchmark Report (`colqwen_ret120`)

- **Benchmark File:** `eval\questions_120.jsonl` (104 answerable questions)

## 1. Stage 1 — Retrieval Ablation (104 Answerable Questions)

| Stage / Mode | Doc Hit@5 | Hit@1 | Any Page Hit@5 | Page Recall@5 | MRR@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 0.808 | 0.962 | 0.929 | 0.870 | 144.7 |
| `sparse` | 1.000 | 0.798 | 0.962 | 0.936 | 0.865 | 25.0 |
| `hybrid` | 1.000 | 0.817 | 0.962 | 0.931 | 0.876 | 119.3 |
| `dense+rerank` | 1.000 | 0.808 | 0.981 | 0.949 | 0.884 | 4258.6 |
| `hybrid+rerank` | 1.000 | 0.808 | 0.981 | 0.962 | 0.883 | 4072.4 |
| `visual` | 1.000 | 0.913 | 0.990 | 0.982 | 0.946 | 1437.1 |
| `dense+visual` | 1.000 | 0.760 | 0.990 | 0.973 | 0.855 | 1439.4 |
| `hybrid+visual` | 1.000 | 0.760 | 0.990 | 0.978 | 0.853 | 1437.3 |
| `dual-branch` | 1.000 | 0.750 | 0.990 | 0.968 | 0.856 | 4076.1 |

### Retrieval by Modality (MRR@5 / Page Hit@5)

| Stage / Mode | Text (`MRR / Hit@5`) | Table (`MRR / Hit@5`) | Figure (`MRR / Hit@5`) |
| :--- | :---: | :---: | :---: |
| `dense` | 0.851 / 0.958 | 0.796 / 0.958 | 0.953 / 0.969 |
| `sparse` | 0.870 / 0.938 | 0.751 / 0.958 | 0.944 / 1.000 |
| `hybrid` | 0.858 / 0.938 | 0.781 / 0.958 | 0.977 / 1.000 |
| `dense+rerank` | 0.901 / 0.958 | 0.806 / 1.000 | 0.917 / 1.000 |
| `hybrid+rerank` | 0.901 / 0.958 | 0.803 / 1.000 | 0.917 / 1.000 |
| `visual` | 0.929 / 0.979 | 0.958 / 1.000 | 0.964 / 1.000 |
| `dense+visual` | 0.803 / 0.979 | 0.865 / 1.000 | 0.924 / 1.000 |
| `hybrid+visual` | 0.810 / 0.979 | 0.831 / 1.000 | 0.932 / 1.000 |
| `dual-branch` | 0.806 / 0.979 | 0.847 / 1.000 | 0.938 / 1.000 |

### Retrieval by Scope (MRR@5 / Page Hit@5 / Doc Hit@5)

| Stage / Mode | Doc-Scoped (`MRR / Hit@5`) | All-Corpus (`MRR / Hit@5 / Doc@5`) |
| :--- | :---: | :---: |
| `dense` | 0.915 / 0.976 | 0.840 / 0.952 / 1.000 |
| `sparse` | 0.867 / 1.000 | 0.864 / 0.936 / 1.000 |
| `hybrid` | 0.897 / 1.000 | 0.863 / 0.936 / 1.000 |
| `dense+rerank` | 0.904 / 1.000 | 0.870 / 0.968 / 1.000 |
| `hybrid+rerank` | 0.904 / 1.000 | 0.870 / 0.968 / 1.000 |
| `visual` | 0.963 / 1.000 | 0.935 / 0.984 / 1.000 |
| `dense+visual` | 0.895 / 1.000 | 0.828 / 0.984 / 1.000 |
| `hybrid+visual` | 0.872 / 1.000 | 0.841 / 0.984 / 1.000 |
| `dual-branch` | 0.877 / 1.000 | 0.843 / 0.984 / 1.000 |

### Retrieval by PDF (MRR@5 / Page Hit@5)

| PDF | N | `hybrid` | `hybrid+rerank` | `visual` | `dual-branch` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `handwritten01.pdf` | 10 | 0.523 / 0.800 | 0.595 / 0.900 | 0.750 / 0.900 | 0.683 / 0.900 |
| `handwritten02.pdf` | 9 | 0.944 / 1.000 | 0.944 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes01.pdf` | 9 | 0.759 / 0.889 | 0.806 / 1.000 | 0.944 / 1.000 | 0.676 / 1.000 |
| `notes02.pdf` | 12 | 0.958 / 1.000 | 0.958 / 1.000 | 1.000 / 1.000 | 0.819 / 1.000 |
| `notes03.pdf` | 14 | 0.929 / 1.000 | 0.929 / 1.000 | 0.946 / 1.000 | 0.929 / 1.000 |
| `notes04.pdf` | 9 | 0.944 / 1.000 | 0.889 / 1.000 | 0.852 / 1.000 | 0.800 / 1.000 |
| `notes05.pdf` | 10 | 1.000 / 1.000 | 0.950 / 1.000 | 0.950 / 1.000 | 0.883 / 1.000 |
| `notes06.pdf` | 9 | 0.889 / 0.889 | 0.889 / 0.889 | 1.000 / 1.000 | 0.917 / 1.000 |
| `notes07.pdf` | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `research01.pdf` | 17 | 0.858 / 1.000 | 0.892 / 1.000 | 1.000 / 1.000 | 0.882 / 1.000 |

### Retrieval Misses on `dual-branch` (1/104)

- **q001** (`text`, `all`, exp `handwritten01.pdf` p.[8]): `dual-branch`=['handwritten01.pdf:p3', 'handwritten01.pdf:p2', 'handwritten01.pdf:p5'] | `hybrid+rerank`=['handwritten01.pdf:p3', 'handwritten01.pdf:p2', 'notes02.pdf:p17'] | visual=['handwritten01.pdf:p3', 'handwritten01.pdf:p2', 'handwritten01.pdf:p5']
