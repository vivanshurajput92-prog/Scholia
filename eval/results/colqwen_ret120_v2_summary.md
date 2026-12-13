# Scholia — Benchmark Report (`colqwen_ret120_v2`)

- **Benchmark File:** `eval\questions_120.jsonl` (104 answerable questions)

## 1. Stage 1 — Retrieval Ablation (104 Answerable Questions)

| Stage / Mode | Doc Hit@5 | Hit@1 | Any Page Hit@5 | Page Recall@5 | MRR@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 1.000 | 0.788 | 0.962 | 0.925 | 0.853 | 134.6 |
| `sparse` | 1.000 | 0.788 | 0.962 | 0.936 | 0.855 | 36.3 |
| `hybrid` | 1.000 | 0.788 | 0.971 | 0.941 | 0.863 | 139.7 |
| `dense+rerank` | 1.000 | 0.779 | 0.981 | 0.954 | 0.871 | 6056.4 |
| `hybrid+rerank` | 1.000 | 0.779 | 0.981 | 0.966 | 0.871 | 6246.2 |
| `visual` | 1.000 | 0.913 | 0.990 | 0.982 | 0.946 | 1361.5 |
| `dense+visual` | 1.000 | 0.894 | 0.990 | 0.982 | 0.930 | 1364.7 |
| `hybrid+visual` | 1.000 | 0.894 | 0.990 | 0.982 | 0.934 | 1361.7 |
| `dual-branch` | 1.000 | 0.913 | 0.990 | 0.982 | 0.949 | 6249.8 |

### Retrieval by Modality (MRR@5 / Page Hit@5)

| Stage / Mode | Text (`MRR / Hit@5`) | Table (`MRR / Hit@5`) | Figure (`MRR / Hit@5`) |
| :--- | :---: | :---: | :---: |
| `dense` | 0.820 / 0.958 | 0.828 / 0.958 | 0.922 / 0.969 |
| `sparse` | 0.861 / 0.938 | 0.751 / 0.958 | 0.923 / 1.000 |
| `hybrid` | 0.832 / 0.938 | 0.796 / 1.000 | 0.961 / 1.000 |
| `dense+rerank` | 0.880 / 0.958 | 0.812 / 1.000 | 0.901 / 1.000 |
| `hybrid+rerank` | 0.880 / 0.958 | 0.810 / 1.000 | 0.901 / 1.000 |
| `visual` | 0.929 / 0.979 | 0.958 / 1.000 | 0.964 / 1.000 |
| `dense+visual` | 0.903 / 0.979 | 0.948 / 1.000 | 0.958 / 1.000 |
| `hybrid+visual` | 0.896 / 0.979 | 0.951 / 1.000 | 0.979 / 1.000 |
| `dual-branch` | 0.924 / 0.979 | 0.958 / 1.000 | 0.979 / 1.000 |

### Retrieval by Scope (MRR@5 / Page Hit@5 / Doc Hit@5)

| Stage / Mode | Doc-Scoped (`MRR / Hit@5`) | All-Corpus (`MRR / Hit@5 / Doc@5`) |
| :--- | :---: | :---: |
| `dense` | 0.909 / 0.976 | 0.817 / 0.952 / 1.000 |
| `sparse` | 0.863 / 1.000 | 0.850 / 0.936 / 1.000 |
| `hybrid` | 0.881 / 1.000 | 0.852 / 0.952 / 1.000 |
| `dense+rerank` | 0.892 / 1.000 | 0.857 / 0.968 / 1.000 |
| `hybrid+rerank` | 0.892 / 1.000 | 0.856 / 0.968 / 1.000 |
| `visual` | 0.963 / 1.000 | 0.935 / 0.984 / 1.000 |
| `dense+visual` | 0.959 / 1.000 | 0.911 / 0.984 / 1.000 |
| `hybrid+visual` | 0.963 / 1.000 | 0.915 / 0.984 / 1.000 |
| `dual-branch` | 0.976 / 1.000 | 0.931 / 0.984 / 1.000 |

### Retrieval by PDF (MRR@5 / Page Hit@5)

| PDF | N | `hybrid` | `hybrid+rerank` | `visual` | `dual-branch` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `handwritten01.pdf` | 10 | 0.543 / 0.900 | 0.595 / 0.900 | 0.750 / 0.900 | 0.750 / 0.900 |
| `handwritten02.pdf` | 9 | 0.944 / 1.000 | 0.944 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes01.pdf` | 9 | 0.676 / 0.889 | 0.639 / 1.000 | 0.944 / 1.000 | 0.889 / 1.000 |
| `notes02.pdf` | 12 | 0.958 / 1.000 | 0.958 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes03.pdf` | 14 | 0.929 / 1.000 | 0.929 / 1.000 | 0.946 / 1.000 | 0.964 / 1.000 |
| `notes04.pdf` | 9 | 0.889 / 1.000 | 0.889 / 1.000 | 0.852 / 1.000 | 0.852 / 1.000 |
| `notes05.pdf` | 10 | 0.950 / 1.000 | 0.950 / 1.000 | 0.950 / 1.000 | 1.000 / 1.000 |
| `notes06.pdf` | 9 | 0.889 / 0.889 | 0.889 / 0.889 | 1.000 / 1.000 | 1.000 / 1.000 |
| `notes07.pdf` | 5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| `research01.pdf` | 17 | 0.868 / 1.000 | 0.902 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |

### Retrieval Misses on `dual-branch` (1/104)

- **q001** (`text`, `all`, exp `handwritten01.pdf` p.[8]): `dual-branch`=['handwritten01.pdf:p3', 'handwritten01.pdf:p2', 'handwritten01.pdf:p5'] | `hybrid+rerank`=['handwritten01.pdf:p3', 'handwritten01.pdf:p2', 'notes02.pdf:p18'] | visual=['handwritten01.pdf:p3', 'handwritten01.pdf:p2', 'handwritten01.pdf:p5']
