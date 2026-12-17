<div align="center">

<h1>SAVE: A Generalizable Framework for Multi-Condition Single-Cell Generation with Gene Block Attention</h1>

<p>
  <a href="https://argonx.dev"><strong>Jiahao Li</strong></a>, Jiayi Dong, Peng Ye, Xiaochi Zhou, Haohai Lu, Fei Wang<sup>*</sup><br/>
  <em>College of Computer Science and Artificial Intelligence, Fudan University</em>
</p>

<p>
  <a href="https://openreview.net/forum?id=l7QEoK4uDP"><img src="https://img.shields.io/badge/ICLR_2026-Paper-0F766E?style=flat-square&labelColor=0D1117" alt="ICLR 2026 Paper" /></a>
  <a href="https://arxiv.org/abs/2604.16776"><img src="https://img.shields.io/badge/arXiv-2604.16776-10B981?style=flat-square&labelColor=0D1117&logo=arxiv&logoColor=2DD4BF" alt="arXiv 2604.16776" /></a>
  <a href="https://save.argonx.dev"><img src="https://img.shields.io/badge/Project-Page-245D50?style=flat-square&labelColor=0D1117" alt="Project Page" /></a>
  <a href="https://pypi.org/project/sc-save/"><img src="https://img.shields.io/pypi/v/sc-save?style=flat-square&label=PyPI&labelColor=0D1117&color=0D9488&logo=pypi&logoColor=2DD4BF" alt="PyPI sc-save" /></a>
  <a href="https://anaconda.org/conda-forge/sc-save"><img src="https://img.shields.io/conda/vn/conda-forge/sc-save?style=flat-square&label=conda-forge&labelColor=0D1117&color=10B981&logo=condaforge&logoColor=2DD4BF" alt="conda-forge sc-save" /></a>
  <a href="https://huggingface.co/ArGoN1/sc-save"><img src="https://img.shields.io/badge/HF-Models-10B981?style=flat-square&labelColor=0D1117&logo=huggingface&logoColor=2DD4BF" alt="Hugging Face Models" /></a>
  <a href="https://huggingface.co/spaces/ArGoN1/sc-save-demo"><img src="https://img.shields.io/badge/HF-Demo-0D9488?style=flat-square&labelColor=0D1117&logo=huggingface&logoColor=2DD4BF" alt="Hugging Face Demo Space" /></a>
  <a href="https://colab.research.google.com/github/fdu-wangfeilab/sc-save/blob/main/notebooks/SAVE_ICLR2026_Reproduce_Colab.ipynb"><img src="https://img.shields.io/badge/Colab-Run-1F6F5B?style=flat-square&labelColor=0D1117&logo=googlecolab&logoColor=2DD4BF" alt="Open in Colab" /></a>
</p>

<p>
  <a href="https://save.argonx.dev/#video">Video (2:38)</a> &middot;
  <a href="https://colab.research.google.com/github/fdu-wangfeilab/sc-save/blob/main/notebooks/SAVE_Quickstart_Tutorial.ipynb">Quickstart Colab</a> &middot;
  <a href="https://huggingface.co/collections/ArGoN1/save-iclr-2026-multi-condition-single-cell-flow-matching-6b1ccf5a35749c569b38576b">HF Collection</a> &middot;
  <a href="https://huggingface.co/papers/2604.16776">HF Paper</a> &middot;
  <a href="https://github.com/fdu-wangfeilab/sc-save/actions/workflows/ci.yml">CI</a> &middot;
  <a href="LICENSE">MIT License</a>
</p>

<p>
  <strong>ViT Patchify for genomics:</strong> LLM-guided <strong>Gene Blocks</strong> + <strong>Attention VAE</strong> + <strong>DiT Latent OT Flow Matching</strong> for <strong>191× faster</strong> multi-condition single-cell generation, zero-shot batch correction, and perturbation prediction.
</p>

<a href="https://save.argonx.dev/#video">
  <img src="docs/assets/save_preview.gif" width="96%" alt="SAVE Overview Video Preview" />
</a>

</div>

## Overview

- **LLM Semantic Gene Blocks ($\mathcal{O}(G^2) \to \mathcal{O}(L^2)$, 191× speedup):** Encodes NCBI gene summaries via GenePT (1,536-dim) and applies balanced Optimal Transport clustering to partition ~20k unordered genes into equal-size, pathway-coherent blocks ($K=3200$, $L=6$), cutting RTX 3090 training time from **2,391.2 min to 12.5 min** (**266× / 9.0 min** at $K=5600$).
- **Unified Multi-Task Latent Flow Matching:** Pairs a Gene-Block Attention VAE with a DiT Conditional OT Flow Matching backbone (`AdaLN`, condition masking $p=0.6$, multi-condition CFG, 20-step ODE) across **8 benchmarks**—covering 1–5 condition generation (including unseen combinations), zero-shot batch correction (up to **0.83 scIB**), and leave-one-out perturbation prediction (**0.96 PCC / 0.86 $R^2$**) with pathway-level interpretability.
- **Fast, Memory-Safe `v0.2.0` Release:** Ships the modular `sc_save` Python API and unified `sc-save` CLI with pure-PyTorch OT-FM (`flow-matching`/`torchdiffeq` optional), up to **8.43× faster** generation (**2.27×** end-to-end on `lung_cancer`), **196k+ cells in 52 GB RAM** (streaming PCA + tiled RBF-MMD), and **10/10** ICLR 2026 benchmarks verified with zero regressions.

<p align="center">
  <img src="docs/assets/framework.png" width="96%" alt="SAVE Architecture Overview" />
</p>
<p align="center">
  <em><strong>Architecture:</strong> LLM-guided Optimal Transport Gene Blocks → Gene-Block Attention VAE → DiT Latent Conditional OT Flow Matching.</em>
</p>

<details>
<summary><strong>ViT Patchify vs. SAVE Gene Blocks</strong></summary>

<p align="center">
  <img src="docs/assets/geneblock_vs_vit.png" width="94%" alt="ViT Patchify vs. SAVE Gene Blocks" />
</p>

| Dimension | ViT Patchify (Vision) | SAVE Gene Blocks (Genomics) |
| :--- | :--- | :--- |
| **Input** | Structured 2D pixel grid | Unordered, sparse ~20k gene set |
| **Grouping** | Spatial proximity | **LLM semantic similarity** (1,536-dim GenePT on NCBI summaries) |
| **Patching** | Fixed hard grid | **Iterative balanced Optimal Transport** soft-patching ($X \in \mathbb{R}^{N \times L \times K}$) |
| **Tokens** | Functionally agnostic patches | **Pathway-coherent gene programs** |
| **Downstream** | Flat ViT attention | **Latent VAE + OT Flow Matching** ($\mathcal{O}(L^2)$, **191×** faster) |

</details>

## Installation

Requires **Python $\ge$ 3.10** and **PyTorch $\ge$ 2.2** (preserves existing CUDA PyTorch environments).

```bash
pip install sc-save                      # core Python API + CLI (PyPI)
pip install "sc-save[all]"               # + [solvers], [viz], [bec], [datasets]
conda install -c conda-forge sc-save     # or via conda-forge / mamba
```

From source: `uv sync --extra all` or `pip install -e ".[all]"`. Core generation uses pure-PyTorch OT-FM (`flow-matching`, `torchdiffeq`, and `flash-attn` are optional).

## Quickstart

### Python API

```python
import scanpy as sc
from sc_save import SAVE, SAVEConfig, build_gene_blocks, load_gene_embeddings

adata = sc.read_h5ad("heart_raw.h5ad")
blocks = build_gene_blocks(adata, load_gene_embeddings("GenePT.pickle"), block_size=3200)

cfg = SAVEConfig.save_b(gene_block_size=3200, cond_encoding="offset")
model = SAVE(blocks.adata, condition_cols=("batch", "cell_type"), config=cfg, device="auto")
model.fit()

z = model.encode(with_cond=False, latent_pos=1)
gen = model.generate({"batch": "donor_1", "cell_type": "Cardiomyocyte"}, n_cells=500, steps=20)
gen_matched = model.generate_like(blocks.adata, steps=20)
transferred = model.transfer(blocks.adata, target_cond={"batch": "donor_1"}, input_cond="obs")

model.save("./outputs/save_heart")
reloaded = SAVE.load("./outputs/save_heart", device="auto")
```

> Pass `gene_name_col` to `build_gene_blocks` if symbols live in `adata.var`. Padded `pad_*` columns are auto-trimmed on output; evaluation aligns gene order automatically. See also [`notebooks/SAVE_Quickstart_Tutorial.ipynb`](notebooks/SAVE_Quickstart_Tutorial.ipynb).

### Pretrained Models (Hugging Face)

Five verified ICLR 2026 `SAVE.save()` bundles (`heart/`, `pbmc/`, `lung_atlas/`, `lung_cancer/`, `pbmc_ifn/`) are hosted at [`ArGoN1/sc-save`](https://huggingface.co/ArGoN1/sc-save) alongside the [Demo Space](https://huggingface.co/spaces/ArGoN1/sc-save-demo), [Collection](https://huggingface.co/collections/ArGoN1/save-iclr-2026-multi-condition-single-cell-flow-matching-6b1ccf5a35749c569b38576b), and [HF Paper](https://huggingface.co/papers/2604.16776):

```python
# pip install huggingface_hub
from huggingface_hub import snapshot_download
from sc_save import SAVE

bundle_dir = snapshot_download(repo_id="ArGoN1/sc-save", allow_patterns=["config.json", "heart/*"])
model = SAVE.load(f"{bundle_dir}/heart", device="auto")
gen = model.generate({"batch": "D1", "cell_type": "Atrial_Cardiomyocyte"}, n_cells=500, steps=20)
```

### Unified CLI

```bash
sc-save prepare-datasets --datasets all --data-root ./data --workers auto
sc-save build-blocks --data-path input.h5ad --gene-embedding-path genept.pickle --gene-block-size 3200
sc-save train --data-path processed.h5ad --cond-cols batch cell_type --preset save_b --output-dir ./outputs/model
sc-save generate --model-dir ./outputs/model --cond batch=b1 cell_type=T --n-cells 200 --output-dir ./outputs/gen
sc-save evaluate --gt-path target.h5ad --gen-path ./outputs/gen/generation.h5ad --cond-cols batch cell_type
sc-save bec --data-path bec_gbs400.h5ad --task-name lung_atlas_bec --scib-workers 8
sc-save perturb --data-path pbmc_ifn_gbs400.h5ad --workers auto
sc-save reproduce --tasks all --data-root ./data --gpu-workers auto --cpu-workers auto
```

## Key Results

| Benchmark | Dataset(s) | Metric | Best Baseline | **SAVE** |
| :--- | :--- | :--- | :---: | :---: |
| **Dual-Condition** (Table 2) | Heart / PBMC / Lung | WD $\downarrow$ | 12.57 / 11.38 / 13.89 | **8.30 / 5.37 / 4.37** |
| **5-Condition Unseen** (Table 3) | Lung Cancer (held-out) | WD $\downarrow$ | 5.29 *(scDiffusion)* | **4.63** (`4.42` in v0.2.0) |
| **Perturbation LOO** (Table 5) | PBMC IFN-$\beta$ (7 types) | PCC / $R^2$ $\uparrow$ | 0.94 / 0.84 *(scGEN)* | **0.96 / 0.86** |
| **Batch Correction** (Table 4) | Lung / Heart / PBMC | scIB $\uparrow$ | 0.78 / **0.81** / 0.82 | **0.81** / *0.80* / **0.83** |
| **Training Speed** (RTX 3090) | Heart (19,112 genes) | Time ($K=3200$) | 2,391.2 min ($K=1$) | **12.5 min (191×)** |

<details>
<summary><strong>Full Benchmark Tables & Qualitative Figures (Tables 2–5 & Efficiency)</strong></summary>

#### Dual-Condition Generation (`batch` + `cell_type`)

| Method | Heart WD $\downarrow$ | Heart MMD $\downarrow$ | PBMC WD $\downarrow$ | PBMC MMD $\downarrow$ | Lung WD $\downarrow$ | Lung MMD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| scVI | 19.18 | 1.19 | 17.75 | 0.95 | 22.20 | 2.27 |
| CFGen | *12.57* | *0.66* | 17.41 | 0.65 | 28.02 | 1.76 |
| scDiffusion | 20.82 | 0.94 | *11.38* | *0.48* | *13.89* | *1.71* |
| **SAVE** | **8.30** | **0.63** | **5.37** | **0.29** | **4.37** | **1.14** |

<p align="center"><img src="docs/assets/cond_gen_heart.png" width="94%" alt="Dual-Condition UMAP on Heart" /></p>

#### 5-Condition Generation & Unseen Extrapolation (Lung Cancer)

| Method | Seen WD $\downarrow$ | Seen MMD $\downarrow$ | Unseen WD $\downarrow$ | Unseen MMD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: |
| CFGen | 16.94 ± 4.19 | 1.49 ± 1.80 | 23.67 ± 3.08 | 2.76 ± 2.64 |
| scDiffusion | *5.27 ± 2.14* | *1.06 ± 1.59* | *5.29 ± 2.03* | **1.87 ± 2.31** |
| **SAVE** | **3.10 ± 0.96** | **1.06 ± 1.48** | **4.63 ± 0.95** | *2.11 ± 2.11* |

<p align="center"><img src="docs/assets/multi_cond_lung.png" width="94%" alt="5-Condition Generation on Lung Cancer" /></p>

#### Out-of-Sample Perturbation Prediction (PBMC IFN-$\beta$, PCC $\uparrow$ / $R^2$ $\uparrow$)

| Method | CD8T | CD14+Mono | FCGR3A+Mono | B | CD4T | Dendritic | NK | Average |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| control | 0.94 / 0.88 | 0.75 / 0.32 | 0.78 / 0.38 | 0.91 / 0.81 | 0.94 / 0.87 | 0.79 / 0.51 | 0.93 / 0.84 | 0.86 / 0.66 |
| scDisInFact | 0.85 / 0.43 | 0.77 / 0.47 | 0.71 / 0.43 | 0.84 / 0.45 | 0.85 / 0.43 | 0.76 / 0.47 | 0.79 / 0.44 | 0.80 / 0.45 |
| MFM | 0.78 / 0.60 | 0.77 / 0.53 | 0.56 / 0.08 | 0.70 / 0.49 | 0.70 / 0.49 | 0.72 / 0.51 | 0.72 / 0.51 | 0.71 / 0.46 |
| trVAE | *0.98* / 0.96 | 0.82 / 0.39 | 0.83 / 0.32 | 0.90 / 0.78 | **0.97** / *0.94* | 0.83 / 0.46 | **0.97** / **0.92** | 0.90 / 0.68 |
| scGEN | 0.96 / 0.88 | *0.95* / 0.80 | **0.93** / **0.77** | *0.91* / *0.83* | 0.92 / 0.85 | **0.96** / **0.89** | 0.93 / 0.84 | *0.94* / *0.84* |
| CellOT | **0.99** / **0.97** | **0.99** / **0.98** | 0.77 / 0.02 | 0.95 / 0.89 | **0.97** / *0.94* | **0.96** / *0.88* | *0.96* / *0.90* | *0.94* / 0.80 |
| **SAVE** | *0.98* / **0.97** | *0.97* / *0.89* | *0.91* / *0.53* | **0.97** / **0.94** | *0.96* / **0.97** | **0.96** / 0.81 | *0.96* / *0.90* | **0.96** / **0.86** |

<p align="center"><img src="docs/assets/perturb_pbmc_ifn.png" width="94%" alt="Perturbation Prediction UMAP and DEG Violin Plots" /></p>

#### Zero-Shot Batch Effect Correction (scIB $\uparrow$)

| Method | Lung Bio | Lung Batch | Lung scIB | Heart Bio | Heart Batch | Heart scIB | PBMC Bio | PBMC Batch | PBMC scIB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Scanorama | *0.70* | 0.88 | 0.77 | 0.72 | 0.82 | 0.76 | 0.71 | 0.93 | 0.80 |
| Harmony | 0.65 | **0.93** | 0.76 | **0.76** | **0.89** | **0.81** | 0.71 | **0.95** | 0.80 |
| scVI | 0.58 | 0.83 | 0.68 | 0.66 | 0.81 | 0.72 | 0.47 | 0.78 | 0.59 |
| trVAE | 0.69 | 0.90 | *0.78* | 0.75 | 0.83 | 0.78 | **0.75** | 0.91 | *0.82* |
| **SAVE** | **0.73** | **0.93** | **0.81** | **0.76** | *0.86* | *0.80* | **0.75** | **0.95** | **0.83** |

#### Block Size Scaling & Ablation (Heart, 19,112 genes, RTX 3090)

| Block Size ($K$) | Blocks ($L$) | Train Time | Speedup | Heart WD $\downarrow$ | Heart MMD $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `1` (gene-level) | 19,112 | 2,391.2 min | 1.0× | — | — |
| `1600` | 12 | 16.4 min | 146× | 9.64 | 0.65 |
| **`3200` (default)** | **6** | **12.5 min** | **191×** | **8.30** | **0.63** |
| `5600` | 4 | 9.0 min | 266× | 8.41 | 0.63 |

> Removing Gene Block Attention degrades Heart generation from WD **8.30** / MMD **0.63** to **8.89** / **0.65**.

</details>

<details>
<summary><strong>Biological Interpretability (Pathway Attention Heatmap)</strong></summary>

<p align="center"><img src="docs/assets/block_attention_heatmap.png" width="88%" alt="Condition-Modulated Block Attention Heatmap" /></p>

- **Cardiomyocytes** consistently attend to **Block 1** (Fatty Acid $\beta$-Oxidation) across batches.
- **Endothelial cells & fibroblasts** shift attention to **Block 4** (GPCR Signaling) and **Block 3** (Plasma Membrane Localization).
- **Block 2** (non-specific background) is universally suppressed across conditions.

</details>

<details>
<summary><strong>v0.2.0 Speedups & Memory Benchmarks (vs. v1 Blackwell G4)</strong></summary>

| Benchmark | VAE Train | FM Train | Generation | Total | Quality (`v1` → **`v0.2.0`**) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Lung Cancer** (114.7k cells, 5 conds · A100) | **2.03×** | **2.11×** | **8.43×** | **2.27×** | Unseen WD `5.39` → **`4.42`**, $R^2$ `0.647` → **`0.698`** |
| **Dentate Gyrus** (14.6k cells · A100) | **1.68×** | **3.59×** | **1.88×** | **2.48×** | WD `8.08` → **`8.11`**, PCC **`0.991`** |
| **PBMC3K** (2.1k cells · A100) | **1.29×** | **2.42×** | **3.71×** | **1.87×** | WD `12.76` → **`12.74`**, PCC `0.943` → **`0.948`** |
| **Tabula Muris** (196.3k × 22.4k · L4 / 52 GB RAM) | Bounded RAM | — | — | 52 GB | WD `10.65` → **`10.21`**, $R^2$ `0.952` → **`0.959`** |

All **10/10** ICLR 2026 benchmarks passed with zero regressions (`0.0` GPU reload diff). See [`results/iclr2026_v2_colab_validation.json`](results/iclr2026_v2_colab_validation.json) and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for complete Tables 1–5 breakdowns.

</details>

## Reproduction & Repository

Reproduce all five paper tables (**Tables 1–5**) in [Google Colab](https://colab.research.google.com/github/fdu-wangfeilab/sc-save/blob/main/notebooks/SAVE_ICLR2026_Reproduce_Colab.ipynb) or locally:

```bash
sc-save reproduce --tasks all --data-root ./data --output-root ./outputs/iclr2026 --gpu-workers auto --cpu-workers auto --device 0
```

See **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)** for dataset URLs, hyperparameters, standalone `examples/` scripts, and full v1 ([`iclr2026_colab_repro.json`](results/iclr2026_colab_repro.json)) vs. v0.2.0 ([`iclr2026_v2_colab_validation.json`](results/iclr2026_v2_colab_validation.json)) validation tables, and [`CHANGELOG.md`](CHANGELOG.md) for release notes.

<details>
<summary><strong>Repository Layout</strong></summary>

```text
src/sc_save/          Core v0.2.0 package (config, data, nn, training, model, eval, workflows, cli)
src/sc_save_public/   Backward-compatible v1 shims
examples/             Standalone task scripts & ICLR 2026 orchestrator
notebooks/            Quickstart tutorial & Colab reproduction notebook
results/              Verified ICLR 2026 Colab validation JSONs (v1 & v0.2.0)
tests/                Unit, parity & API tests
docs/assets/          Paper figures & overview preview
REPRODUCIBILITY.md    Full ICLR 2026 reproduction guide & Tables 1–5
CHANGELOG.md          Release history
```

</details>

## Citation

```bibtex
@inproceedings{li2026save,
  title     = {{SAVE}: A Generalizable Framework for Multi-Condition Single-Cell Generation with Gene Block Attention},
  author    = {Jiahao Li and Jiayi Dong and Peng Ye and Xiaochi Zhou and Haohai Lu and Fei Wang},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=l7QEoK4uDP}
}
```

Released under the [MIT License](LICENSE) · Maintained by [Jiahao Li](https://argonx.dev) ([@l1jiahao](https://github.com/l1jiahao)).
