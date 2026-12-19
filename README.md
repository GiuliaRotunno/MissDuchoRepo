# MissDucho

<img src="docs/source/img/missducho_overview.png" alt="Overview of MissDucho" width="800">

This is the official GitHub repository for the paper "_MissDucho: A Comprehensive Framework to Handle Missing Modalities in Multimodal Recommendation_".

MissDucho extends [Ducho](https://github.com/sisinflab/Ducho), our framework for the extraction of multimodal features in recommendation, so that **feature extraction and missing-modality imputation run in a single pipeline**. Given item embeddings where the visual and/or textual modality of some items is missing, MissDucho reconstructs them with 15 imputation methods and saves the result in a format that can be plugged into existing multimodal recommendation frameworks, such as [Elliot](https://github.com/sisinflab/elliot) and [MMRec](https://github.com/enoche/MMRec).

## Table of contents

- [What is MissDucho](#what-is-missducho)
- [Imputation methods](#imputation-methods)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Try MissDucho](#try-missducho)
- [Use MissDucho](#use-missducho)
  - [Configuration file](#configuration-file)
  - [Real-world scenario](#real-world-scenario)
  - [Controlled scenario](#controlled-scenario)
  - [Method parameters](#method-parameters)
  - [Input files](#input-files)
  - [Outputs](#outputs)
  - [Run the pipeline](#run-the-pipeline)
  - [Hyperparameter search](#hyperparameter-search)
- [Reproducing the benchmark of the paper](#reproducing-the-benchmark-of-the-paper)
- [Data](#data)
- [Third-party code](#third-party-code)
- [Current limitations](#current-limitations)
- [The team](#the-team)
- [Cite us](#cite-us)

## What is MissDucho

Multimodal recommender systems enrich the representation of users and items with content such as product images and descriptions. In real-world catalogues, however, this content is often incomplete: an image may be corrupted or unavailable, a description may be empty or too noisy to be used. Missing modalities can be handled either *during* the training of the recommender, with solutions tied to the specific model they were designed for, or *before* it, by imputing the missing features as a model-agnostic pre-processing step. MissDucho addresses the second family, whose few existing implementations are scattered across different codebases, data formats, and experimental protocols.

MissDucho keeps the modular architecture of Ducho (the Dataset, Extractor, and Runner modules, driven by a YAML configuration file) and adds a fourth core module, the **Imputator**. With it you can:

- choose among **15 imputation methods** from three families: traditional, graph-based, and deep learning-based (see [Imputation methods](#imputation-methods));
- impute in two modes: **unimodal**, where the missing features of a modality are reconstructed from the available features of the same modality across items, and **crossmodal**, where they are reconstructed from the features of the other modality of the same item;
- work in two scenarios: a **real-world** one, where modalities are actually missing and must be imputed before training the recommender, and a **controlled** one, where missingness is simulated on a complete dataset (missing completely at random) and the **reconstruction error** of each method is measured against the ground truth;
- run the imputation **right after the extraction** or as a **standalone step** on embeddings that are already available;
- describe the whole pipeline in a **YAML configuration file** that preserves the structure of Ducho's, so existing Ducho configurations keep working.

As shown in the figure above, the configuration file triggers the Runner (1), which launches an optional extraction phase (2, 3) and/or the imputation phase (4). The resulting item embeddings, both extracted and imputed (5), are then fed to any multimodal recommender system (6).

## Imputation methods

| Family | `method_name` | Mode | In a nutshell |
|---|---|---|---|
| Traditional | `zeros` | unimodal | All-zeros vector. |
| | `random` | unimodal | Vector of values sampled from a standard normal distribution. |
| | `mean` | unimodal | Average of the available embeddings of the same modality. |
| Graph-based | `neighmean` | unimodal | Average of the embeddings of the one-hop neighbors of the item. |
| | `featprop` | unimodal | Multi-hop propagation of the available features over the normalized item-item graph. |
| | `perspagerank` | unimodal | Feature propagation where the item-item matrix is normalized through personalized PageRank. |
| | `heat` | unimodal | Feature propagation where the item-item matrix is normalized through heat diffusion. |
| Deep learning-based | `autoenc` | crossmodal | Autoencoder (MLP encoder and decoder) that maps one modality into the other. |
| | `varautoenc` | crossmodal | Variational autoencoder with the same cross-modal objective. |
| | `graphautoenc` | crossmodal | Autoencoder whose encoder is a graph convolutional network on the item-item graph. |
| | `vargraphautoenc` | crossmodal | Variational graph autoencoder adapted to cross-modal reconstruction. |
| | `vigan` | crossmodal | Cycle-consistent GAN refined by a multimodal denoising autoencoder. |
| | `smil` | crossmodal | Bayesian meta-learning that perturbs the latent space of the available modality. |
| | `mmin` | crossmodal | Cascade of residual autoencoders trained with a cycle-consistency loss. |
| | `dicmor` | crossmodal | Normalizing flows that keep the distributions of the two modalities consistent. |

A few notes on how the methods behave:

- Graph-based methods rely on the **item-item co-occurrence graph**, where two items are connected if they have been interacted with by the same users. The graph is built from the user-item interactions (`train_path`) and sparsified by keeping the `top_k` neighbors of each item. If no neighbor of an item has an available embedding, the average embedding of the modality is used as a fallback.
- Deep learning-based methods are trained on the items for which both modalities are available, and then used in inference to reconstruct the missing modality from the available one. If an item misses both modalities, the average embedding of the modality is used as a fallback.

The code in `ducho/imputation` re-implements or adapts the following works to pre-extracted feature vectors and to the interface of the Imputator module:

- **Graph-based methods and (graph) autoencoders** build on the code released with: D. Malitesta, E. Rossi, C. Pomo, T. Di Noia, F. D. Malliaros. *Do We Really Need to Drop Items with Missing Modalities in Multimodal Recommendation?* CIKM 2024 ([arXiv:2408.11767](https://arxiv.org/abs/2408.11767), [code](https://github.com/sisinflab/Graph-Missing-Modalities)), and *Training-free Graph-based Imputation of Missing Modalities in Multimodal Recommendation*. IEEE TKDE, 2026 ([arXiv:2602.17354](https://arxiv.org/abs/2602.17354), [code](https://github.com/danielemalitesta/Graph-Missing-Modalities-TKDE)). `featprop` is inspired by feature propagation on graphs (E. Rossi et al., LoG 2022), while `perspagerank` and `heat` adopt the personalized PageRank and heat diffusion formulations (J. Klicpera et al., NeurIPS 2019; R. Kondor and J. D. Lafferty, ICML 2002).
- **`vargraphautoenc`**: T. N. Kipf, M. Welling. *Variational Graph Auto-Encoders*. 2016 ([arXiv:1611.07308](https://arxiv.org/abs/1611.07308)).
- **`vigan`**: C. Shang, A. Palmer, J. Sun, K. Chen, J. Lu, J. Bi. *VIGAN: Missing View Imputation with Generative Adversarial Networks*. IEEE BigData 2017 ([code](https://github.com/chaoshangcs/VIGAN)).
- **`smil`**: M. Ma, J. Ren, L. Zhao, S. Tulyakov, C. Wu, X. Peng. *SMIL: Multimodal Learning with Severely Missing Modality*. AAAI 2021 ([code](https://github.com/deep-real/SMIL)).
- **`mmin`**: J. Zhao, R. Li, Q. Jin. *Missing Modality Imagination Network for Emotion Recognition with Uncertain Missing Modalities*. ACL/IJCNLP 2021 ([code](https://github.com/AIM3-RUC/MMIN)).
- **`dicmor`**: Y. Wang, Z. Cui, Y. Li. *Distribution-Consistent Modal Recovering for Incomplete Multimodal Learning*. ICCV 2023 ([code](https://github.com/mdswyz/DiCMoR)).

## Repository structure

```
MissDuchoRepo
├── ducho/                        # the framework
│   ├── imputation/               # the 15 imputation methods (Imputator module)
│   ├── internal/father_classes/  # base classes, including ImputatorFather
│   ├── multimodal/               # Dataset and Extractor modules for each modality
│   ├── runner/Runner.py          # MultimodalFeatureExtractor and MultimodalFeatureImputator
│   └── config/Config.py          # parsing and validation of the configuration file
├── config/                       # default configuration and guide to the extraction settings
├── demos/
│   ├── demo_paper/               # controlled scenario: simulated missingness and reconstruction errors
│   └── demo_elliot/              # real-world scenario: imputation of actually missing modalities
├── grid_search.py                # hyperparameter search for the graph-based methods
├── grid_search_crossmodal.py     # hyperparameter search for graphautoenc and vargraphautoenc
├── run.py                        # entry point: runs the extraction and/or the imputation
├── Graph-Missing-Modalities/     # third-party code: recommendation with Elliot
├── MMRec/                        # third-party code: recommendation with MMRec, plus our results
└── docs/                         # Sphinx documentation inherited from Ducho
```

## Installation

Clone the repository and install the dependencies:

```sh
git clone https://github.com/GiuliaRotunno/MissDuchoRepo.git
cd MissDuchoRepo
pip install -r requirements.txt
```

`requirements.txt` pins `torch==2.1.2` and `tensorflow==2.14.0`, which require Python 3.9 to 3.11, and installs PyTorch and the PyG extensions used by the Imputator module (`torch_scatter`, `torch_sparse`) from the wheel indexes for CUDA 11.8. For another CUDA version or for the CPU-only build, change `cu118` in the two index lines at the top of the file (see the [PyG installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html)).

Some remarks:

- Unless otherwise stated, the commands in this README are run from the root of the repository, since the default configuration (`./config/config.yml`) and the logs (`./local/logs/`) are resolved from there.
- The Docker and Google Colab files (`Dockerfile`, `docker-compose.yml`, `requirements_docker.txt`, `requirements_colab.txt`) are inherited from Ducho and still set up the original framework, without the Imputator module.
- The recommendation frameworks in `Graph-Missing-Modalities` and `MMRec` have their own `requirements.txt` and `requirements_torch_geometric.txt`.

## Try MissDucho

Two demos cover the two scenarios supported by the framework. Both apply all 15 methods to visual (ResNet50) and textual (Sentence-BERT) embeddings, and expect their data under `./local/data/` (see [Data](#data)).

| Demo | Scenario | What it does | Command |
|---|---|---|---|
| [`demos/demo_paper`](demos/demo_paper) | controlled | Extracts the features of a complete dataset, masks 10% of the items for each modality, imputes them, and reports the reconstruction errors. | `PYTHONPATH=. python demos/demo_paper/run.py` |
| [`demos/demo_elliot`](demos/demo_elliot) | real-world | Starting from embeddings that are already extracted, imputes the items listed in `missing_visual.tsv` and `missing_textual.tsv`. | `PYTHONPATH=. python demos/demo_elliot/run.py` |

## Use MissDucho

### Configuration file

MissDucho extends the configuration file of Ducho with an `imputation` key, to be placed after the dataset path, the list of GPUs, and the (optional) extraction settings:

```yaml
dataset_path: <path_to_the_dataset_folder>
gpu_list: <gpu_ids>     # -1 for CPU

# optional extraction phase, as in Ducho
visual: ...
textual: ...

# imputation phase
imputation:
  unimodal:
    visual|textual:
      input_path: <folder_with_the_embeddings>
      output_path: <folder_for_the_imputed_embeddings>
      complete_output_path: <folder_for_the_completed_embeddings>    # optional
      methods: [ { method_name: <method_name>, <parameters> }, ... ]
  crossmodal:
    visual_textual:
      input_path: { visual: <folder>, textual: <folder> }
      output_path: { visual: <folder>, textual: <folder> }
      complete_output_path: { visual: <folder>, textual: <folder> }  # optional
      methods: [ { method_name: <method_name>, <parameters> }, ... ]
```

Keep in mind that:

- all paths are relative to `dataset_path`;
- `input_path` is the folder with the embeddings to impute. It can simply be the `output_path` of the extraction (e.g., `extracted/visual_embeddings`): the embeddings are then read from the sub-folder that Ducho creates for the backend, model, and layer. If several models or layers have been extracted, point it to the specific one (e.g., `extracted/visual_embeddings/torch/ResNet50/avgpool`);
- `complete_output_path` is optional: when it is set, MissDucho also saves the completed embeddings, i.e., the available ones together with the imputed ones (see [Outputs](#outputs));
- the GPUs can be set with either `gpu_list` or `gpu list` (the spelling used by Ducho);
- the extraction settings are documented in this [guide](config/README.md) and in the [documentation of Ducho](https://ducho.readthedocs.io/en/latest/).

The same file supports both scenarios, depending on how the missing items are specified for each method.

### Real-world scenario

The dataset is actually incomplete, and the missing embeddings must be imputed before training the recommender. Each method receives a file with the IDs of the items whose modality is missing (such as the `missing_visual.tsv` and `missing_textual.tsv` files written by `demos/demo_paper/prepare_dataset.py`): `missing_file` in the unimodal mode, `missing_visual_file` and `missing_textual_file` in the crossmodal one. In the example below, after the extraction phase, the missing visual embeddings are imputed with `zeros` and the missing textual embeddings with `neighmean`, and the completed embeddings of both modalities are saved to be fed to the recommender:

```yaml
dataset_path: ./local/data/my_dataset
gpu_list: 0

visual:
  items:
    input_path: images
    output_path: extracted/visual_embeddings
    model: [
      { model_name: ResNet50, output_layers: avgpool, reshape: [224, 224],
        preprocessing: zscore, backend: torch, batch_size: 32 }
    ]

textual:
  items:
    input_path: meta.tsv
    output_path: extracted/textual_embeddings
    item_column: asin
    text_column: description
    model: [
      { model_name: sentence-transformers/all-mpnet-base-v2, output_layers: 1,
        clear_text: False, backend: sentence_transformers, batch_size: 32 }
    ]

imputation:
  unimodal:
    visual:
      input_path: extracted/visual_embeddings
      output_path: imputed/visual_embeddings
      complete_output_path: completed/visual_embeddings
      methods: [
        { method_name: zeros, missing_file: missing_visual.tsv }
      ]
    textual:
      input_path: extracted/textual_embeddings
      output_path: imputed/textual_embeddings
      complete_output_path: completed/textual_embeddings
      methods: [
        { method_name: neighmean, missing_file: missing_textual.tsv, train_path: reviews.tsv, top_k: 50 }
      ]
```

### Controlled scenario

The dataset is complete, and missingness is simulated to evaluate the imputation methods. Instead of the list of missing items, each method receives the list of all items (`items_file`), one or more missingness percentages (`missing_percentage` in the unimodal mode, `missing_percentage_visual` and `missing_percentage_textual` in the crossmodal one), and a random `seed`. At runtime, MissDucho masks the items uniformly at random (i.e., under the MCAR setting, and independently for each modality in the crossmodal mode), imputes them, and compares the imputed embeddings with the original ones. In the example below, textual embeddings are imputed with `heat` at three missingness levels, and both modalities with `autoenc` at 10% of missingness:

```yaml
dataset_path: ./local/data/my_dataset
gpu_list: 0

imputation:
  unimodal:
    textual:
      input_path: extracted/textual_embeddings
      output_path: imputed/textual_embeddings
      methods: [
        { method_name: heat, missing_percentage: [0.1, 0.5, 0.9], items_file: items.tsv, seed: 42,
          train_path: reviews.tsv, top_k: 50, layers: 5, time: 5.0 }
      ]
  crossmodal:
    visual_textual:
      input_path: { visual: extracted/visual_embeddings, textual: extracted/textual_embeddings }
      output_path: { visual: imputed/visual_embeddings, textual: imputed/textual_embeddings }
      methods: [
        { method_name: autoenc, missing_percentage_visual: [0.1], missing_percentage_textual: [0.1],
          items_file: items.tsv, seed: 42 }
      ]
```

In the crossmodal mode, `missing_percentage_visual` and `missing_percentage_textual` must have the same length, as they are read in pairs.

### Method parameters

Besides the parameters that identify the missing items, each method accepts the following ones. When a parameter is left out, MissDucho logs a warning and uses the default value.

| Method | Parameters (default value) |
|---|---|
| all methods | `seed` (42) |
| `neighmean` | `train_path` (required), `top_k` (20) |
| `featprop` | `train_path` (required), `top_k` (10), `layers` (1) |
| `perspagerank` | `train_path` (required), `top_k` (10), `layers` (1), `alpha` (0.1) |
| `heat` | `train_path` (required), `top_k` (10), `layers` (1), `time` (5.0) |
| `autoenc` | `num_epochs` (1000), `learning_rate` (0.01), `batch_size` (32) |
| `varautoenc` | `num_epochs` (1000), `learning_rate` (0.01), `batch_size` (32), `beta_visual` (0.01), `beta_textual` (1.0) |
| `graphautoenc` | `train_path` (required), `top_k` (20), `num_epochs` (1000), `learning_rate` (1e-4), `batch_size` (32) |
| `vargraphautoenc` | `train_path` (required), `top_k` (20), `num_epochs` (1000), `learning_rate` (1e-4), `batch_size` (32), `beta_visual` (1e-3), `beta_textual` (1e-3) |
| `vigan` | `num_epochs_cyclegan` (5), `num_epochs_ae` (5), `num_epochs_joint` (40), `learning_rate` (2e-4), `batch_size` (64), `beta1` (0.5), `lambda_A` (10.0), `lambda_B` (10.0), `lambda_idt` (0.5), `lambda_C` (1.0), `lambda_D` (1.0), `n_iter_G` (2), `n_iter_D` (1) |
| `smil` | `num_epochs` (60), `learning_rate` (1e-3), `batch_size` (32), `alpha` (1.0), `beta` (1.0) |
| `mmin` | `num_epochs` (100), `learning_rate` (2e-4), `batch_size` (128), `n_blocks` (3), `dropout` (0.3), `mse_weight` (1.0), `cycle_weight` (1.0) |
| `dicmor` | `num_epochs` (8), `learning_rate` (1e-4), `batch_size` (128), `log_p_weight` (0.1), `n_flow` (32), `n_block` (1), `rcan_blocks` (20) |

For the graph-based methods, `top_k` is the number of neighbors kept for each item in the item-item graph, `layers` the number of propagation layers, `alpha` the teleport probability of personalized PageRank, and `time` the diffusion time of the heat kernel.

### Input files

| File | Key in the configuration file | Format |
|---|---|---|
| Embeddings | `input_path` | One `<item_id>.npy` file per item, as saved by Ducho. |
| User-item interactions | `train_path` | Tab-separated, no header: user ID in the first column, item ID in the second one. |
| Missing items | `missing_file`, `missing_visual_file`, `missing_textual_file` | One item ID per line, no header. |
| All items | `items_file` | Tab-separated, with a header that contains the column `item_name`. |

### Outputs

For each method, MissDucho saves the embeddings of the imputed items, one `<item_id>.npy` file per item:

```
<dataset_path>
├── <output_path>/<method_name>/<item_id>.npy                 # real-world scenario
├── <output_path>/<method_name>/<percentage>/<item_id>.npy    # controlled scenario
├── <complete_output_path>/<method_name>/...                  # completed embeddings (optional)
└── IMPUTATION_SUMMARY.txt
```

- The folders in `output_path` contain the imputed embeddings only.
- When `complete_output_path` is set, MissDucho also saves, for each method (and for each missingness percentage in the controlled scenario), the completed embeddings: the available embeddings together with the imputed ones, all with the same shape and type, ready to be fed to the recommender. In the controlled scenario, the masked items come with their imputed embeddings.
- `IMPUTATION_SUMMARY.txt` has one section for each mode and modality of the configuration file and lists, for each method, the items that have been imputed. In the controlled scenario, it also reports the reconstruction errors, measured as the mean squared error (MSE) and the cosine similarity between imputed and original embeddings, with a summary table that compares all the methods at each missingness level.
- The log of each run is saved in `./local/logs/`.

### Run the pipeline

Once the configuration file is ready, run:

```sh
python run.py --config=<path_to_config_file> [--additional_argument=value ...]
```

The Runner launches the extraction phase and/or the imputation phase, depending on the settings found in the configuration file. As in Ducho, the additional arguments override entries of the configuration file and come in the form `key1.key2.key3` (e.g., `--imputation.unimodal.visual.output_path=<path>`).

The same pipeline can be launched from Python, as done in the demos:

```python
from ducho.runner.Runner import MultimodalFeatureExtractor, MultimodalFeatureImputator

config = './path/to/config.yml'

# extraction phase (skipped if the configuration file has no extraction settings)
MultimodalFeatureExtractor(config_file_path=config).execute_extractions()
# imputation phase (skipped if the configuration file has no imputation settings)
MultimodalFeatureImputator(config_file_path=config).execute_imputations()
```

### Hyperparameter search

Two scripts explore the hyperparameters of the methods that depend on the item-item graph, by simulating 20% of missingness and ranking the configurations by reconstruction MSE:

- `grid_search.py` for `neighmean`, `featprop`, `perspagerank`, and `heat` (`top_k` and `layers`);
- `grid_search_crossmodal.py` for `graphautoenc` and `vargraphautoenc` (`top_k`).

The dataset paths, the method, and the modality are set at the bottom of each script. After editing them, run:

```sh
python grid_search.py
python grid_search_crossmodal.py
```

## Reproducing the benchmark of the paper

The paper compares all the imputation methods in terms of both reconstruction error and recommendation accuracy:

| | Setting |
|---|---|
| Datasets | Four categories of the Amazon Reviews dataset: Baby, Beauty, Office (Office Products), and Sports (Sports & Outdoors) |
| Features | Visual: ResNet50 (`avgpool`, 2048 dimensions). Textual: Sentence-BERT (`all-mpnet-base-v2`, 768 dimensions) |
| Missingness | 10% for all methods and datasets; 10%, 50%, and 90% for a selection of methods (`mean`, `heat`, `autoenc`, `vigan`, `mmin`) and datasets |
| Recommenders | VBPR and MGCN (run in Elliot), LGMRec and PGL (run in MMRec) |
| Metrics | Reconstruction: MSE and cosine similarity. Recommendation: Recall@20 and nDCG@20 |

Two findings stand out: a lower reconstruction error does not necessarily lead to better recommendations, and graph-based imputations are almost always among the best choices for the recommenders that propagate information over a graph.

### 1. Datasets

`demos/demo_paper/prepare_dataset.py` downloads the 5-core reviews and the metadata of an Amazon category, keeps the items that come with both a description and an image, downloads the images, and saves `meta.tsv`, `reviews.tsv`, `images/`, `missing_visual.tsv`, and `missing_textual.tsv` under `./local/data/demo_paper/<dataset>`. Select the category through the `folder` and `name` variables in the script, then run:

```sh
python demos/demo_paper/prepare_dataset.py
```

The controlled scenario also needs the list of all items (`items.tsv`), which can be derived from `meta.tsv`. For instance, for Sports:

```python
import pandas as pd

folder = './local/data/demo_paper/sports'
meta = pd.read_csv(f'{folder}/meta.tsv', sep='\t')
meta[['asin']].rename(columns={'asin': 'item_name'}).to_csv(f'{folder}/items.tsv', sep='\t', index=False)
```

### 2. Extraction, imputation, and reconstruction errors

`demos/demo_paper/config.yml` is a complete configuration (extraction and all 15 methods) for Sports at 10% of missingness. Change `dataset_path`, the missingness percentages, and the hyperparameters below to cover the other settings, then run the demo:

```sh
PYTHONPATH=. python demos/demo_paper/run.py
```

| Datasets | `top_k` | `layers` | `alpha` (`perspagerank`) | `time` (`heat`) |
|---|---|---|---|---|
| Baby, Office | 50 | 5 | 0.1 | 5.0 |
| Beauty, Sports | 100 | 10 | 0.1 | 5.0 |

For the deep learning-based methods, we mostly adopt the default settings of the original papers or official implementations, and manually adjust the remaining ones to fit our computational budget. An extensive hyperparameter search is beyond the scope of the paper, but all parameters can be explored through the configuration file.

### 3. Recommendation

The recommendation experiments start from a "missing" version of each dataset, derived from the complete one. The missing modalities are imputed with MissDucho in the real-world scenario (as in `demos/demo_elliot`), and the completed embeddings (see `complete_output_path`) are then fed to the recommender, after mapping users and items to the numeric IDs required by the recommendation framework. Since the simulated missing items differ from the ones used for the reconstruction experiments, the two sets of results are not directly comparable.

- **Elliot (VBPR and MGCN).** [`Graph-Missing-Modalities`](Graph-Missing-Modalities) contains the Elliot-based pipeline, with the implementation of the recommenders (`external/models`), the configuration files (`config_files`), and the scripts to split the data and map it to numeric IDs. Its [README](Graph-Missing-Modalities/README.md) describes the original workflow.
- **MMRec (LGMRec and PGL).** [`MMRec/MMRec`](MMRec/MMRec) expects, under `MMRec/MMRec/data/<dataset>/`, the training, validation, and test splits (`train_final_indexed.tsv`, `val_final_indexed.tsv`, `test_final_indexed.tsv`) and the complete embeddings mapped to numeric item IDs (`visual_embeddings_complete_indexed/mp<percentage>/<method_name>/` and `textual_embeddings_complete_indexed/mp<percentage>/<method_name>/`). The dataset name is set inside `create_dataset.py`, which builds the interaction file required by MMRec:

  ```sh
  cd MMRec
  python MMRec/create_dataset.py    # builds MMRec/data/<dataset>/<dataset>.inter
  cd MMRec
  python run_MMRec_new.py --data Baby --model LGMRec --method heat --mp 10
  ```

  The hyperparameter grids of the two recommenders are in `MMRec/MMRec/configs/model/LGMRec.yaml` and `MMRec/MMRec/configs/model/PGL.yaml`.

The outcomes of the MMRec experiments are included in the repository: [`MMRec/results`](MMRec/results) reports the best hyperparameters with the validation and test metrics of LGMRec and PGL for each dataset and imputation method, while `MMRec/results_folder` stores top-20 recommendation lists produced by these runs (about 600 MB of `.csv` files).

## Data

Datasets and embeddings are not included in the repository because of their size. Everything MissDucho reads or writes at runtime is under `./local/`, which is ignored by git:

```
local
├── data
│   ├── demo_paper/<dataset>      # e.g., sports
│   │   ├── images/               # one image per item
│   │   ├── meta.tsv              # item IDs, descriptions, and image URLs
│   │   ├── reviews.tsv           # user-item interactions
│   │   ├── items.tsv             # list of all items
│   │   ├── extracted/            # created by the extraction phase
│   │   ├── imputed/              # created by the imputation phase
│   │   └── IMPUTATION_SUMMARY.txt
│   └── demo_elliot/<dataset>     # e.g., beauty90
│       ├── extracted/            # embeddings of the available modalities
│       ├── missing_visual.tsv    # items with missing visual modality
│       ├── missing_textual.tsv   # items with missing textual modality
│       ├── reviews.tsv           # user-item interactions
│       └── imputed/              # created by the imputation phase
└── logs
```

The data of the recommendation experiments run in MMRec is under `MMRec/MMRec/data/`, which is also ignored by git, with one folder per dataset: `Baby`, `Beauty`, `Office`, `Sports`, and the variants `Baby50`, `Baby90`, `Beauty50`, and `Beauty90` for 50% and 90% of missing modalities.

See [Reproducing the benchmark of the paper](#reproducing-the-benchmark-of-the-paper) for how to rebuild the datasets and the embeddings from scratch.

## Third-party code

This repository includes modified copies of two external projects, used to run the recommendation experiments with the imputed embeddings.

**`Graph-Missing-Modalities`**, from [sisinflab/Graph-Missing-Modalities](https://github.com/sisinflab/Graph-Missing-Modalities) (the Elliot-based code of the CIKM 2024 paper mentioned above). Compared with the original repository (paths are relative to the folder):

- a runner and the configuration files for VBPR have been added (`run_vbpr.py`, `config_files/vbpr_Office_Products.yml`, `elliot/config/vbpr_zeros_Office_Products.yml`);
- paths and default arguments of the scripts that split the data and map it to numeric IDs have been adapted (`run_split.py`, `to_id_final.py`, `config_files/split_final_Office_Products.yml`, `run_lightgcn_sgl.py`);
- the file handler of Elliot's logger has been fixed (`elliot/config/logger_config.yml`).

**`MMRec`**, from [danielemalitesta/Graph-Missing-Modalities-TKDE](https://github.com/danielemalitesta/Graph-Missing-Modalities-TKDE) (the code of the IEEE TKDE 2026 paper mentioned above, which in turn includes Elliot and modified versions of [MMRec](https://github.com/enoche/MMRec), [MMSSL](https://github.com/HKUDS/MMSSL), and [DiffMM](https://github.com/HKUDS/DiffMM)). Compared with the original repository (paths are relative to the folder):

- `MMRec/run_MMRec_new.py` has been added to train the recommenders on the embeddings imputed with MissDucho, selected through the `--method` and `--mp` (missing percentage) arguments;
- the dataset configurations in `MMRec/configs/dataset` now cover `Baby`, `Beauty`, `Office`, `Sports`, and the 50% and 90% variants of Baby and Beauty; `MMRec/configs/overall.yaml`, `MMRec/configs/model/LGMRec.yaml`, and `MMRec/create_dataset.py` have been adapted accordingly;
- in `MMRec/models/lgmrec.py` and `MMRec/models/pgl.py`, the adjacency matrix is built without the private `_update` method of SciPy; in PGL, `sparsesvd` is replaced by `scipy.sparse.linalg.svds`;
- logging to file has been enabled (`MMRec/utils/logger.py`);
- the imputation scripts of the original repository have been removed, since the imputation is performed with MissDucho;
- the outcomes of our experiments have been added (`results`, `results_folder`).

Neither folder comes with a license file. Please refer to the original projects for their licensing terms (e.g., Elliot is released under the Apache-2.0 license, MMRec under the GPL-3.0 license).

## Current limitations

- The imputation is available for the visual and textual modalities, and the crossmodal mode for the `visual_textual` pair only.
- The deep learning-based methods assume 2048-dimensional visual embeddings and 768-dimensional textual embeddings, i.e., the ones produced by the extractors used in the paper (ResNet50 and `all-mpnet-base-v2`). The other methods infer the dimensionality from the embeddings.
- Missingness can be simulated under the MCAR setting only.

We plan to support further modalities (e.g., audio and video), crossmodal configurations beyond the visual-textual pair, and missingness scenarios beyond MCAR (e.g., popularity-dependent missingness).

## The team

MissDucho is developed by:

- Giulia Rotunno (g.rotunno8@studenti.poliba.it), Politecnico di Bari
- Daniele Malitesta (dmalitesta@luiss.it), LUISS Guido Carli University
- Claudio Pomo (claudio.pomo@poliba.it), Politecnico di Bari
- Tommaso Di Noia (tommaso.dinoia@poliba.it), Politecnico di Bari
- Fedelucio Narducci (fedelucio.narducci@poliba.it), Politecnico di Bari

MissDucho is built on top of Ducho, developed and maintained by SisInfLab, Politecnico di Bari.

## Cite us

If you use MissDucho in a scientific work, please cite our paper (the entry will be updated with the publication details as soon as they are available):

```bibtex
@misc{rotunno2026missducho,
  author       = {Giulia Rotunno and
                  Daniele Malitesta and
                  Claudio Pomo and
                  Tommaso Di Noia and
                  Fedelucio Narducci},
  title        = {MissDucho: {A} Comprehensive Framework to Handle Missing Modalities
                  in Multimodal Recommendation},
  year         = {2026},
  howpublished = {\url{https://github.com/GiuliaRotunno/MissDuchoRepo}}
}
```

Please also cite the papers of Ducho:

```bibtex
@inproceedings{DBLP:conf/www/AttimonelliDMPGD24,
  author       = {Matteo Attimonelli and
                  Danilo Danese and
                  Daniele Malitesta and
                  Claudio Pomo and
                  Giuseppe Gassi and
                  Tommaso Di Noia},
  title        = {Ducho 2.0: Towards a More Up-to-Date Unified Framework for the Extraction
                  of Multimodal Features in Recommendation},
  booktitle    = {{WWW} (Companion Volume)},
  pages        = {1075--1078},
  doi          = {10.1145/3589335.3651440},
  publisher    = {{ACM}},
  year         = {2024}
}

@inproceedings{DBLP:conf/mm/MalitestaGPN23,
  author       = {Daniele Malitesta and
                  Giuseppe Gassi and
                  Claudio Pomo and
                  Tommaso Di Noia},
  title        = {Ducho: {A} Unified Framework for the Extraction of Multimodal Features
                  in Recommendation},
  booktitle    = {{ACM} Multimedia},
  pages        = {9668--9671},
  doi          = {10.1145/3581783.3613458},
  publisher    = {{ACM}},
  year         = {2023}
}
```
