# Reaction-diffusion pattern analysis

Code and data for a thesis on latent representations of Gray-Scott patterns. The original thesis is in [`monografia.pdf`](monografia.pdf).

## Project layout

- `src/`: simulation, ZIP dataset loading, CNN models, clustering, photo processing, and plotting helpers. Functions have typed parameters and returns.
- `notebooks/`: the 12 analysis steps, in execution order.
- `data/dataset_final.zip`: 2,880 labeled 64×64 images. The notebooks read directly from this ZIP.
- `data/animals/`: six source photos; `data/rembg_cache/` contains their background masks.
- `models/`: the CNN and leave-one-class-out models used by later notebooks.
- `results/`: generated tables, figures, and caches; excluded from Git.

## Notebooks

| Step | Notebook | Purpose |
|---|---|---|
| 01 | [Gray-Scott simulation](notebooks/01_gray_scott_simulation.ipynb) | Simulate patterns and inspect the labeled dataset |
| 02 | [CNN training](notebooks/02_cnn_training.ipynb) | Train and evaluate the multitask CNN |
| 03 | [Fisher and nearest centroid](notebooks/03_fisher_nearest_centroid.ipynb) | Measure class separation and refine ratio classes |
| 04 | [Leave-one-class-out](notebooks/04_leave_one_class_out.ipynb) | Analyze class absorption |
| 05 | [Experimental sets](notebooks/05_experimental_sets.ipynb) | Simulate six reaction parameter pairs |
| 06 | [Embedding K-Means](notebooks/06_embedding_kmeans.ipynb) | Cluster CNN embeddings |
| 07 | [Prediction K-Means](notebooks/07_prediction_kmeans.ipynb) | Cluster predicted ratio and scale |
| 08 | [Density clustering](notebooks/08_density_clustering.ipynb) | Compare DBSCAN and HDBSCAN |
| 09 | [Pretrained models](notebooks/09_pretrained_models.ipynb) | Compare VGG16 and DINOv3 embeddings |
| 10 | [Animal photos with CNN](notebooks/10_animal_photos_cnn.ipynb) | Analyze photo patches with the CNN |
| 11 | [Animal photos with ConvNeXt](notebooks/11_animal_photos_convnext.ipynb) | Analyze photo patches with DINOv3 ConvNeXt |
| 12 | [Embedding U shape](notebooks/12_u_shape.ipynb) | Explore the shape of the CNN embedding |

Each notebook starts with `SHOW: set[str]`. Set it to a listed section name to display that result, `set()` to hide output, or `{"*"}` to display everything. Notebooks with repeated figures also expose `SELECTED_PAIR`, `SELECTED_MODEL`, `SELECTED_PHOTO`, and related selectors. Computation and file creation do not depend on display selection.

## Run

Use Python 3.12. Install dependencies with `uv sync --all-extras`, then open the notebooks with `uv run jupyter notebook` and execute them in order. Source notebooks contain no saved outputs, so they stay small and readable.

## Reproducibility notes

Gray-Scott simulation uses fixed seeds. Trained neural networks can produce different metrics across machines and training runs. The split in this repository sorts ZIP member names before applying seed 42; the original Colab environment used Google Drive file order. The cached background masks for the six animal photos are included to keep patch extraction repeatable.