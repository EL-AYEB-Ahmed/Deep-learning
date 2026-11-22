## Setup

Install uv if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then create the environment from the lockfile:

```bash
uv sync
```

## Usage

Copy the sample config and edit it:

```bash
cp config-sample.yaml config.yaml
```

Train locally:

```bash
uv run python -m projet_dl.main config.yaml train
```

Run the model test functions (from `src/projet_dl/models/__main__.py`):

```bash
uv run python -m projet_dl.models
```

## Training on the DCE cluster

```bash
uv run --no-project submit-slurm.py config.yaml [nruns]
```

SLURM outputs go into `logslurms/`.

## Data

On the DCE the dataset can be found in `/mounts/datasets/datasets/2026-iNaturalist`:

- `train/`: training images
- `test/`: test images
