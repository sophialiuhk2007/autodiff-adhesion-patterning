# Learning Cell-Adhesion Energies with JAX Autodiff

> **Limited preview** of Summer 2026 research in the Klein Lab (Harvard Medical School). The full project
> learns adhesion energies for target structures with more than two cell types; that codebase is private
> while the work is in progress.

**Problem.** Cells sort themselves into tissues partly through differential adhesion: how strongly each pair
of cell types sticks together. Given a target multicellular arrangement, which adhesion energies produce it?
The forward direction (energies to pattern) is a stochastic simulation; the inverse direction has no closed form.

**Method.** The adhesion energies form a symmetric **J-matrix** (here 3 cell types, 6 free entries:
`J11, J12, J13, J22, J23, J33`). The simulation is written in JAX on top of
[`jax-morph`](https://github.com/fmottes/jax-morph) (Mottes and Deshpande), so a loss on the final cell configuration can be
differentiated through the whole simulation with respect to `J` and optimized by gradient descent (Optax,
exponential learning-rate decay). This preview targets one configuration: a **salt-and-pepper core** of
intermixed type-1 and type-2 cells inside a **type-3 envelope**, with a hand-designed loss for that pattern.

**Result.** Starting from a random mix of 60 cells (type ratio 1:1:4), a forward simulation with the
learned `J` moves the envelope cells outward and the core cells inward. The mean radius of each type
goes from 1.49 / 1.47 / 1.46 (types 1 / 2 / 3) to **1.08 / 1.03 / 1.81**, and the pattern loss from
-14.47 to -20.28 (from the figures in `visualizations.ipynb`).

| Initial state | After simulation with the learned `J` |
|---|---|
| ![Initial random configuration](docs/figures/initial-state.png) | ![Final configuration: type-3 cells (red) form the envelope](docs/figures/final-state.png) |

The learned `J` (run 0, 200 epochs) is `[3.20, 3.67, 0.91, 3.48, 0.80, 0.81]`: the type-1/2 core
energies (`J11, J12, J22`) end well above the energies involving type 3 (`J13, J23, J33`).

## Repository layout

```text
jax_morph/                              # differentiable cell simulation package (from jax-morph)
experiments/intermixed_envelope/
  train_logged_patterns.py              # trains J and writes logs and models
  pattern_istate_and_model.py           # initial state, trainable J model, cell-type sampling, loss
  visualizations.ipynb                  # loads a trained run, renders states, loss curves and movies
  trained_models/                       # the trained run used above
docs/figures/                           # figures used in this README
```

## Installation

Clone the repo and enter it:

```bash
git clone https://github.com/sophialiuhk2007/autodiff-adhesion-patterning.git
cd autodiff-adhesion-patterning
```

Create and activate a Python 3.10+ virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the package:

```bash
python -m pip install -e .
```

Install JupyterLab for the visualization notebook:

```bash
python -m pip install jupyterlab
```

Check the environment:

```bash
python -c "import jax, jax_md, equinox, diffrax, optax, jax_morph; print('jax-morph environment OK')"
```

## Quick Start

From the repository root, go to the experiment directory:

```bash
cd experiments/intermixed_envelope
```

The bundled trained run is already here:

```text
trained_models/
  train-pattern-opt-hyperparams.json
  train-pattern-0/
    training_progress.json
    init-pattern-0.eqx
    trained-pattern-0.eqx
    results-pattern-0.eqx
    j_parameters.json
```

This trained run uses:

```text
n_cells = 60
type_ratios = 1 1 4
w_frac = 5
w12 = 1
w33 = 1
w_media1 = w_media2 = w_media3 = 10
```

The learned `J` order is:

```text
J11, J12, J13, J22, J23, J33
```

## Use the Visualization Notebook

From the repository root, start JupyterLab from the experiment directory:

```bash
cd experiments/intermixed_envelope
jupyter lab
```

Open:

```text
visualizations.ipynb
```

For the trained run section, use:

```python
RUN_ID = 0
opt_hyper, training_log, istate, initial_model, trained_model = load_run_data_patterns(RUN_ID)
```

The loader should default to:

```python
root="trained_models"
```

To change the directory, modify the root value as shown:

```python
def load_run_data_patterns(run_id, root="trained_models"):
```

Then run the notebook cells from top to bottom. The notebook reads the trained
model from `trained_models/train-pattern-0/` and writes visualization outputs
to folders such as:

```text
pattern_forward_outputs/
trained_pattern_forward_outputs/
```

## Manual Forward Simulation in the Notebook

The notebook also has an early manual simulation cell with variables like `J`,
`N_CELLS`, `TYPE_RATIOS`, `DEFAULT_LOSS_KWARGS`, and `N_STEPS`.

For this repo, use:

```python
N_CELLS = 60
TYPE_RATIOS = np.array([1, 1, 4])
DEFAULT_LOSS_KWARGS = dict(
    shell_distance_weight=1.0,
    w12=1.0,
    w33=1.0,
    w_media1=10.0,
    w_media2=10.0,
    w_media3=10.0,
)
```

To use the bundled trained `J`, read it from:

```text
trained_models/train-pattern-0/j_parameters.json
```

For `RUN_ID = 0`, the trained `J` is:

```python
J = np.array([
    3.2010049413847446,
    3.6702796313897172,
    0.9112921368503344,
    3.4763464893202896,
    0.8043657292249345,
    0.8135481326069253,
])
```

## Rerun Training

From the repository root, regenerate the trained run used by the notebook:

```bash
cd experiments/intermixed_envelope

python train_logged_patterns.py \
  --pattern salt-pepper-shell \
  --n-opt-runs 5 --epochs 200 \
  --n-episodes 10 --n-val-episodes 0 --n-steps 20 \
  --n-cells 60 --type-ratios 1 1 4 \
  --shell-distance-weight 1.0 \
  --w12 1.0 --w33 1.0 \
  --w-media1 10.0 --w-media2 10.0 --w-media3 10.0 \
  --w-frac 5.0 \
  --learning-rate 0.1 --final-learning-rate 0.001 \
  --lr-schedule exponential \
  --outdir ./trained_models/ --clean
```

`--clean` deletes the existing `trained_models` directory before writing the new
run. Remove `--clean` if you want to keep the bundled run.

The useful output files are:

- `training_progress.json`: loss, learning rate, `J`, and type-count trace.
- `j_parameters.json`: initial and trained `J`, plus trained type fractions.
- `trained-pattern-*.eqx`: serialized trained model.
