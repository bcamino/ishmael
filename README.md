# ISHMAEL

![ISHMAEL: the white whale rising from a sea of folded bands](docs/ishmael_banner.png)

*Call me ISHMAEL:* **I**n **S**upercells, **H**idden **M**omenta **A**re **E**asily **L**ocated.

Notebooks and scripts for the paper *Band folding and unfolding for chemists: from molecular
orbitals to crystalline orbitals* (B. Camino). Everything runs with
[PySCF](https://pyscf.org), a free Gaussian-basis (LCAO) code with periodic boundary
conditions.

## Notebooks

| Notebook | | |
|---|---|---|
| Exercises (student version) | [`notebooks/exercises.ipynb`](notebooks/exercises.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bcamino/ishmael/blob/main/notebooks/exercises.ipynb) |
| Exercises with solutions | [`notebooks/exercises_solutions.ipynb`](notebooks/exercises_solutions.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bcamino/ishmael/blob/main/notebooks/exercises_solutions.ipynb) |
| Animations | [`notebooks/videos.ipynb`](notebooks/videos.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bcamino/ishmael/blob/main/notebooks/videos.ipynb) |

The exercises follow the paper section by section: the band of the H chain and tight
binding, Bloch functions and their coefficients, the supercell and its coefficients,
folding, unfolding and the unfolding weight, graphene and silicon, the Li chain, and
imperfect supercells (a dimerised chain and a vacancy). The solutions notebook runs in
about a minute on a laptop.

**On Google Colab** click a badge above. The first code cell installs PySCF and the
`ishmael` package (about a minute); everything else runs unchanged.

**Locally**

    conda env create -f environment.yml
    conda activate ishmael
    jupyter lab notebooks/

The notebooks are generated from `notebooks/make_notebooks.py` and
`notebooks/make_videos_nb.py`; edit those, not the `.ipynb` files.

## The `ishmael` package

A small Python package (about 400 lines) that builds the cells of the paper, runs PySCF, and
unfolds supercell orbitals:

```python
import ishmael as ish
prim = ish.chain("H", 2.0)                       # 1D H chain, STO-3G
sc = ish.supercell(prim, [2, 1, 1])
R = ish.run(sc, [12, 1, 1], smearing=0.001)       # PBE SCF on 12 k points
U = ish.unfold(prim, R)                           # weights W[m, band] on each candidate k_m
```

Unfolding weights use the Löwdin-orthogonalised coefficients S^{1/2}c by default; for a
perfect supercell they equal the weights from the plain coefficients (0 or 1).

## Reproducing the figures of the paper

The scripts are in `scripts/`; run them from anywhere, e.g. `python scripts/h_chain_calc.py`.
Each script writes its results to `data/` and its figures to `figures/`. Scripts that
only plot need the corresponding calculation first:

| Calculation | Figures |
|---|---|
| `scripts/h_chain_calc.py` | `scripts/paper_figures_sec3.py`, `scripts/paper_figures_sec34.py`, `scripts/paper_figures_sec36.py` |
| `scripts/graphene_calc.py` | `scripts/graphene_figures.py` |
| `scripts/graphene_vacancy.py`, `scripts/graphene_vacancy_states.py` | `scripts/graphene_vacancy_figures.py` |
| `scripts/si_calc.py` | `scripts/si_figures.py` |
| `scripts/sige_parents.py`, `scripts/sige_alloy.py <class>` (one per configuration, 0–15) | `scripts/sige_figures.py pbe 0,1,...,15` |
| `scripts/li_chain_figures.py` | `scripts/li_supercell_coefficients.py` |

These scripts run their own calculation and draw their figure in one go:
`scripts/paper_figures_sec35.py`, `scripts/h_chain_problem_figure.py`, `scripts/h_dimer.py`, `scripts/h_vacancy.py`,
`scripts/li_chain_figures.py`. These need no calculation: `scripts/supercell_figures.py`,
`scripts/cells_figure.py`, `scripts/gaussian_orbitals_figure.py`.

The H-chain and Li-chain calculations take seconds to minutes on a laptop; graphene,
silicon and each Si–Ge configuration take several minutes. Run heavy calculations one at a
time and set `OMP_NUM_THREADS` to the number of cores you want PySCF to use.

## Licence

Code: MIT. Notebook text and figures: CC BY 4.0. See [LICENSE](LICENSE).

## Citation

If you use these notebooks, please cite the paper (reference to be added on publication).
