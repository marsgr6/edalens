# Reproducibility

Scripts, results and examples behind the article on EDALens. Everything here ran on version 0.6.2, installed from PyPI.

## Start here: the notebooks

[`capsule/`](capsule) needs only `pip install -r capsule/requirements.txt`.

- `figures.ipynb` repeats the charts of Figures 2 and 4 to 6, in about 45 lines.
- `examples.ipynb` has 44 more cases, each with its steps in the app and its code, and then the ridge plots.
- `belisario_ridges.csv` has hourly weather at Belisario, Quito, from the city's monitoring network (REMMAQ).

[`figures_in_the_app.md`](figures_in_the_app.md) explains how to rebuild Figures 4 to 6 by clicking.

## The rest

| Folder | What it has |
|---|---|
| [`case_study/`](case_study) | The analysis of PM2.5 in Quito, as a notebook, and the same steps driven in the app |
| [`experiments/`](experiments) | The validation: exported code against the app, EDALens against R, speed, and the Prophet of the browser mode |
| [`results/`](results) | The numbers that the experiments and the figures give |
| [`comparison/`](comparison) | The evidence for the table of related tools |
| [`figures/`](figures) | The scripts of the figures |

The figure scripts need `edalens[pdf]` and `nbformat`; run `case_study/get_data.py` first, which downloads the PM2.5 file and checks it.
