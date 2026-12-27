# PM2.5 in Quito

`quito_pm25.ipynb` runs from start to finish in under a minute. It needs `edalens[pdf]`, `nbconvert` and `ipykernel`:

```bash
jupyter nbconvert --to notebook --execute --inplace quito_pm25.ipynb
```

- `get_data.py` downloads the file and checks its SHA-256; the file itself is not stored here.
- `app_report.py` drives the app and downloads its report as Python; the notebook runs that script and compares the charts.
- `app_routes.py` reaches the analyses of Figure 6 with the app's own controls (`results/app_routes/`).
- `compare_source.py` compares the file with the table it was built from (`results/source_comparison.json`).

The data come from the network of the Secretaría de Ambiente of Quito (REMMAQ), <https://datosambiente.quito.gob.ec/>. The values are in µg/m³, the unit
reported for these stations by Zalakeviciute et al. (2018), <https://doi.org/10.3390/su10062064>.
