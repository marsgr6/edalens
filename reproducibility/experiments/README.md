# Experiments

All results are in `../results/`; `../results/README.md` says what each file has. Python 3.12 with
`edalens==0.6.2` from PyPI (exact versions in `../results/environment.csv`); R 4.6.2 with `MASS` and `forecast`.

```bash
Rscript make_data.R DATA                                        # public datasets that ship with R
CMP_RLIB=RLIB Rscript numerical_reference.R DATA ../results/numerical_reference.csv
python numerical.py DATA ../results                             # 3.1 (needs prophet)
./repro.sh python DATA WORK_DIR ../results                      # 3.2, about 7 minutes; WORK_DIR must be new
python prophet_lite.py DATA ../results                          # 3.3
python performance.py ../results                                # 3.4, with nothing else running
```

Run them where `edalens` is the installed package, not this repository's folder.

To test unreleased code, put a copy of the `edalens` folder on `PYTHONPATH` and set `EDALENS_COMMIT` to its commit;
`environment.csv` records it.
