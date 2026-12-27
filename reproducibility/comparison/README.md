# Tool comparison

`comparison.md` has the table, the evidence and the conclusion. To repeat it (macOS or Linux):

```bash
./setup.sh ENVS_DIR python3.12 python3.10   # one environment per tool
./run.sh ENVS_DIR results                   # same synthetic data for all (make_data.py)
```

The R probes run only if `CMP_RLIB` names an R library with `jmv`, `radiant.basics` and `radiant.model`.
