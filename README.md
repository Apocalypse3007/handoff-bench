# HandoffBench

Work in progress. This README becomes a mini paper once results exist.

```bash
uv venv --python 3.11 .venv && make install
make download   # MIMIC-IV Demo + eICU Demo from PhysioNet (open access)
make data       # normalised Parquet + cleaning report
make test
```
