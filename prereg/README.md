# Rule file location

The real-data rule file goes here as `prereg/prereg.json`. It is written by

```
python pipeline.py --mode transfer --ad-source <adni or adni-early> --pd-source ppmi --calibration <final calibration_report.json> --prereg-path prereg/prereg.json --write-prereg
```

then committed and pushed before any PD test evaluation. A real-data evaluation run refuses unless this file is committed unchanged, its commit is on a remote-tracking branch (push, then `git fetch`), and `transfer.py`, `pipeline.py` and `calibrate.py` have no uncommitted changes.

The rule file holds aggregates and hashes only: settings, constants, library versions, code hashes, input-file hashes and prep-manifest summaries. It never holds a patient row or ID. It is not written until the remaining addendum-2 items are done and the addendum is dated.
