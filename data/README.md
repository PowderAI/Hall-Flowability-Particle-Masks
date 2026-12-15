# Input data (not included)

The data are not stored in this repository. Place them here before running the pipeline:

```
data/
  targets_4class.csv
  masks/<powder>/<image>_mask.png
```

* **Masks**: 8-bit single-channel PNG, 2048 x 1532 px, 255 = particle or agglomerate, 0 = background.
* **`targets_4class.csv`**: one row per powder. The folder name under `masks/` must equal `powder`.

| Column | Meaning |
|---|---|
| `powder` | Powder name |
| `flow_raw` | Flow measurement as recorded (`X` = did not flow) |
| `flow_rate_s` | Mean Hall flow time in seconds; empty for powders that did not flow |
| `target_4class` | 0 = No flow, 1 = Fast (< 25 s), 2 = Moderate (25-60 s), 3 = Slow (> 60 s) |
| `class_name` | Class name |
| `excluded` | Optional; `True` removes the powder |

Expected powder and class counts are checked against the `data` section of the config file.
