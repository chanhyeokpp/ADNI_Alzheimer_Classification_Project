# ADNI Pipeline Note

The current cleaned project structure is documented in `README.md`.

Use:

```bash
/Library/Developer/CommandLineTools/usr/bin/python3 shared/check_data.py
/Library/Developer/CommandLineTools/usr/bin/python3 shared/make_split.py
```

Then choose one pipeline:

```bash
# 3D NIfTI volume CNN
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_3d/train.py

# 2D ResNet18 slice model
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/extract_slices.py --overwrite
/Library/Developer/CommandLineTools/usr/bin/python3 pipeline_2d/train.py
```
