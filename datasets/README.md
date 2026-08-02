# WiSARD dataset (local only)

Place the **WiSARDv1** tree here so the layout matches what the code expects, for example:

```text
datasets/WiSARDv1/<sequence_folders>/...
```

The full corpus is **very large** (tens of GB of imagery). **GitHub cannot host it** inside this repository (file and repo size limits), so the actual image and label files are **not committed**.

- Keep your copy on disk under this folder for training and the Streamlit app.
- For submission or collaboration, share the dataset through an approved
  external channel rather than committing it to this repository.
- Keep trained checkpoints under `artifacts/models/`; model files are also
  excluded from Git.

From the project root, validate a local dataset with:

```bash
python -m sar_vision.data.validator
```
