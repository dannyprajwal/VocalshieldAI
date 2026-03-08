# How to Add the Dataset

This project uses the **ASVspoof 2019 LA** dataset for deepfake audio detection. Use an **extracted folder** (no zip required).

---

## 1. Extract and attach the dataset

1. **Extract** your dataset zip (e.g. `DATASET.zip`) somewhere on your machine.
2. **Copy or move** the extracted folder into this project so the code can find it.

The code looks for the dataset in these locations (in order):

| Location | Description |
|----------|-------------|
| `data/ASVspoof2019_LA` | Create a `data` folder and put the extracted contents in `data/ASVspoof2019_LA` |
| `DATASET` | Or put the extracted folder in the project root and name it `DATASET` |
| `data/DATASET` | Or use `data/DATASET` |

**Example (recommended):**

```
bytecoders-main/
├── data/
│   └── ASVspoof2019_LA/     ← Put your extracted dataset here
│       ├── ASVspoof2019_LA_cm_protocols/
│       ├── ASVspoof2019_LA_train/
│       ├── ASVspoof2019_LA_dev/
│       └── ASVspoof2019_LA_eval/
├── training/
├── utils/
└── ...
```

**Alternative:** If you extract into the project root and the folder is named `DATASET`, that is detected automatically.

---

## 2. Required folder structure

The dataset folder (e.g. `ASVspoof2019_LA` or `DATASET`) must contain:

```
ASVspoof2019_LA/   (or DATASET/)
├── ASVspoof2019_LA_cm_protocols/
│   ├── ASVspoof2019.LA.cm.train.trn.txt   (train – file list + labels)
│   ├── ASVspoof2019.LA.cm.dev.trl.txt      (validation)
│   └── ASVspoof2019.LA.cm.eval.trl.txt    (evaluation)
├── ASVspoof2019_LA_train/
│   └── flac/    ← train audio files (.flac)
├── ASVspoof2019_LA_dev/
│   └── flac/    ← validation audio files (.flac)
└── ASVspoof2019_LA_eval/
    └── flac/    ← evaluation audio files (.flac)
```

- **Protocol files** in `ASVspoof2019_LA_cm_protocols/`.
- **Audio files** in the `flac` subfolder of each split.

---

## 3. Protocol file format

Each line in the protocol files is space-separated:

- **Second column** = file ID (no extension).
- **Last column** = label: `bonafide` = real, anything else = spoof/fake.

Audio path is: `{split_folder}/flac/{file_id}.flac`.

---

## 4. Running training and scripts

- **Training** (from project root):
  ```bash
  python training/training_pipeline.py
  ```
  The script automatically uses the first existing folder among `data/ASVspoof2019_LA`, `DATASET`, `data/DATASET`.

- **Custom path:**
  ```bash
  python training/training_pipeline.py --data_root "path/to/your/extracted/folder"
  ```

- **Prepare real/fake split** (copies train files into `data/real` and `data/fake`):
  ```bash
  python prepare_dataset.py
  ```
  Uses the same auto-detected dataset folder.

---

## 5. Where the path is set in code

| File | What it does |
|------|----------------|
| `utils/dataset_loader.py` | `get_default_data_root(project_root)` – returns first existing of `data/ASVspoof2019_LA`, `DATASET`, `data/DATASET`. |
| `training/training_pipeline.py` | Uses that default when `--data_root` is not given. |
| `prepare_dataset.py` | Uses `get_default_data_root()` to find the dataset folder. |

Summary: **extract your zip, put the folder in the project as `data/ASVspoof2019_LA` or `DATASET`, then run training or `prepare_dataset.py`.**
