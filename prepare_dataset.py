import os
import sys
import shutil
from pathlib import Path

# Use extracted dataset folder (data/ASVspoof2019_LA or DATASET in project root)
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
from utils.dataset_loader import get_default_data_root

dataset_root = get_default_data_root(str(_PROJECT_ROOT))

protocol_file = os.path.join(
    dataset_root, "ASVspoof2019_LA_cm_protocols", "ASVspoof2019.LA.cm.train.trn.txt"
)

audio_folder = os.path.join(dataset_root, "ASVspoof2019_LA_train", "flac")

real_folder = "data/real"
fake_folder = "data/fake"

os.makedirs(real_folder, exist_ok=True)
os.makedirs(fake_folder, exist_ok=True)

with open(protocol_file, "r") as f:
    lines = f.readlines()

for line in lines:

    parts = line.strip().split()

    file_id = parts[1]  # second column, same as dataset_loader.py
    label = parts[-1]

    src = os.path.join(audio_folder, file_id + ".flac")

    if label == "bonafide":
        dst = os.path.join(real_folder, file_id + ".flac")
    else:
        dst = os.path.join(fake_folder, file_id + ".flac")

    if os.path.exists(src):
        shutil.copy(src, dst)

print("Dataset prepared successfully")
