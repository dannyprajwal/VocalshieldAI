"""
Create a demo checkpoint so the Streamlit app can run without training.

The model will have random weights (predictions are not meaningful until you
train on real data). Run this once before using the app:

    python save_demo_checkpoint.py
"""

from pathlib import Path

import torch

# Add project root for imports
import sys
_PROJECT_ROOT = Path(__file__).parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from models.fusion_model import DeepfakeDetector, ModelConfig


def main() -> None:
    ckpt_dir = Path(__file__).parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "best_model.pt"

    model_cfg = ModelConfig(num_classes=2)
    model = DeepfakeDetector(model_cfg)

    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    print(f"Demo checkpoint saved to {ckpt_path}")
    print("You can now run: streamlit run app.py")


if __name__ == "__main__":
    main()
