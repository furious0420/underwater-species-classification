# Underwater Species Classification (AQUA20)

An optimized marine species classifier built on top of **MobileNetV3-Large** to classify 20 diverse species classes from the Hugging Face `taufiktrf/AQUA20` dataset. 

This model achieves high accuracy and handles label noise under visually ambiguous marine environments.

---

## 📈 Model Performance

* **Validation Accuracy (Top-1)**: **86.85%**
* **Validation Top-3 Accuracy**: **97.21%**
* **Training Accuracy**: **99.82%**

*Note: The exceptionally high Top-3 accuracy (97.21%) demonstrates that in cases of close biological overlap or dataset label noise (e.g. anemones mislabeled as corals in the ground truth), the correct class sits safely inside the model's top 3 candidates.*

---

## 🛠️ Pipeline & Optimization

1. **Backbone**: `MobileNetV3-Large` featuring **Squeeze-and-Excitation channel attention** blocks to filter underwater clutter/haze.
2. **Optimizer**: SGD with Momentum (`0.9`) and Weight Decay (`1e-4`) for improved generalization.
3. **Scheduler**: Cosine Annealing learning rate decay smoothly scaling down to zero.
4. **Augmentations**: Applied Random Horizontal Flips, Rotations ($15^\circ$), and Color Jitter to improve robustness against varying underwater illumination.
5. **Resume Support**: Built-in checkpointing (`--resume`) to continue training validation seamlessly from any intermediate epoch.

---

## 📁 Repository Structure

```text
├── models/
│   └── underwater_net.py   # MobileNetV3 classifier head mapping to 20 classes
├── utils/
│   ├── dataset.py          # Data augmentation and loader setup (AQUA20 hub wrapper)
│   └── visualize.py        # Grid comparisons generator (original vs prediction)
├── train.py                # Main training, validation, and logging script
├── predict.py              # Run inference and print Top-3 ranking confidences
├── requirements.txt        # PIP dependencies
└── .gitignore              # Virtual env and checkpoint exclusions
```

---

## 🚀 How to Run

### 1. Installation
Ensure PyTorch (CUDA supported recommended) is installed. Install remaining dependencies:
```bash
pip install -r requirements.txt
```

### 2. Training and Evaluation
To train or continue training from the best checkpoint:
```bash
python train.py --epochs 25 --batch_size 32 --lr 0.01 --resume
```

### 3. Random Inference Check
To run prediction on three random samples from the validation split and view Top-3 rankings:
```bash
python predict.py
```
**Example Output:**
```text
================ Running 3 Random Predictions ================

--- Random Sample 1 (Index: 416) ---
True Species:      fish
Top 3 Predictions:
  1. fish            (99.61%)
  2. eel             (0.35%)
  3. rayfish         (0.03%)
============================================================
```
