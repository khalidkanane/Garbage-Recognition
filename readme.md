# 🗑️ Garbage Classifier — CNN Image Classification

A deep learning project that classifies waste images into 6 categories
(cardboard, glass, metal, paper, plastic, trash) using CNN + transfer learning.

## 🎯 Goal
Help smart bins / recycling apps sort waste automatically.

## 📊 Dataset
- **TrashNet** — 2,500 images, 6 classes
- Source: [link]

## 🧠 Models
| Model | Accuracy |
|---|---|
| Baseline CNN (from scratch) | ~70% |
| MobileNetV2 (transfer learning) | ~92% |

## 🚀 How to Run
```bash
pip install -r requirements.txt
python -m src.train --model transfer
python -m src.evaluate
cd app && streamlit run app.py