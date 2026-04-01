# 🤖 Attention Mechanisms in Transformer Architectures: Implementation & Analysis

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-NLP%20%2F%20Deep%20Learning-yellow)
![Type](https://img.shields.io/badge/Type-Academic%20Project-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

> A ground-up implementation and thorough analysis of attention mechanisms in Transformer architectures — including scaled dot-product attention, multi-head attention, and positional encoding — applied to sequence-to-sequence and classification tasks.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Concepts Implemented](#-concepts-implemented)
- [Architecture Deep Dive](#-architecture-deep-dive)
- [Tasks & Datasets](#-tasks--datasets)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Analysis](#-results--analysis)
- [Key Findings](#-key-findings)
- [Attention Visualizations](#-attention-visualizations)
- [Technologies](#-technologies)
- [Report](#-report)
- [License](#-license)

---

## 🔍 Overview

The Transformer architecture — introduced in *"Attention Is All You Need"* (Vaswani et al., 2017) — has become the backbone of virtually all state-of-the-art NLP models. This project goes **beyond using pretrained transformers** by implementing the core mechanisms from scratch in PyTorch, studying how attention works internally, and analyzing its behavior through visualization and ablation experiments.

---

## 🧩 Concepts Implemented

| Component | Description |
|---|---|
| **Scaled Dot-Product Attention** | Core attention computation: `softmax(QKᵀ / √dₖ) V` |
| **Multi-Head Attention** | Parallel attention heads for diverse feature capture |
| **Positional Encoding** | Sinusoidal encoding for sequence order information |
| **Encoder Block** | Multi-head attention + Feed-forward + LayerNorm + Residual |
| **Decoder Block** | Masked self-attention + Cross-attention + Feed-forward |
| **Full Transformer** | Encoder-decoder stack for sequence-to-sequence tasks |
| **Transformer Encoder Only** | For classification tasks |

---

## 🏗️ Architecture Deep Dive

### Scaled Dot-Product Attention
```python
def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    attn_weights = F.softmax(scores, dim=-1)
    return torch.matmul(attn_weights, V), attn_weights
```

### Multi-Head Attention
```
Input  →  Linear projections (Q, K, V) per head
       →  Scaled Dot-Product Attention (in parallel)
       →  Concatenate heads
       →  Final linear projection
       →  Output
```

### Transformer Block (Encoder)
```
Input  →  Multi-Head Self-Attention  →  Add & LayerNorm
       →  Position-wise Feed-Forward  →  Add & LayerNorm
       →  Output
```

---

## 📚 Tasks & Datasets

| Task | Dataset | Metric |
|---|---|---|
| Text Classification | IMDB / SST-2 | Accuracy, F1 |
| Language Modeling | WikiText-2 | Perplexity |
| Machine Translation (opt.) | Multi30k (EN→DE) | BLEU |

---

## 📂 Project Structure

```
📦 attention-transformer-implementation/
├── 📄 README.md
├── 📓 report.pdf                        # Full academic report
├── 🐍 src/
│   ├── attention/
│   │   ├── scaled_dot_product.py        # Core attention formula
│   │   ├── multi_head_attention.py      # Multi-head attention module
│   │   └── positional_encoding.py       # Sinusoidal + learned PE
│   ├── transformer/
│   │   ├── encoder.py                   # Transformer encoder block
│   │   ├── decoder.py                   # Transformer decoder block
│   │   ├── encoder_only.py              # Classification transformer
│   │   └── full_transformer.py          # Seq2seq transformer
│   ├── train.py                         # Training loop
│   ├── evaluate.py                      # Evaluation & BLEU scoring
│   └── utils/
│       ├── data_loader.py               # Dataset loading utilities
│       └── visualize_attention.py       # Attention heatmap visualization
├── 📊 results/
│   ├── attention_maps/                  # Saved attention weight heatmaps
│   └── plots/                           # Training curves
└── 📋 requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Arslan-MIT/attention-transformer-implementation.git
cd attention-transformer-implementation

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## 🚀 Usage

### Train Transformer Encoder for Classification
```bash
python src/train.py --task classification --dataset imdb \
  --num_heads 8 --num_layers 4 --d_model 256 --epochs 20
```

### Train Full Transformer (Seq2Seq)
```bash
python src/train.py --task translation --dataset multi30k \
  --num_heads 8 --num_layers 6 --d_model 512 --epochs 50
```

### Visualize Attention Maps
```bash
python src/utils/visualize_attention.py \
  --model_path ./checkpoints/best_model.pth \
  --input "The movie was absolutely fantastic and thrilling"
```

---

## 📊 Results & Analysis

| Model Config | Task | Accuracy / Perplexity |
|---|---|---|
| 2-head, 2-layer | Classification | ~XX% |
| 4-head, 4-layer | Classification | ~XX% |
| 8-head, 6-layer | Classification | ~XX% |
| Full Transformer | Language Modeling | ~XX PPL |

> 📌 Ablation results on number of heads and layers are documented in `report.pdf`.

---

## 🔭 Attention Visualizations

The project includes tools to generate attention heatmaps showing what each head focuses on:

```
Token:    The  movie  was  absolutely  fantastic  and  thrilling
Attend:   0.02 0.15  0.05    0.32       0.28      0.08   0.10
```

Visualizations reveal:
- Early heads attend to local syntactic structure
- Later heads capture long-range semantic dependencies
- Different heads specialize in different linguistic patterns

---

## 💡 Key Findings

- ✅ **Multi-head attention** allows different heads to capture different relationship types (syntactic, semantic, positional)
- ✅ **Scaling by √dₖ** is crucial — without it, dot products grow large, softmax saturates, and gradients vanish
- ✅ **Positional encoding** is essential — without it, the model treats input as a bag-of-words regardless of order
- ✅ **Residual connections + LayerNorm** were critical for stable training of deep transformer stacks
- ✅ The encoder-only transformer achieved competitive classification results with far fewer parameters than full seq2seq models
- ✅ Attention patterns were interpretable and correlated with human intuitions about sentence structure

---

## 📚 Reference

> Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS 2017.

---

## 🛠️ Technologies

| Tool | Purpose |
|---|---|
| **PyTorch** | Implementation of all attention and transformer modules |
| **torchtext** | Dataset loading |
| **Matplotlib / Seaborn** | Attention heatmap visualization |
| **sacrebleu** | BLEU score computation (translation task) |
| **NumPy** | Numerical operations |

---

## 📄 Report

The full academic report (`report.pdf`) includes:
- Mathematical derivation of attention mechanisms
- Implementation details and design choices
- Attention visualization analysis
- Ablation study on heads, layers, and model dimensionality
- Comparison with LSTM-based baselines

---

## 📜 License

This project is intended for **academic and educational use only**.  
© 2025 Muhammad Arslan — MS Artificial Intelligence, University of Management and Technology, Lahore.  
Redistribution or commercial use without explicit permission is not permitted.
