---

# Multi-Class News Classification using RNN, LSTM, and Transformers

This repository contains a PyTorch and Hugging Face implementation for text sequence modeling applied to the **News Category Dataset** (HuffPost headlines and descriptions). The project evaluates a standard Vanilla RNN, an LSTM network built from scratch, and a pre-trained Transformer architecture (e.g., DistilBERT) fine-tuned for multi-class intent/category classification.

---

##  Project Overview

* **Dataset:** [News Category Dataset by rmisra](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (~210k news headlines and descriptions across 42 categories).
* **Models Implemented:** * Custom Vanilla RNN (PyTorch from scratch)
* Custom LSTM Network (PyTorch from scratch)
* Fine-tuned Pre-trained Transformer (`distilbert-base-uncased` via Hugging Face)


* **Objective:** Predict the target news category (e.g., POLITICS, WELLNESS, BUSINESS) given text sequences composed of combined headlines and short descriptions.
* **Evaluation Metrics:** Classification Accuracy, BLEU score (evaluated for conditional generative text evaluation setups or text mapping sequences), Confusion Matrix, and Qualitative Output Analysis.

---

##  Model Implementations

### 1. Vanilla Recurrent Neural Network (RNN)

Implemented natively using PyTorch layers, mapping an embedding space to hidden states via the recurrence relation:

$$h_t = \tanh(W_{ih} x_t + b_{ih} + W_{hh} h_{t-1} + b_{hh})$$

* Contains an embedding layer, a recurrent loop running through sequence length, and a linear projection layer down to the number of classes.

### 2. Long Short-Term Memory (LSTM)

Built manually from scratch using raw tensors and basic activation components. This mitigates the vanishing gradient problem using cell state gates:

* **Forget Gate:** $f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$
* **Input Gate:** $i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$
* **Candidate Cell State:** $\tilde{C}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c)$
* **Update Cell State:** $C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$
* **Output Gate:** $o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$
* **Hidden State:** $h_t = o_t \odot \tanh(C_t)$

### 3. Fine-Tuned Transformer

Utilizes `transformers.AutoModelForSequenceClassification` loaded with pre-trained weights.

* **Base Model:** `distilbert-base-uncased` (or `bert-base-uncased`)
* **Tokenizer:** Matching `AutoTokenizer` using dynamic padding and truncation strategies up to `max_length=128`.

---

## Comparative Analysis & Metrics

The output evaluations are contrasted across all models in a comparative results section:

| Model Architecture | Final Training Accuracy | Validation Accuracy | BLEU Score (Sequence Mapping) | Training Time per Epoch |
| --- | --- | --- | --- | --- |
| **Vanilla RNN** | *[Log Value]* | *[Log Value]* | *[Log Value]* | *[Seconds]* |
| **Custom LSTM** | *[Log Value]* | *[Log Value]* | *[Log Value]* | *[Seconds]* |
| **Fine-tuned DistilBERT** | *[Log Value]* | *[Log Value]* | *[Log Value]* | *[Seconds]* |

### Metric Descriptions

1. **Accuracy:** Evaluates raw label match over all 42 categories.
2. **BLEU Score:** Adapted for mapping text generation or sequence-to-sequence qualitative label generation tracking.
3. **Confusion Matrix:** Plotted using `matplotlib` and `scikit-learn` to visualize top misclassified fields (e.g., distinguishing between "HEALTHY LIVING" and "WELLNESS").
4. **Qualitative Analysis:** Dedicated sections showcasing top-5 class probability distributions on edge-case headlines.

---

## Training Hyperparameters & Strategies

* **Tokenization:** Word-to-index vocabulary maps for custom RNN/LSTM models, and sub-word WordPiece tokenizers for the Transformer model.
* **Loss Function:** `nn.CrossEntropyLoss()` matching multi-class metrics.
* **Optimizers:** `optim.Adam` (RNN/LSTM) and `AdamW` with linear learning rate decay (Transformer).
* **Batch Size:** 64 (RNN/LSTM) | 16 or 32 (Transformer execution to preserve GPU VRAM on Kaggle's NVIDIA T4 setup).

---

##  Micrograd Extension (Bonus Task)

The optional extension repository/notebook incorporates a scalar-level backward automatic differentiation framework based on Micrograd to compute gradients through basic linear/recurrent steps. This is located in a separate, isolated Kaggle workspace to verify basic computational graph functionality from absolute first principles.

---

##  Requirements & Installation

Ensure you have the following packages configured within your Kaggle environment:

```bash
pip install torch torchvision transformers datasets scikit-learn matplotlib nltk

```

* **Hardware Acceleration:** Recommended execution on GPU (Kaggle P100 or Dual T4 setups).

---
