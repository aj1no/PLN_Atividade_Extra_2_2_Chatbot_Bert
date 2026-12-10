# NLP — Extra Activity 2.2: Intent Chatbot with BERT-Mini and Comparison with Classical Methods

*[Ler em Português](README.pt-br.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/PLN_Atividade_Extra_2_2_Chatbot_Bert/blob/main/Aula09_Chatbot_Bert.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers%20%28BERT--Mini%29-ee4c2c.svg)
![Dataset](https://img.shields.io/badge/Dataset-BANKING77-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

Repository for **Extra Activity 2.2 (Lab 08 — Chatbot with BERT and Comparison with Classical Methods)** in the **Natural Language Processing (NLP)** course, complementing [Extra Activity 2.1 (`TF-IDF + LinearSVC`)](https://github.com/aj1no/PLN_Atividade_Extra_2_1_Chatbot_Classico).

---

## Academic Information

- **Program:** Data Science (5th Semester)
- **Course:** Natural Language Processing (NLP)
- **Professor:** Leonardo de Lellis Rossi
- **Student:** Rodolfo Vinicius Cima Takemoto
- **Assignment:** Extra Notebook 2.2 — Closed-Domain Chatbot with `BERT-Mini` (`google/bert_uncased_L-4_H-256_A-4`) and Critical Comparison against `TF-IDF + LinearSVC`

---

## Project Objectives

1. **Explain** how **contextual tokenization** (*WordPiece* subwords, special tokens `[CLS]`, `[SEP]`, `[PAD]`, `attention_mask`, and bidirectional self-attention) and **fine-tuning** work in a compact Transformer architecture.
2. **Train and evaluate** the pretrained **BERT-Mini** model (`google/bert_uncased_L-4_H-256_A-4`: 4 layers, hidden size 256, 4 attention heads) on the exact same stratified split of the **BANKING77** dataset (`8,502` training examples, `1,501` validation, `3,080` official test, and `77` banking intents, `SEED = 42`).
3. **Integrate the classifier** with a deterministic catalog of predefined responses and a **fallback** mechanism calibrated at the 5th percentile of *softmax* probabilities on correct validation predictions (`threshold = 0.479`).
4. **Critically compare** predictive quality, error patterns, out-of-domain (OOD) robustness, per-epoch convergence, and computational cost (training time, inference latency, and GPU vs. CPU hardware requirements) against the classical chatbot (`TF-IDF + LinearSVC`) built in Extra Activity 2.1.

---

## Key Results

### 1. Quantitative Comparison on the Official Test Set (`3,080` messages — Activity 1)

Both models were trained on the exact same **8,502 training samples**, validated on the same **1,501 validation samples**, and evaluated on the **3,080 official test samples** of BANKING77:

| Metric | `TF-IDF (1,2) + LinearSVC` (CPU) | `BERT-Mini` Fine-Tuning 30 Epochs (GPU) | Difference (`BERT - SVM`) |
| :--- | :---: | :---: | :---: |
| **Accuracy (Official Test)** | 0.8860 (88.60%) | **0.8964 (89.64%)** | **+0.0104 (+1.04 p.p.)** |
| **Macro Precision (Official Test)** | 0.8901 (89.01%) | **0.9002 (90.02%)** | **+0.0101 (+1.01 p.p.)** |
| **Macro Recall (Official Test)** | 0.8860 (88.60%) | **0.8964 (89.64%)** | **+0.0104 (+1.04 p.p.)** |
| **Macro F1 (Official Test)** | 0.8858 (88.58%) | **0.8963 (89.63%)** | **+0.0105 (+1.05 p.p.)** |
| **Total Test Errors (out of 3,080)** | 351 (11.40%) | **319 (10.36%)** | **−32 errors (−9.12% rel.)** |
| **Total Training Time** | **2.61 s** (CPU) | 218.40 s (CUDA GPU) | +215.78 s (**83.6×** slower) |
| **Batch Inference (ms/message)** | **0.0416 ms** (CPU) | 0.2455 ms (CUDA GPU) | +0.2039 ms (**5.9×** slower) |

- **Activity 1 Takeaway:** `BERT-Mini` outperformed the classical baseline on every effectiveness metric (**+1.05 p.p. in macro F1** and **32 fewer errors** on the official test set), at the cost of **83.6× longer training time** even with GPU acceleration (`cuda`). In large-scale banking operations (millions of monthly interactions), a ~1 p.p. error reduction justifies offline GPU training; for rapid prototyping, CPU-only environments, or strict linear interpretability requirements, `TF-IDF + LinearSVC` remains highly competitive.

---

### 2. Generalization, WordPiece Tokenization, and Error Analysis (Activity 2)

- **Comparative test on 5 unseen utterances:**
  - Both models answered direct queries and clear paraphrases with high confidence (`'I need to change my card PIN.'` $\to$ `change_pin`; `'Why has my transfer not arrived?'` $\to$ `transfer_not_received_by_recipient`) and rejected the out-of-domain prompt `'Can you tell me a joke?'` (`fallback = True`).
  - On the double-typo utterance `'My caard is not workng.'`, WordPiece split the terms into `['my', 'ca', '##ard', 'is', 'not', 'work', '##ng', '.']`. Because `'ca'` loses the semantic embedding of `'card'`, `BERT-Mini` flattened its probability distribution (`score = 0.124 < 0.479`, `fallback = True`), whereas `SVM` correctly predicted `card_not_working` using intact *n*-grams (`'is not'`).
- **Three error patterns analyzed on BERT-Mini's test predictions:**
  1. **Sibling intent overlap (ID 3: `"Is there a way to know when my card will arrive?"`):** True `card_arrival` vs. Predicted `card_delivery_estimate`. Subtle semantic boundary between tracking arrival and checking delivery estimates (alongside `why_verify_identity` $\leftrightarrow$ `verify_my_identity`, accounting for 23 combined errors).
  2. **Multiple events in a single utterance (ID 61: `"I've received my card so now I need to know how to sync it to the app."`):** True `card_linking` vs. Predicted `activate_my_card`. The opening card-receipt clause (`"received my card"`) dominated self-attention over the colloquial phrase `"sync it to the app"`.
  3. **Underspecified transaction channel (ID 121: `"I made a currency exchange and think I was charged the wrong rate"`):** True `card_payment_wrong_exchange_rate` vs. Predicted `wrong_exchange_rate_for_cash_withdrawal`. Without words like `'card'` or `'payment'`, the utterance cannot distinguish card payment FX rates from cash withdrawal FX rates.

---

### 3. Fallback and Out-of-Domain (OOD) Robustness (Activity 4)

- With the threshold calibrated on validation at `threshold = 0.479` (5th percentile of correct validation predictions):
  - Across **5 purely out-of-domain messages** (*pasta recipe*, *dinosaurs*, *quantum physics*, *Tokyo weather*, and *World Cup*), `BERT-Mini` rejected **4 of 5 (80.0%)**, compared to **3 of 5 (60.0%)** for the `SVM` margin threshold.
  - Across **3 out-of-domain messages sharing everyday lexical terms** (*car engine "not working"*, *library book "lost"*, and *London flight "arrival"*), **both models failed all 3**, with `BERT-Mini` assigning high *softmax* probabilities (`0.6842`, `0.7419`, and `0.5893`, all above `0.479`).
- **Theoretical explanation:** Both `LinearSVC` margins and `BERT`'s *softmax* operate under the **closed-world assumption** ($\sum_{c=1}^{77} P(y=c|x) = 1$). Softmax exponentiation amplifies any logit slightly triggered by shared words (*lost*, *not working*, *arrival*), producing overconfident predictions even for non-banking inputs.

---

### 4. Convergence, Scheduler, and Epoch Selection (Activity 5)

- Training used `AdamW` (`lr = 3e-5`), linear *warmup* over the first **478 steps** (6% of 7,980 total steps), and linear decay down to `0.00e+00` at Epoch 30.
- `BERT-Mini` surpassed `TF-IDF (1,2) + LinearSVC`'s validation `F1-macro` (`0.8910`) at **Epoch 23** (`0.8917`) and reached its best checkpoint at **Epoch 28** (`val F1-macro = 0.8962`, `val Accuracy = 0.8974`), also outperforming unigram `TF-IDF (1,1) + LinearSVC` (`0.8955`).
- The loop completed at `EPOCHS = 30` (with only 2 epochs without gain above `MIN_DELTA = 1e-4` after Epoch 28, below `PATIENCE = 3`), automatically restoring **Epoch 28** weights without touching the official test set.

---

## Repository Structure

```text
PLN_Atividade_Extra_2_2_Chatbot_Bert/
├── Aula09_Chatbot_Bert.ipynb   # Full notebook with BERT-Mini fine-tuning, outputs, and 5 activities
├── README.md                   # Academic documentation and comparative summary (English)
├── README.pt-br.md             # Academic documentation and comparative summary (Portuguese)
├── LICENSE                     # MIT License
└── .gitignore                  # Git ignore rules
```

---

## How to Run

1. Click the **Open in Colab** badge at the top of this README to open the notebook directly in Google Colab.
2. In Colab, select **Runtime > Change runtime type > GPU (T4)** to reproduce full training on all `8,502` training samples.
3. Or run locally in a Python 3.10+ environment with CUDA-enabled PyTorch:
   ```bash
   pip install "transformers>=4.44,<5" torch scikit-learn pandas matplotlib seaborn tqdm jupyter
   jupyter notebook Aula09_Chatbot_Bert.ipynb
   ```

---

## AI Tools Disclosure

As required by course guidelines:

- **Tool:** ChatGPT — *Used to improve writing clarity and flow.*
- **Tool:** Gemini — *Used for code development and structuring the comparative analysis across activities.*
