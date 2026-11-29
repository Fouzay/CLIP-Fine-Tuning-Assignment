# CLIP Fine-Tuning: Full Fine-Tuning vs. LoRA

**Assignment #04 — CLIP Fine-Tuning and LoRA**  
**Fouz ul Azeem · BSCS23095**

This project studies how CLIP aligns images and captions, then adapts
`openai/clip-vit-base-patch32` to the Flickr8k retrieval task with two strategies:

1. **Full fine-tuning** — all 151.3 M CLIP parameters are updated.
2. **LoRA fine-tuning** — the base weights are frozen and low-rank adapters are trained in the
   attention projections of **both** the vision and text encoders.

Both methods use the same data, image-disjoint splits, batch size, epoch count, and the
**manually implemented symmetric contrastive loss** (no `outputs.loss`). They are compared on
retrieval quality, trainable parameters, training time, and checkpoint size.

---

## Results

All numbers below come from `results/comparison.csv`, produced by the executed notebook.
Test set: 1,214 held-out Flickr8k image-caption pairs.
# CLIP Fine-Tuning: Full Fine-Tuning vs. LoRA

**Assignment #04 — CLIP Fine-Tuning and LoRA**  
**Fouz ul Azeem · BSCS23095**

This project studies how CLIP aligns images and captions, then adapts
`openai/clip-vit-base-patch32` to the Flickr8k retrieval task with two strategies:

1. **Full fine-tuning** — all 151.3 M CLIP parameters are updated.
2. **LoRA fine-tuning** — the base weights are frozen and low-rank adapters are trained in the
   attention projections of **both** the vision and text encoders.

Both methods use the same data, image-disjoint splits, batch size, epoch count, and the
**manually implemented symmetric contrastive loss** (no `outputs.loss`). They are compared on
retrieval quality, trainable parameters, training time, and checkpoint size.

---

## Results

All numbers below come from `results/comparison.csv`, produced by the executed notebook.
Test set: 1,214 held-out Flickr8k image-caption pairs.

| Metric | Original CLIP | Full Fine-Tuning | LoRA |
|---|---:|---:|---:|
| Training loss | — | **0.0408** | 0.1889 |
| Validation loss | — | **0.1735** | 0.2268 |
| Test loss | 1.1696 | **0.1638** | 0.2085 |
| Image-to-text R@1 | 54.61% | 54.12% | **58.15%** |
| Image-to-text R@5 | 81.55% | 83.11% | **87.07%** |
| Text-to-image R@1 | 53.71% | 58.81% | **61.37%** |
| Text-to-image R@5 | 80.72% | 82.62% | **86.41%** |
| Trainable parameters | 0 | 151,277,313 | **491,520** |
| Trainable percentage | 0% | 100.00% | **0.324%** |
| Training time | — | 3,265.6 s | **2,317.8 s** |
| Checkpoint size | — | 580.6 MB | **5.37 MB** |

### Key findings

- **LoRA gives the best retrieval quality.** It beats the frozen baseline on every metric
  (+3.54 pp image-to-text R@1, +7.66 pp text-to-image R@1) and beats full fine-tuning on all four
  recall metrics, despite updating only **0.324%** of the parameters.
- **Full fine-tuning appears to overfit the 1,000 training pairs.** Its training loss falls to
  0.041 while validation loss plateaus around 0.17, and its image-to-text R@1 (54.12%) is slightly
  *below* the zero-shot baseline (54.61%). Low in-batch contrastive loss does not guarantee good
  retrieval among 1,214 candidates.
- **LoRA is far cheaper.** It uses **308x fewer** trainable parameters, trains **1.41x faster**
  on CPU, and produces a checkpoint **108x smaller** (5.37 MB vs 580.6 MB, a 99.1% reduction).
- **Loss and retrieval quality disagree.** Full fine-tuning has lower test loss but worse recall.
  The loss uses in-batch negatives (batch size 16), whereas retrieval ranks all 1,214 test
  captions, so global embedding geometry likely matters more than the in-batch objective alone.

---

## Repository structure

```text
CLIP-Fine-Tuning-Assignment/
├── README.md
├── CLIP_Full_vs_LoRA.ipynb        # executed notebook: data, loss, training, evaluation, plots
├── requirements.txt
├── reports/
│   └── report.pdf                 # technical report
├── results/
│   ├── comparison.csv             # final metrics table
│   └── plots/
│       ├── train_loss.png
│       ├── val_loss.png
│       ├── retrieval.png
│       ├── trainable_params.png
│       ├── training_time.png
│       └── retrieval_example_*.png
└── checkpoints/
    └── README.md                  # Google Drive link for the trained weights
```

---

## Dataset and preprocessing

- **Dataset:** [Flickr8k](https://huggingface.co/datasets/intro/flickr8k) — 8,091 images and
  40,455 captions.
- **Pairs:** one caption per image, selected with `random_state=42`, so every method sees exactly
  the same image-caption pairs.
- **Splits:** image-disjoint 70/15/15 train/validation/test. Training is capped at 1,000 pairs for
  runtime; validation and test keep 1,214 pairs each.
- **Preprocessing:** the official `CLIPProcessor` handles resize/crop to 224x224, normalization,
  tokenization, padding, and truncation.

---

## Method summary

**Symmetric contrastive loss (implemented manually).** For a batch of N aligned pairs, image and
text embeddings are L2-normalized and multiplied to form an N x N similarity matrix S. The loss is
the average of the two cross-entropy directions:

```text
L_i2t = CE(S / tau, labels)      labels = [0, 1, ..., N-1]
L_t2i = CE(S^T / tau, labels)
L     = (L_i2t + L_t2i) / 2
```

with temperature `tau = 0.07`.

**Full fine-tuning:** all parameters trainable, AdamW, learning rate `1e-5`, weight decay `0.01`,
batch size 16, 3 epochs.

**LoRA:** `r = 8`, `alpha = 16`, dropout `0.1`, targets `q_proj` and `v_proj` in all 12 vision
blocks **and** all 12 text blocks (491,520 trainable parameters), AdamW with learning rate `1e-4`.

---

## Running the notebook

The notebook was executed on **CPU** (PyTorch 2.14.1+cpu, CUDA unavailable), which is why training
times are in the tens of minutes. On a GPU it runs much faster.

### Option A — Google Colab (the original run used a CPU runtime; choose a GPU runtime to go faster)

1. Upload `CLIP_Full_vs_LoRA.ipynb` to Colab.
2. Put the `images/` folder and `captions.txt` inside `MyDrive/asm-04-dataset/`, and create
   `MyDrive/CLIP_Assignment/`.
3. Run the cells in order. The notebook mounts Drive, trains both models, evaluates retrieval, and
   writes the CSV and plots to `results/`.

### Option B — local environment

```bash
pip install -r requirements.txt
jupyter notebook CLIP_Full_vs_LoRA.ipynb
```

The notebook's data paths point to Google Drive (`/content/drive/...`). For a local run, update
`BASE_PATH`, `DATASET_PATH`, `IMAGE_PATH`, and `CAPTION_FILE` in the configuration cell.

---

## Checkpoints

The trained weights are too large for GitHub and are hosted on Google Drive:

**https://drive.google.com/drive/folders/1kylbQjzUTweG_Gr5SU4R-2gz9c-27Sph?usp=drive_link**

| Folder | Contents | Size |
|---|---|---|
| `full_finetuned/` | Full fine-tuned CLIP model + processor | 580.6 MB |
| `clip_lora/` | LoRA adapter + processor | 5.37 MB |

See [`checkpoints/README.md`](checkpoints/README.md) for loading instructions.

---

## Report

The technical report is at [`reports/report.pdf`](reports/report.pdf). It covers the CLIP
architecture, the contrastive objective, the full fine-tuning and LoRA methods, the experimental
setup, all results and figures, and a discussion of why LoRA outperforms full fine-tuning in this
low-data regime.

---

## References

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Hodosh et al., *Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics*, JAIR 2013 (Flickr8k).
- Hugging Face `transformers` and `peft` libraries.
| Metric | Original CLIP | Full Fine-Tuning | LoRA |
|---|---:|---:|---:|
| Training loss | — | **0.0408** | 0.1889 |
| Validation loss | — | **0.1735** | 0.2268 |
| Test loss | 1.1696 | **0.1638** | 0.2085 |
| Image-to-text R@1 | 54.61% | 54.12% | **58.15%** |
| Image-to-text R@5 | 81.55% | 83.11% | **87.07%** |
| Text-to-image R@1 | 53.71% | 58.81% | **61.37%** |
| Text-to-image R@5 | 80.72% | 82.62% | **86.41%** |
| Trainable parameters | 0 | 151,277,313 | **491,520** |
| Trainable percentage | 0% | 100.00% | **0.324%** |
| Training time | — | 3,265.6 s | **2,317.8 s** |
| Checkpoint size | — | 580.6 MB | **5.37 MB** |

### Key findings

- **LoRA gives the best retrieval quality.** It beats the frozen baseline on every metric
  (+3.54 pp image-to-text R@1, +7.66 pp text-to-image R@1) and beats full fine-tuning on all four
  recall metrics, despite updating only **0.324%** of the parameters.
- **Full fine-tuning appears to overfit the 1,000 training pairs.** Its training loss falls to
  0.041 while validation loss plateaus around 0.17, and its image-to-text R@1 (54.12%) is slightly
  *below* the zero-shot baseline (54.61%). Low in-batch contrastive loss does not guarantee good
  retrieval among 1,214 candidates.
- **LoRA is far cheaper.** It uses **308x fewer** trainable parameters, trains **1.41x faster**
  on CPU, and produces a checkpoint **108x smaller** (5.37 MB vs 580.6 MB, a 99.1% reduction).
- **Loss and retrieval quality disagree.** Full fine-tuning has lower test loss but worse recall.
  The loss uses in-batch negatives (batch size 16), whereas retrieval ranks all 1,214 test
  captions, so global embedding geometry likely matters more than the in-batch objective alone.

---

## Repository structure

```text
CLIP-Fine-Tuning-Assignment/
├── README.md
├── CLIP_Full_vs_LoRA.ipynb        # executed notebook: data, loss, training, evaluation, plots
├── requirements.txt
├── reports/
│   └── report.pdf                 # technical report
├── results/
│   ├── comparison.csv             # final metrics table
│   └── plots/
│       ├── train_loss.png
│       ├── val_loss.png
│       ├── retrieval.png
│       ├── trainable_params.png
│       ├── training_time.png
│       └── retrieval_example_*.png
└── checkpoints/
    └── README.md                  # Google Drive link for the trained weights
```

---

## Dataset and preprocessing

- **Dataset:** [Flickr8k](https://huggingface.co/datasets/intro/flickr8k) — 8,091 images and
  40,455 captions.
- **Pairs:** one caption per image, selected with `random_state=42`, so every method sees exactly
  the same image-caption pairs.
- **Splits:** image-disjoint 70/15/15 train/validation/test. Training is capped at 1,000 pairs for
  runtime; validation and test keep 1,214 pairs each.
- **Preprocessing:** the official `CLIPProcessor` handles resize/crop to 224x224, normalization,
  tokenization, padding, and truncation.

---

## Method summary

**Symmetric contrastive loss (implemented manually).** For a batch of N aligned pairs, image and
text embeddings are L2-normalized and multiplied to form an N x N similarity matrix S. The loss is
the average of the two cross-entropy directions:

```text
L_i2t = CE(S / tau, labels)      labels = [0, 1, ..., N-1]
L_t2i = CE(S^T / tau, labels)
L     = (L_i2t + L_t2i) / 2
```

with temperature `tau = 0.07`.

**Full fine-tuning:** all parameters trainable, AdamW, learning rate `1e-5`, weight decay `0.01`,
batch size 16, 3 epochs.

**LoRA:** `r = 8`, `alpha = 16`, dropout `0.1`, targets `q_proj` and `v_proj` in all 12 vision
blocks **and** all 12 text blocks (491,520 trainable parameters), AdamW with learning rate `1e-4`.

---

## Running the notebook

The notebook was executed on **CPU** (PyTorch 2.14.1+cpu, CUDA unavailable), which is why training
times are in the tens of minutes. On a GPU it runs much faster.

### Option A - Google Colab (recommended; the original run used a CPU runtime)

1. Upload `CLIP_Full_vs_LoRA.ipynb` to Colab.
2. Put the `Images/` folder and `captions.txt` inside `MyDrive/asm-04-dataset/`, and create
   `MyDrive/CLIP_Assignment/`.
3. Run the cells in order. The notebook mounts Drive, trains both models, evaluates retrieval, and
   writes the CSV and plots to `results/`.

### Option B — local environment

```bash
pip install -r requirements.txt
jupyter notebook CLIP_Full_vs_LoRA.ipynb
```

The notebook's data paths point to Google Drive (`/content/drive/...`). For a local run, update
`BASE_PATH`, `DATASET_PATH`, `IMAGE_PATH`, and `CAPTION_FILE` in the configuration cell.

---

## Checkpoints

The trained weights are too large for GitHub and are hosted on Google Drive:

**https://drive.google.com/drive/folders/1kylbQjzUTweG_Gr5SU4R-2gz9c-27Sph?usp=drive_link**

| Folder | Contents | Size |
|---|---|---|
| `full_finetuned/` | Full fine-tuned CLIP model + processor | 580.6 MB |
| `clip_lora/` | LoRA adapter + processor | 5.37 MB |

See [`checkpoints/README.md`](checkpoints/README.md) for loading instructions.

---

## Report

The technical report is at [`reports/report.pdf`](reports/report.pdf). It covers the CLIP
architecture, the contrastive objective, the full fine-tuning and LoRA methods, the experimental
setup, all results and figures, and a discussion of why LoRA outperforms full fine-tuning in this
low-data regime.

---

## References

- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022.
- Hodosh et al., *Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics*, JAIR 2013 (Flickr8k).
- Hugging Face `transformers` and `peft` libraries.
