# 📄 README.md — Resume–Job Description Semantic Matcher (Final NLP Project)

## 🧠 Overview

This project implements a complete **Resume ↔ Job Description Semantic Matching System** using state-of-the-art NLP transformer models.

The system takes:
* Resume text
* Job Description text

and outputs a **match score (0–1)**.

This score is computed using:
* A **Bi-Encoder (SBERT)** for semantic similarity
* A **Cross-Encoder (MiniLM)** for deeper pair classification
* A final **weighted score** combining both models

This architecture is similar to real-world **ATS (Applicant Tracking Systems)**.

---

## ⚙️ Tech Stack

### Languages & Frameworks
* Python
* PyTorch
* HuggingFace Transformers
* SentenceTransformers (SBERT)
* HuggingFace Datasets

### Data Tools
* Pandas
* TQDM
* Scikit-learn

---

## 📚 Datasets Used

We use two real datasets from HuggingFace:

### 1. Resume Dataset
**`Sachinkelenjaguri/Resume_dataset`**

Contains:
* `Resume`
* `Category`

### 2. Job Description Dataset
**`jacob-hugging-face/job-descriptions`**

Contains:
* `position_title`
* `job_description`

---

## 🧪 Dataset Creation & Labeling

There is no labeled Resume↔JD dataset, so this project builds its own using **SBERT similarity**.

### ✔ Positive Label (Match = 1)

If SBERT similarity between `resume_category` and `job_title` is:
```
similarity > 0.60
```

### ✔ Negative Label (Match = 0)

If:
```
similarity < 0.30
```

### ✔ Hard Negatives

Random unrelated resume-JD pairs with low similarity.

### 📁 Output files
* `data/processed/pairs.csv` (main training dataset)
* `data/processed/short_pairs.csv` (short version for fast CE training)

---

## 🤖 Model Architecture

### 1️⃣ SBERT Bi-Encoder

**Model**: `all-MiniLM-L6-v2`

* Encodes resume text → vector
* Encodes job text → vector
* Computes cosine similarity
* Captures broad semantic similarity

### 2️⃣ MiniLM Cross-Encoder

**Model**: `microsoft/MiniLM-L12-H384-uncased`

* Processes (resume, job) together
* Learns deeper relationships
* Outputs probability [no_match, match]

### 3️⃣ Final Scoring Method

```python
FinalScore = 0.30 * BiEncoderScore + 0.70 * CrossEncoderScore
```

---

## 📂 Folder Structure

```
resume-jd-matcher/
│
├── auto_build_models.py          # Builds dataset + trains both models
├── predict.py                    # Predicts score for any resume & JD
│
├── src/
│   ├── load_hf_dataset.py        # Downloads datasets + creates pairs.csv
│   ├── short_text_dataset.py     # Creates short_pairs.csv
│   ├── transformer_train.py      # (Legacy cross-encoder trainer)
│
├── models/
│   ├── bi_encoder/               # Saved SBERT model
│   └── cross_encoder/            # Saved MiniLM cross-encoder
│
├── data/
│   └── processed/
│       ├── pairs.csv             # Main labeled dataset
│       └── short_pairs.csv       # Short version for fast CE training
│
└── README.md
```

---

## 🚀 Running the Project

### 1️⃣ Install Requirements

```bash
pip install -r requirements.txt
```

or:

```bash
pip install torch transformers sentence-transformers datasets pandas tqdm scikit-learn
```

### 🧱 2️⃣ Build Dataset + Train Models

This command:
* Downloads HF datasets
* Builds labeled pairs
* Creates full `pairs.csv`
* Creates `short_pairs.csv`
* Trains Bi-Encoder
* Trains MiniLM Cross-Encoder

```bash
python auto_build_models.py
```

### 🗂️ 3️⃣ Short-Database Commands (Important!)

If you only want the short fast-training version, run:

#### 👉 Generate Short Dataset

```bash
python src/short_text_dataset.py
```

This creates:
* `data/processed/short_pairs.csv`

#### 👉 Train Cross-Encoder on Short Dataset

```bash
python train_short_ce.py
```

### 🎯 4️⃣ Predict a Match Score

```bash
python predict.py "resume text here" "job description here"
```

**Example:**

```bash
python predict.py "python backend flask" "Hiring python backend engineer"
```

**Output:**

```
Bi-Encoder Score:     0.61
Cross-Encoder Score:  0.98
Final Match Score:    0.86
```

---

## 📊 Score Interpretation

| Final Score | Meaning |
|-------------|---------|
| 0.70 – 1.00 | Strong match |
| 0.40 – 0.70 | Partial match |
| 0.00 – 0.40 | Weak match / No match |

---

## 🚧 Limitations

* Resume dataset categories do not include modern NLP/AI roles
* Matching quality depends heavily on dataset coverage
* No explicit skill extraction
* No ranking multiple resumes (FAISS disabled)

---

## 🔮 Future Enhancements

* spaCy skill extraction
* FAISS-based resume search engine
* Multi-task cross-encoder head
* Streamlit web UI
* LLM-assisted labeling

---

## 📝 License

This project is for educational purposes. Datasets are from HuggingFace and subject to their respective licenses.

---

## 🙏 Acknowledgments

* HuggingFace for Transformers and Datasets
* Sentence-Transformers library
* Dataset contributors on HuggingFace Hub
