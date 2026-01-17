# Low-Resource Machine Translation: Portuguese ↔ Old Tupi

This repository contains the source code, experiments, and datasets for the project **"Low-Resource Machine Translation: Implementation, Training, and Evaluation of LLM-Based Models for Portuguese ↔ Old Tupi Translation"**.

Developed for the course **MAC0508 - Introduction to Natural Language Processing**.

**Authors:**
- Gustavo Bernardo Ribeiro
- Thaís Martins de Sousa

## Project Overview

This project aims to translate between **Portuguese (PT)** and **Old Tupi (Tupi)**, an indigenous language of Brazil with low digital resources. We explore several approaches:

1.  **Corpus Modernization:** Using **GPT-4o-mini** to modernize 16th-century Portuguese text to Contemporary Brazilian Portuguese to improve alignment.
2.  **Zero-Shot Evaluation:** Benchmarking **mBART-50**, **NLLB-200**, **mT5**, and **Google Gemini 1.5**.
3.  **Fine-Tuning:** Training a **NLLB-200 (Distilled 600M)** model specifically on the Tupi-Portuguese parallel corpus.
4.  **Semantic Evaluation:** Using **Cosine Similarity** (embeddings) alongside traditional metrics (BLEU, chrF).

## Directory Structure

.
├── data/
│   └── processed/       # CSV files (train.csv, test.csv, test_modern.csv)
├── notebooks/           # Jupyter Notebooks for exploration and plotting
│   ├── Zero_Shot.ipynb
│   ├── plots.ipynb
│   └── update_pt_corpus.ipynb
├── results/
│   ├── metrics/         # Generated CSV reports
│   ├── models/          # Saved Fine-Tuned models (ignored by git)
│   └── predictions/     # Translation outputs
├── src/                 # Python scripts for production/automation
│   ├── train.py
│   ├── generate_predictions.py
│   └── utils_paths.py
├── .env                 # API Keys (ignored by git)
├── .gitignore
├── requirements.txt
└── README.md

## Setup and Instalation

1. Clone the repository

Bash
git clone [https://github.com/YOUR_USERNAME/tupi-translation.git](https://github.com/YOUR_USERNAME/tupi-translation.git)
cd tupi-translation

2. Create a Virtual Environment

Bash

**macOS/Linux**
python3 -m venv venv
source venv/bin/activate

**Windows**
python -m venv venv
.\venv\Scripts\activate

3. Install Dependencies

Bash
pip install -r requirements.txt
4. API Keys Configuration

Create a .env file in the root directory to store your API keys (for GPT-4o Modernization or Gemini evaluation):

OPENAI_API_KEY="sk-..."
GEMINI_API_KEY="AIza..."
 
## Usage
A. Corpus Modernization

To modernize the archaic Portuguese corpus using OpenAI GPT-4o:

Bash
**Run the notebook notebooks/update_pt_corpus.ipynb**
**Or adapt it to a script if preferred.**

B. Fine-Tuning NLLB

To train the model on your local machine (supports MPS for Mac and CUDA for NVIDIA):

Bash
python src/train.py
The model will be saved in results/models/.

C. Evaluation & Inference

To generate translations and calculate metrics (BLEU, chrF, Cosine Similarity):

Bash
python src/generate_predictions.py
D. Visualization

Run the notebook notebooks/plots.ipynb to generate histograms, bar charts, and heatmaps comparing the models.

## Results Snapshot
The project evaluates both lexical matching (BLEU/chrF) and semantic consistency (Embeddings). Preliminary results indicate that fine-tuning NLLB significantly outperforms zero-shot baselines for the Tupi language.
