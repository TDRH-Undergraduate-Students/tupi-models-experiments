import pandas as pd
import torch
import gc
import re
import unicodedata
import os
import platform
from datasets import Dataset, DatasetDict
from utils_path import DATA_DIR, MODELS_DIR
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Seq2SeqTrainingArguments, 
    Seq2SeqTrainer, 
    DataCollatorForSeq2Seq
)

OUTPUT_DIR = MODELS_DIR / "nllb_finetuned_modern"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Model configuration
MODEL_ID = "facebook/nllb-200-distilled-600M"

# Utils

def clear_memory():
    """Clears GPU/MPS cache to free up memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

def clean_text(text):
    """Normalizes text and removes extra whitespace."""
    if not isinstance(text, str): return ""
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def load_csv(filename):
    """Loads a CSV file and standardizes column names to 'pt' and 'tupi'."""
    
    file_path = DATA_DIR / filename
    
    if not file_path.exists():
        print(f"File not found: {file_path}")
        return None
        
    try:
        # Load CSV (ignoring bad lines)
        df = pd.read_csv(file_path, sep=',', engine='python', on_bad_lines='skip')
        cols = df.columns
        
        # Rename first two columns to standard keys
        if len(cols) >= 2:
            df = df.rename(columns={cols[0]: 'pt', cols[1]: 'tupi'})
        
        # Apply cleaning
        df['pt'] = df['pt'].apply(clean_text).astype(str)
        df['tupi'] = df['tupi'].apply(clean_text).astype(str)
        
        # Filter out very short empty lines
        df = df[(df['pt'].str.len() > 2) & (df['tupi'].str.len() > 2)]
        df = df.reset_index(drop=True)
        return df
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def get_device():
    """Returns the available computing device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available(): 
        return "mps"
    else:
        return "cpu"


# Main
def main():
    clear_memory()
    
    # Device Setup
    device = get_device()
    print(f"Running on: {device.upper()}")
    if device == "mps":
        print("   (Using Metal GPU Acceleration for macOS)")
    elif device == "cpu":
        print("   (Warning: Training on CPU will be slow)")

    # Load Model & Tokenizer
    print(f"Loading model: {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, src_lang="por_Latn", use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID).to(device)

    # Prepare Data
    print(f"Loading data from {DATA_DIR}...")
    
    # NOTE: Change 'train.csv' to 'train_modern.csv' if training for Modern Portuguese
    df_train = load_csv('train.csv') 
    df_val = load_csv('val.csv')

    if df_train is None or df_val is None:
        print("Error: Missing 'train.csv' or 'val.csv' in data/processed.")
        return

    raw_datasets = DatasetDict({
        'train': Dataset.from_pandas(df_train),
        'validation': Dataset.from_pandas(df_val)
    })

    # Tokenization
    def preprocess_function(examples):
        inputs = examples["pt"]
        targets = examples["tupi"]
        
        # Tokenize Input (Portuguese)
        tokenizer.src_lang = "por_Latn"
        model_inputs = tokenizer(inputs, max_length=128, truncation=True)
        
        # Tokenize Target (Guarani/Tupi)
        tokenizer.src_lang = "grn_Latn"
        labels_batch = tokenizer(targets, max_length=128, truncation=True)
        
        model_inputs["labels"] = labels_batch["input_ids"]
        return model_inputs

    print("Tokenizing dataset...")
    tokenized_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        load_from_cache_file=False,
        remove_columns=raw_datasets["train"].column_names
    )

    # Training Configuration
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, 
        model=model, 
        padding=True,
        pad_to_multiple_of=8
    )

    # Use FP16 only on CUDA (NVIDIA)
    use_fp16 = (device == "cuda") 

    args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR), # <--- Adicione str() aqui
        learning_rate=5e-5,
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=2,
        num_train_epochs=5,
        
        fp16=use_fp16, 
        
        eval_strategy="epoch",  
        save_strategy="epoch",
        
        save_total_limit=1,
        logging_steps=50,
        dataloader_num_workers=0, 
        report_to="none" # Disable WandB/Tensorboard for simple runs
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    # Start Training
    print("\nStarting Fine-Tuning...")
    trainer.train()
    
    print("\nTraining finished!")
    
    # Save Model
    final_path = OUTPUT_DIR / "final" # Usa barra /
    trainer.save_model(str(final_path)) # Converte pra string
    tokenizer.save_pretrained(str(final_path))
    print(f"Model saved to: {final_path}")

if __name__ == "__main__":
    main()