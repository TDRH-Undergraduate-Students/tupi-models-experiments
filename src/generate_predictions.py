import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from tqdm import tqdm
import evaluate
import os

from utils_path import DATA_DIR, MODELS_DIR, METRICS_DIR, ROOT

# Function to detect the correct device 
def get_device():
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available(): 
        return "mps"
    else:
        return "cpu"

def main():
    # Path configuration
    
    # Input Files 
    INPUT_FILES = {
        "Old": DATA_DIR / "test.csv",
        "Modern": DATA_DIR / "test_modern.csv"
    }

    # Trained Model Path
    # IMPORTANT: If you trained the 'modern' model, change the folder name below!
    # Example: MODELS_DIR / "nllb_finetuned_modern" / "final"
    MODEL_DIR = MODELS_DIR / "nllb_finetuned_old" / "final"

    # Output Paths
    OUT_PREDS = ROOT / "results" / "predictions" / "few_shot"
    OUT_METRICS = METRICS_DIR 

    # Create directories if they don't exist
    OUT_PREDS.mkdir(parents=True, exist_ok=True)
    OUT_METRICS.mkdir(parents=True, exist_ok=True)

    # Report Configuration
    FILE_TAG = "finetuned_model" 
    TABLE_NAME = "NLLB Fine-Tuned"

    # Hardware setup
    device = get_device()
    print(f"Device: {device.upper()}")

    # Load model
    print(f"Loading model from: {MODEL_DIR}...")
    try:
        # Transformers requires string path, so we use str()
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR)).to(device)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print(f"Check if directory '{MODEL_DIR}' exists.")
        exit()

    # Load metrics
    print("Loading metrics...")
    bleu = evaluate.load("sacrebleu")
    chrf = evaluate.load("chrf")

    # Utils
    def translate_batch(texts, src_lang, tgt_lang):
        """Translates a list of texts in batches."""
        model.eval()
        tokenizer.src_lang = src_lang
        preds = []
        batch_size = 16 
        
        for i in tqdm(range(0, len(texts), batch_size), desc=f"Translating {src_lang}->{tgt_lang}"):
            batch = texts[i : i + batch_size]
            inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
            bos_id = tokenizer.convert_tokens_to_ids(tgt_lang)
            
            with torch.no_grad():
                gen = model.generate(**inputs, forced_bos_token_id=bos_id, max_length=128)
            
            preds.extend(tokenizer.batch_decode(gen, skip_special_tokens=True))
        return preds

    def calculate_metrics(preds, refs, direction, dataset_type):
        """Computes BLEU and chrF metrics."""
        preds = [str(x) if pd.notna(x) else "" for x in preds]
        refs = [[str(x) if pd.notna(x) else ""] for x in refs]
        
        return {
            "Model": TABLE_NAME,
            "Dataset": dataset_type,
            "Direction": direction,
            "BLEU": round(bleu.compute(predictions=preds, references=refs)['score'], 2),
            "chrF1": round(chrf.compute(predictions=preds, references=refs, beta=1)['score'], 2),
            "chrF3": round(chrf.compute(predictions=preds, references=refs, beta=3)['score'], 2)
        }

    # Execution
    final_results = []

    for dataset_name, csv_path in INPUT_FILES.items():
        # Check existence using pathlib
        if not csv_path.exists():
            print(f"⚠️ Warning: File {dataset_name} not found at {csv_path}. Skipping.")
            continue
            
        print(f"\n📂 Processing Dataset: {dataset_name.upper()}")
        
        try:
            df = pd.read_csv(csv_path)
        except:
            df = pd.read_csv(csv_path, sep=';')
            
        # Dynamic Column Identification
        col_pt = None
        if 'pt_modern_clean' in df.columns: col_pt = 'pt_modern_clean'
        elif 'modern_source_text' in df.columns: col_pt = 'modern_source_text'
        elif 'source_text' in df.columns: col_pt = 'source_text'
        else: col_pt = df.columns[0]
        
        col_tupi = None
        if 'tupi_clean' in df.columns: col_tupi = 'tupi_clean'
        elif 'target_text' in df.columns: col_tupi = 'target_text'
        else: col_tupi = df.columns[1]
        
        print(f"   Columns identified: PT='{col_pt}' | Tupi='{col_tupi}'")
        df = df.dropna(subset=[col_pt, col_tupi])
        
        # Forward: PT -> Tupi 
        print(f"   ➡ Generating Forward (PT -> Tupi)...")
        preds_forward = translate_batch(df[col_pt].tolist(), "por_Latn", "grn_Latn")
        
        metrics_fwd = calculate_metrics(preds_forward, df[col_tupi].tolist(), "PT -> Tupi", dataset_name)
        final_results.append(metrics_fwd)
        
        # Save Forward CSV
        filename_fwd = f"translations_{dataset_name.lower()}_fwd_{FILE_TAG}.csv"
        path_fwd = OUT_PREDS / filename_fwd # Joining with pathlib
        
        pd.DataFrame({'source': df[col_pt], 'target': df[col_tupi], 'prediction': preds_forward}).to_csv(path_fwd, index=False)
        print(f"      Saved to: {path_fwd}")

        # Backward: Tupi -> PT 
        print(f"   ⬅ Generating Backward (Tupi -> PT)...")
        preds_backward = translate_batch(df[col_tupi].tolist(), "grn_Latn", "por_Latn")
        
        metrics_bwd = calculate_metrics(preds_backward, df[col_pt].tolist(), "Tupi -> PT", dataset_name)
        final_results.append(metrics_bwd)
        
        # Save Backward CSV
        filename_bwd = f"translations_{dataset_name.lower()}_bwd_{FILE_TAG}.csv"
        path_bwd = OUT_PREDS / filename_bwd
        
        pd.DataFrame({'source': df[col_tupi], 'target': df[col_pt], 'prediction': preds_backward}).to_csv(path_bwd, index=False)
        print(f"      Saved to: {path_bwd}")

    # Save final report
    if final_results:
        df_final = pd.DataFrame(final_results)
        df_final = df_final.sort_values(by=['Dataset', 'Direction'])
        
        print(f"\nFINAL RESULTS TABLE: {TABLE_NAME}")
        print(df_final.to_string(index=False))
        
        final_file = OUT_METRICS / f"FINAL_REPORT_NLLB_{FILE_TAG.upper()}.csv"
        df_final.to_csv(final_file, index=False)
        print(f"\nReport successfully saved to: {final_file}")
    else:
        print("No results generated.")

if __name__ == "__main__":
    main()