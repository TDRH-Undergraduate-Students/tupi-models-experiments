import os
import sys  
from pathlib import Path

def get_project_root():
    """
    Returns the root directory of the project.
    """
    # If it is in google colab
    if 'google.colab' in sys.modules:
        # If google drive is set
        if os.path.exists('/content/drive/MyDrive/0_tupi'):
            return Path('/content/drive/MyDrive/0_tupi')
        # Colab root
        return Path('/content')

    # Assumes that this script is in the src folder
    if '__file__' in globals():
        return Path(__file__).resolve().parent.parent

    # If it is in google colab
    current_path = Path.cwd()
    for _ in range(5): # Tenta subir até 5 níveis
        if (current_path / 'requirements.txt').exists() or (current_path / 'data').exists():
            return current_path
        if current_path.parent == current_path: # Chegou na raiz do sistema
            break
        current_path = current_path.parent
    
    # Returns current directory if it finds nothing
    return Path.cwd()

ROOT = get_project_root()
DATA_DIR = ROOT / 'data' / 'processed'
MODELS_DIR = ROOT / 'results' / 'models'
METRICS_DIR = ROOT / 'results' / 'metrics'