import os
import shutil
from pathlib import Path

def clear_cuad_cache():
    """
    Finds and forcibly deletes the corrupted 'theatticusproject___cuad'
    dataset cache folder.
    """
    try:
        # Get the Hugging Face cache directory
        # By default, it's C:\Users\ash91\.cache\huggingface
        cache_home = os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
        
        # Target the specific corrupted dataset folder
        corrupted_dir = Path(cache_home) / "datasets" / "theatticusproject___cuad"

        print(f"Attempting to delete folder at: {corrupted_dir}")

        # Check if it exists
        if corrupted_dir.exists() and corrupted_dir.is_dir():
            # Forcibly delete the entire directory tree
            shutil.rmtree(corrupted_dir)
            print("\n[SUCCESS] Successfully deleted corrupted cache folder.")
            print("You can now re-run 'explore_data.py'.")
        else:
            print("\n[INFO] Cache folder not found. It might already be gone.")
            print("You can try re-running 'explore_data.py'.")

    except PermissionError:
        print("\n[ERROR] PermissionError!")
        print("Could not delete the folder. Please close all Python terminals/editors")
        print(f"and try running 'python clear_cache.py' again. If it fails,")
        print(f"you MUST manually delete the folder: {corrupted_dir}")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

if __name__ == "__main__":
    clear_cuad_cache()