import os
from pathlib import Path
import re

scripts_dir = Path(r"c:\Users\User\Desktop\ui_crop_clf_lab\crop_ml_experiments\scripts")

def process_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    original = content

    # 1. Replace EMBEDDINGS_DIR.glob with rglob
    content = content.replace('.glob("*_train_X.npy")', '.rglob("*_train_X.npy")')

    # 2. Replace config.EMBEDDINGS_DIR / f"{model_id}...
    content = re.sub(
        r'config\.EMBEDDINGS_DIR\s*/\s*f"\{model_id\}_(train|test)_(X|y)\.npy"',
        r'config.get_model_emb_dir(model_id) / f"{model_id}_\1_\2.npy"',
        content
    )

    # 3. Replace emb / f"{model_id}...
    content = re.sub(
        r'emb\s*/\s*f"\{model_id\}_(train|test)_(X|y)\.npy"',
        r'config.get_model_emb_dir(model_id) / f"{model_id}_\1_\2.npy"',
        content
    )

    # 4. Handle train_labels_y.npy explicitly
    content = content.replace(
        'config.EMBEDDINGS_DIR / "train_labels_y.npy"',
        'config.get_model_emb_dir(model_id) / f"{model_id}_train_y.npy"'
    )
    content = content.replace(
        'config.EMBEDDINGS_DIR / "test_labels_y.npy"',
        'config.get_model_emb_dir(model_id) / f"{model_id}_test_y.npy"'
    )

    # 5. Fix basicConfig block
    logging_setup = """import logging
log = logging.getLogger(__name__)

def setup_logging(exp_name):
    log.setLevel(logging.INFO)
    if not log.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        log.addHandler(ch)
        
        log_file = config.LOGS_DIR / f"{exp_name}_{config.RUN_ID}.log"
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        log.addHandler(fh)
"""

    if "logging.basicConfig(" in content:
        # Regex to strip out basicConfig call safely
        content = re.sub(r'logging\.basicConfig\([\s\S]*?\]\n\)', '', content)
        # Also remove any stranded log = logging.getLogger(__name__) to avoid duplicates
        content = re.sub(r'log\s*=\s*logging\.getLogger\(__name__\)\n', '', content)
        
        # Inject our setup after the config import
        if "import config_v4 as config" in content:
            content = content.replace(
                "import config_v4 as config\n",
                "import config_v4 as config\n\n" + logging_setup
            )
            
        # Call setup_logging in main block
        if 'if __name__ == "__main__":' in content:
            # Try to extract a sensible exp_name from the script name
            script_name = filepath.stem
            content = content.replace(
                'if __name__ == "__main__":\n',
                f'if __name__ == "__main__":\n    setup_logging("{script_name}")\n'
            )

    if original != content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Updated {filepath.name}")

if __name__ == "__main__":
    for f in scripts_dir.glob("*.py"):
        process_file(f)
    print("Done")
