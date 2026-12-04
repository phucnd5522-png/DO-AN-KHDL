from pathlib import Path

# Thư mục gốc hiện tại (chứa data/, notebook/, src/, venv/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dữ liệu trong thư mục data/
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"          # Đổi thành DATA_DIR nếu file raw nằm thẳng trong data/
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Thư mục lưu model và kết quả
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# Tên file mặc định (chỉnh lại cho khớp tên file thật trong thư mục data/)
DEFAULT_RAW_FILE = "PS_20174392719_1491204439457_log.csv"
DEFAULT_CLEAN_FILE = "data_clean.csv"
DEFAULT_PROCESSED_FILE = "paysim_processed.npz"
PREPROCESSOR_FILE = "paysim_preprocessor.joblib"