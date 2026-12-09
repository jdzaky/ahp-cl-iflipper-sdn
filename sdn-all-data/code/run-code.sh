#!/bin/bash

# Hentikan script seketika jika ada script Python yang gagal (exit code != 0)
set -e

# Konfigurasi Path
CODE_DIR="/media/dzaky/Data/TESISASLI/code/newcode/sdn-all-data/code"
PYTHON_BIN="/media/dzaky/Data/TESISASLI/code/sdn-env/bin/python3"
LOG_DIR="${CODE_DIR}/logs"

# Buat folder logs jika belum ada
mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/pipeline_${TIMESTAMP}.log"

# Daftar file yang akan dijalankan secara berurutan
SCRIPTS=(
    "01_simulate_and_label_ahp.py"
    "02_confident_learning_iflipper.py"
    "03_cv_f1_paired_ttest.py"
    "04_fairness_metrics.py"
    "04_1_confusion_f1_per_class.py"
    "05_feature_importance_mdi.py"
    "06_ablation_cl_vs_iflipper.py"
)

# Pindah ke direktori code agar relative path di dalam script Python aman
cd "$CODE_DIR"

# Minta kredensial sudo di awal agar tidak terputus di tengah jalan
sudo -v

echo "==================================================" | tee -a "$LOG_FILE"
echo "Memulai Pipeline Eksperimen SDN: $(date)" | tee -a "$LOG_FILE"
echo "==================================================" | tee -a "$LOG_FILE"

for script in "${SCRIPTS[@]}"; do
    echo "" | tee -a "$LOG_FILE"
    echo "[$(date +'%H:%M:%S')] >>> Menjalankan: $script" | tee -a "$LOG_FILE"
    
    START_TIME=$(date +%s)
    
    # Jalankan dengan sudo menggunakan python3 dari sdn-env
    sudo "$PYTHON_BIN" -u "$script" 2>&1 | tee -a "$LOG_FILE"
    
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    
    echo "[$(date +'%H:%M:%S')] <<< Selesai: $script (Durasi: ${DURATION}s)" | tee -a "$LOG_FILE"
done

echo "" | tee -a "$LOG_FILE"
echo "==================================================" | tee -a "$LOG_FILE"
echo "Seluruh pipeline selesai dengan sukses: $(date)" | tee -a "$LOG_FILE"
echo "Log tersimpan di: $LOG_FILE" | tee -a "$LOG_FILE"
echo "==================================================" | tee -a "$LOG_FILE"
