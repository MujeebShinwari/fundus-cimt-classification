# Directory Structure
fundus-cimt-classification/
├── config.py                    # Configuration and hyperparameters
├── database.py                  # Data loading utilities
├── train.py                     # Training functions
├── test.py                      # Evaluation functions
├── main.py                      # Main execution script (generates splits)
├── README.md                    # Documentation with dataset instructions
├── requirements.txt             # Dependencies
├── .gitignore                   # Git ignore file
├── data_split_protocol.csv      # OUR PAPER'S SPLIT (for reference only)
└── data/                        # 📁 DATASET DIRECTORY (USER MUST CREATE)
    ├── raw/                     #    - Place all fundus images here
    │   ├── patient_001_left.jpg
    │   ├── patient_001_right.jpg
    │   ├── patient_002_left.jpg
    │   └── ...
    └── data_info.json           #    - Metadata from Figshare

# Fundus CIMT Classification

Dataset avaiable here: [China Fundus CIMT dataset](https://springernature.figshare.com/articles/dataset/High-resolution_fundus_images_for_ophthalmomics_and_early_cardiovascular_disease_prediction_China_Fundus_Carotid_Intima-Media_Thickness_dataset/27907056).

## 📁 Repository Structure
fundus-cimt-classification/
├── config.py # Configuration parameters
├── database.py # Data loading utilities
├── train.py # Training functions
├── test.py # Evaluation functions
├── main.py # Main execution script (generates splits)
├── data_split_protocol.csv #  OUR PAPER'S EXACT SPLIT (for reference)
├── README.md # This file
├── requirements.txt # Dependencies
├── .gitignore # Git ignore rules
└── data/ # 📁 YOU MUST CREATE THIS (see below)
    ├── raw/ # Place all fundus images here
    └── data_info.json # Metadata from Figshare



## 📥 Dataset Setup

### Step 1: Download from Figshare
Download the dataset from:  
[https://springernature.figshare.com/articles/dataset/High-resolution_fundus_images_for_ophthalmomics_and_early_cardiovascular_disease_prediction_China_Fundus_Carotid_Intima-Media_Thickness_dataset/27907056](https://springernature.figshare.com/articles/dataset/High-resolution_fundus_images_for_ophthalmomics_and_early_cardiovascular_disease_prediction_China_Fundus_Carotid_Intima-Media_Thickness_dataset/27907056)

### Step 2: Create Directory Structure
Create the following structure in the project root:
data/
├── raw/ # Extract all fundus images here
│ ├── patient_001_left.jpg
│ ├── patient_001_right.jpg
│ ├── patient_002_left.jpg
│ └── ...
└── data_info.json # Metadata file (included in download)



### Step 3: Verify Paths in config.py
The default paths in `config.py` are:
```python
DATA_ROOT = "../data/"           # Points to data/ folder
RAW_IMAGE_DIR = os.path.join(DATA_ROOT, "raw")     # data/raw/
METADATA_PATH = os.path.join(DATA_ROOT, "data_info.json")  # data/data_info.json
Adjust these if your data is located elsewhere.

🔬 Reproducing Our Results
The code generates 5-fold splits dynamically using a fixed seed (42). However, to exactly reproduce our paper's results, you must use the provided data_split_protocol.csv file.

Option 1: Reproduce Our Exact Results (Use Our Split)
python
# In main.py, replace the generated protocol with:
protocol_df = pd.read_csv('data_split_protocol.csv', index_col=0)
Option 2: Generate New Splits
Run the code as-is to generate new random splits (results will differ slightly).

🚀 Quick Start
bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up dataset as described above

# 3. Run with generated splits
python main.py

# (Optional) Modify main.py to use our paper's split for exact reproduction
📊 Data Split Protocol
The file data_split_protocol.csv contains the exact patient assignments used in our paper:

5-fold stratified cross-validation

Patient-level splitting (no data leakage)

Format: Each row shows a patient's role across all 5 folds

