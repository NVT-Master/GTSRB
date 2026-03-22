# GTSRB Traffic Sign Recognition

German Traffic Sign Recognition Benchmark - Machine Learning Project

## Project Structure

```
BTL/
├── data/                    # All data files
│   ├── Meta/               # Class reference images (43 signs)
│   ├── Test/               # Test images
│   ├── Train/              # Training images
│   ├── Meta.csv            # Metadata for class images
│   ├── Train.csv           # Training labels
│   ├── Test.csv            # Test labels
│   ├── Train_cleaned.csv   # Cleaned training data
│   └── Test_cleaned.csv    # Cleaned test data
├── outputs/                 # All outputs
│   ├── figures/            # Generated charts and visualizations
│   ├── models/             # Trained models (.keras, .pkl)
│   └── results/            # Result CSV files
├── docs/                    # Documentation
│   ├── HUONG_DAN_GTSRB.md  # Vietnamese guide
│   └── *.pdf               # Assignment documents
├── notebooks/               # Jupyter notebooks
│   ├── GTSRB_Final.ipynb   # Main notebook
│   ├── train_model.ipynb   # Model training
│   └── data_cleaning_visualization.ipynb
├── src/                     # Source code
│   ├── gtsrb_pipeline.py   # Training pipeline
│   └── streamlit_app.py    # Web application
├── requirements.txt
├── run_app.bat             # Windows script to run app
└── README.md
```

## Installation

```bash
# Create conda environment
conda create -n gtsrb python=3.10
conda activate gtsrb

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Run Streamlit App

```bash
# From project root
streamlit run src/streamlit_app.py

# OR use the batch script (Windows)
run_app.bat
```

### 2. Train Models (Pipeline)

```bash
cd BTL
python src/gtsrb_pipeline.py --data-dir data --output-dir outputs
```

### 3. Use Jupyter Notebooks

Open notebooks in `notebooks/` folder with VS Code or Jupyter Lab.

## Models

| Model | Accuracy | F1-Score |
|-------|----------|----------|
| CNN | 89.3% | 89.1% |
| HOG + SVM | 89.0% | 88.5% |
| HOG + Random Forest | 88.6% | 88.1% |
| VGG16 | 49.6% | 45.8% |
| ResNet50 | 19.5% | 13.5% |

## Features

- **Prediction**: Upload image to predict traffic sign class
- **Batch Prediction**: Process multiple images at once
- **Class Gallery**: View all 43 traffic sign classes
- **Model Comparison**: Compare model performance metrics
- **Export Results**: Download predictions as CSV

## Dataset

- **Source**: [GTSRB on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- **Classes**: 43 traffic sign types
- **Training Images**: ~39,000
- **Test Images**: ~12,630
