# 🧬 AI-driven Disease Progression Forecaster

An advanced machine learning system that predicts disease progression stages from temporal patient data using deep learning and dynamic time warping approaches.

## Overview

This project implements a novel approach to disease progression prediction by treating it as a temporal sequence modeling problem. Instead of traditional classification, we use GRU/Transformer architectures combined with dynamic time warping loss to better capture the temporal dynamics of disease progression.

### Key Features

- Temporal modeling using GRU-based architecture
- Custom Dynamic Time Warping (DTW) loss function
- Handling of sparse and missing temporal data
- Interpretable disease stage predictions
- Comprehensive evaluation metrics and visualizations
- Time-series data augmentation
- Hierarchical model architecture
- Advanced validation metrics for temporal sequences

## Technical Stack

- Python 3.8+
- PyTorch for deep learning
- scikit-learn for preprocessing and evaluation
- pandas for data manipulation
- matplotlib and seaborn for visualization
- pytorch-lightning for training
- wandb for experiment tracking

## Project Structure

```
├── data/                  # Data directory
│   ├── raw/              # Raw data files
│   └── processed/        # Processed data files
├── models/               # Saved model checkpoints
├── notebooks/            # Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_development.ipynb
│   └── 03_evaluation.ipynb
├── src/                  # Source code
│   ├── data.py          # Data loading and preprocessing
│   ├── models.py        # Model architectures
│   ├── losses.py        # Custom loss functions
│   └── evaluation.py    # Evaluation metrics and visualization
├── requirements.txt      # Project dependencies
└── README.md            # Project documentation
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/disease-progression-forecaster.git
cd disease-progression-forecaster
```

2. Create a virtual environment and activate it:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. **Data Preparation**: Place your temporal patient data in the `data/raw` directory.

2. **Exploration**: Use the notebooks in the `notebooks` directory to explore the data and understand the preprocessing pipeline.

3. **Training**: Train the model using the provided scripts:
```python
from src.models import DiseaseProgressionModel
from src.data import TemporalDataLoader

# Initialize data loader
data_loader = TemporalDataLoader()

# Train model
model = DiseaseProgressionModel(
    input_size=10,  # Number of features
    hidden_size=128,
    num_stages=5    # Number of disease stages
)
```

4. **Evaluation**: Use the evaluation module to assess model performance:
```python
from src.evaluation import compute_stage_metrics, plot_disease_progression

# Compute metrics
metrics = compute_stage_metrics(y_true, y_pred, stage_names)

# Visualize progression
plot_disease_progression(time_points, predictions, true_stages, patient_id)
```

## Model Architecture

The model uses a GRU-based architecture for temporal encoding, combined with a custom DTW loss function for better alignment of disease progression patterns. Key components include:

- Temporal encoding using GRU layers
- Custom DTW loss implementation
- Handling of variable-length sequences
- Stage prediction head

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{disease_progression_forecaster,
    title = {AI-driven Disease Progression Forecaster},
    author = {Your Name},
    year = {2025},
    url = {https://github.com/yourusername/disease-progression-forecaster}
}
```
=======
# AI-driven-Disease-Progression-Forecaster
AI-driven Disease Progression Forecaster
>>>>>>> 80824918aa5945460a93a7e4eb228390b6e3b2fe
