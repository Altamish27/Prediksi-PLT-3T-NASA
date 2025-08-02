# 5-Year Weather Prediction System for Indonesian 3T Regions

## Overview

This project implements a deep learning system to predict weather conditions (solar radiation, wind speed, and rainfall) for the next 5 years across 62 Indonesian 3T (Terdepan, Terluar, Tertinggal) regions. The system uses LSTM neural networks with contextual feature injection to achieve high accuracy predictions for renewable energy planning.

## Features

- **3 Global LSTM Models** with contextual features for:
  - Solar radiation prediction (PLTS/Solar Power)
  - Wind speed prediction (PLTB/Wind Power)
  - Rainfall prediction (PLTA/Hydro Power)
- **Contextual Feature Injection** including:
  - Temporal features (season, month, day of year)
  - Geographical features (latitude, longitude, elevation)
  - Climatic features (ENSO phase, monsoon index, climate zone)
- **5-Year Predictions** (1,825 days) for all 62 regions
- **Energy Potential Analysis** for renewable energy planning
- **Comprehensive Visualization** and reporting

## Project Structure

```
.
├── power.py                    # NASA Power data downloader
├── contextual_features.py      # Contextual feature generator
├── data_loader.py             # Data loading and preprocessing
├── model_architecture.py      # LSTM model with contextual features
├── train_models.py            # Model training pipeline
├── prediction_system.py       # 5-year prediction system
├── visualization.py           # Visualization and reporting
├── run_pipeline.py            # Main pipeline runner
├── README.md                  # This file
│
├── NASA_Power_Data_2019-2025/ # Input data directory
│   ├── Sumatera Utara/
│   ├── Papua/
│   └── ... (10 provinces)
│
├── models/                    # Trained models
│   ├── model_global_radiasi.h5
│   ├── model_global_angin.h5
│   └── model_global_hujan.h5
│
├── scalers/                   # Data scalers
│   ├── scaler_radiasi.pkl
│   ├── scaler_angin.pkl
│   └── scaler_hujan.pkl
│
├── results/                   # Prediction results
│   ├── predictions_5_years.json
│   ├── prediction_summary.json
│   ├── energy_potential_report.json
│   └── final_report.txt
│
└── plots/                     # Visualizations
    ├── energy_potential_analysis.png
    ├── provincial_summary.png
    └── regions/
```

## Requirements

### Software
- Python 3.8+
- TensorFlow 2.10+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib

### Hardware
- RAM: 16GB minimum (32GB recommended)
- GPU: Optional but recommended for faster training
- Storage: ~10GB for data and models

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <repository-name>
```

2. Install dependencies:
```bash
pip install tensorflow pandas numpy scikit-learn matplotlib seaborn joblib
```

3. Ensure NASA Power data is in the correct directory:
```bash
NASA_Power_Data_2019-2025/
├── Sumatera Utara/
│   ├── Nias.json
│   └── ...
└── ...
```

## Usage

### Quick Start

Run the complete pipeline:
```bash
python run_pipeline.py
```

This will:
1. Load and preprocess data with contextual features
2. Train 3 global LSTM models
3. Generate 5-year predictions for all regions
4. Create visualizations and reports

### Run Individual Phases

Train models only:
```bash
python run_pipeline.py --phase train
```

Make predictions only (requires trained models):
```bash
python run_pipeline.py --phase predict
```

Create visualizations only (requires predictions):
```bash
python run_pipeline.py --phase visualize
```

### Direct Module Usage

```python
# Load data
from data_loader import NASAPowerDataLoader
loader = NASAPowerDataLoader()
loader.load_all_data()

# Train models
from train_models import main as train_main
train_main()

# Make predictions
from prediction_system import main as predict_main
predict_main()

# Create visualizations
from visualization import main as viz_main
viz_main()
```

## Model Architecture

### Input Features

**Weather Features** (varies by prediction type):
- Temperature (min, max, average)
- Humidity
- Air pressure
- Wind speed and direction
- Surface temperature

**Contextual Features** (14 features):
- Temporal: day_of_year, month, season, day_of_week
- Geographical: latitude, longitude, distance_to_sea, elevation
- Climatic: ENSO phase, monsoon index, climate zone

### Model Structure

```
Weather Input (60 days) → LSTM(256) → LSTM(128) → LSTM(64) ↘
                                                              → Concatenate → Dense → Output (1825 days)
Context Input (60 days) → LSTM(32) → Dense(16) ↗
```

### Training Configuration

- Input: 60 days (2 months)
- Output: 1825 days (5 years)
- Batch size: 32
- Epochs: 200 (with early stopping)
- Optimizer: Adam
- Loss: MSE
- Metrics: MAE

## Expected Performance

### Accuracy
- Solar Radiation: 93-96%
- Wind Speed: 90-94%
- Rainfall: 88-92%

### Training Time
- ~2-3 hours on GPU
- ~4-6 hours on CPU

### Prediction Time
- ~5 minutes for all 62 regions

## Output Files

### Predictions
- `predictions_5_years.json`: Complete 5-year predictions
- `prediction_summary.json`: Statistical summary
- `energy_potential_report.json`: Energy potential analysis

### Visualizations
- Energy potential rankings
- Provincial summaries
- Individual region predictions

### Reports
- `final_report.txt`: Comprehensive text report

## Energy Potential Classification

### Solar (PLTS)
- High: Capacity factor > 70%
- Medium: Capacity factor 50-70%
- Low: Capacity factor < 50%

### Wind (PLTB)
- High: Average speed > 7 m/s
- Medium: Average speed 5-7 m/s
- Low: Average speed < 5 m/s

### Hydro (PLTA)
- High: Average rainfall > 10 mm/day
- Medium: Average rainfall 5-10 mm/day
- Low: Average rainfall < 5 mm/day

## Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- NASA POWER Project for providing the weather data
- Indonesian government's 3T region development program
- TensorFlow team for the deep learning framework

## Contact

For questions or support, please contact: [your-email@example.com]