# Uber Demand Prediction with CNN-LSTM

## Overview
This project develops a deep learning model to predict Uber ride demand and analyze customer behavior patterns using the 2024 Uber Ride Analytics Dataset. By integrating Convolutional Neural Networks (CNN) and Long Short-Term Memory (LSTM) networks, the model captures spatial-temporal dynamics to support dynamic pricing, vehicle scheduling, and revenue optimization.

## Project Goals
- **Demand Prediction**: Build a CNN-LSTM model to forecast Uber demand with RMSE below 10% of the data variance baseline.
- **Behavior Analysis**: Identify customer behavior patterns (e.g., peak hour preferences) and quantify their impact on demand.
- **Operational Enhancement**: Integrate the model into company systems for dynamic pricing and vehicle allocation to boost revenue.

## Dataset
- **Source**: Kaggle - Uber Data Analytics Dashboard 2024
- **Details**: Contains ~150,000 ride records with 21 columns, including `Date`, `Time`, `Pickup Location`, `Ride Distance`, `Booking Value`, and `Vehicle Type`. After filtering for successful rides (`Completed`), ~93,000 records are used.
- **Preprocessing**: Aggregated by date, hour, and location, normalized with MinMaxScaler, and formatted into 24-hour time windows.

## Technical Details
- **Model**: CNN-LSTM with attention mechanism
  - CNN extracts spatial features (e.g., demand hotspots).
  - LSTM models temporal dependencies (e.g., hourly trends).
  - Attention enhances focus on key features.
- **Framework**: PyTorch
- **Features**: `Hour`, `Pickup_Encoded`, `Ride Distance`, `Booking Value`, `Vehicle_Encoded`
- **Evaluation Metrics**: MSE, MAE, RMSE, R²
- **Results**: Achieved RMSE of 0.0611 and R² of 0.9339 on the test set.

## Usage
### Prerequisites
- Python 3.7+
- Libraries: `numpy`, `pandas`, `torch`, `sklearn`, `matplotlib`

### Steps
1. **Upload Data**: Place `ncr_ride_bookings.csv` in the `/kaggle/input/uber-data/` directory (or adjust `file_path` in the notebook).
2. **Run Notebook**: Execute the `uber_demand_prediction.ipynb` file in a Kaggle Notebook environment.
3. **Output**: View training/validation loss curves, test metrics, and peak hour demand bar charts.

### Notebook
- File: `uber_demand_prediction.ipynb`
- Instructions: Run cells sequentially to preprocess data, train the model, and visualize results.

## Installation
```bash
pip install numpy pandas torch scikit-learn matplotlib