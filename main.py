import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from datetime import datetime
import os
from google.colab import drive

# 定義基礎路徑
base_path = '/YourBasePath/'

# 掛載 Google Drive
drive.mount('/content/drive')

# 構建完整的檔案路徑
file_path0 = os.path.join(base_path, 'ncr_ride_bookings.csv')

# 讀取 CSV 檔案
try:
    df = pd.read_csv(file_path0)
    print("CSV file loaded successfully. Shape:", df.shape)
    print("Columns:", df.columns.tolist())
except FileNotFoundError:
    print(f"Error: File '{file_path0}' not found. Please check the path and upload the file.")
    raise
except Exception as e:
    print(f"Error loading CSV file: {e}")
    raise

# 設定隨機種子
torch.manual_seed(42)
np.random.seed(42)

# 1. 資料預處理：讀取 CSV 並處理真實欄位
def load_and_preprocess_data(file_path=file_path0, seq_length=24):
    df = pd.read_csv(file_path)
    print("Initial DataFrame shape:", df.shape)
    print("Unique Booking Status values:", df['Booking Status'].unique() if 'Booking Status' in df.columns else "Column 'Booking Status' not found")

    if 'Booking Status' in df.columns:
        success_status = ['Completed', 'Success', 'success', 'completed']
        for status in success_status:
            if status in df['Booking Status'].values:
                df_success = df[df['Booking Status'] == status].copy()
                break
        else:
            raise ValueError("No recognized success status found in 'Booking Status'. Check column values.")
    else:
        raise ValueError("Column 'Booking Status' not found in the dataset.")

    print("Filtered Success DataFrame shape:", df_success.shape)

    df_success = df_success.dropna(subset=['Date', 'Time', 'Pickup Location', 'Ride Distance', 'Booking Value', 'Vehicle Type'])
    df_success['DateTime'] = pd.to_datetime(df_success['Date'] + ' ' + df_success['Time'], errors='coerce')
    df_success = df_success.dropna(subset=['DateTime'])
    df_success = df_success.sort_values('DateTime')

    df_success['Hour'] = df_success['DateTime'].dt.hour
    df_success['Date'] = df_success['DateTime'].dt.date

    le_location = LabelEncoder()
    df_success['Pickup_Encoded'] = le_location.fit_transform(df_success['Pickup Location'].astype(str))

    le_vehicle = LabelEncoder()
    df_success['Vehicle_Encoded'] = le_vehicle.fit_transform(df_success['Vehicle Type'].astype(str))

    agg_df = df_success.groupby(['Date', 'Hour', 'Pickup_Encoded']).agg({
        'Booking ID': 'count',
        'Ride Distance': 'mean',
        'Booking Value': 'mean',
        'Vehicle_Encoded': 'first'
    }).reset_index()
    agg_df.rename(columns={'Booking ID': 'Demand'}, inplace=True)

    print("Aggregated DataFrame shape:", agg_df.shape)
    if agg_df.empty:
        raise ValueError("Aggregated DataFrame is empty. Check grouping or filtering steps.")

    features = ['Hour', 'Pickup_Encoded', 'Ride Distance', 'Booking Value', 'Vehicle_Encoded']
    data = agg_df[features].values

    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data)
    print("Scaled data shape:", scaled_data.shape)

    X, y = [], []
    for i in range(len(scaled_data) - seq_length):
        X.append(scaled_data[i:i + seq_length])
        y.append(scaled_data[i + seq_length, 0])
    X, y = np.array(X), np.array(y)
    print("X shape:", X.shape, "y shape:", y.shape)

    return X, y, scaler, le_location.classes_.size, df_success  # 添加 df_success 作為返回值

# 2. 模型建構：CNN-LSTM with Attention
class CNNLSTMModel(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=64, cnn_filters=32, lstm_layers=2, num_locations=100, output_dim=1, dropout=0.2, seq_length=24):
        super(CNNLSTMModel, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.dropout = nn.Dropout(dropout)

        self.reduced_seq = seq_length // 2
        self.lstm_input_size = cnn_filters

        self.lstm = nn.LSTM(input_size=self.lstm_input_size, hidden_size=hidden_dim, num_layers=lstm_layers, batch_first=True)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        batch_size, seq_len, input_dim = x.size()
        x = x.permute(0, 2, 1)  # (batch, input_dim, seq_length)
        x = self.pool(self.relu(self.conv1(x)))
        x = x.permute(0, 2, 1)  # (batch, reduced_seq, cnn_filters)

        x, _ = self.lstm(x)
        x, _ = self.attention(x, x, x)
        x = self.dropout(x[:, -1, :])  # 最後時間步

        return self.fc(x)

# 3. 訓練與評估
def train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32, lr=0.001):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        num_batches = 0
        for i in range(0, len(X_train_tensor), batch_size):
            batch_X = X_train_tensor[i:i + batch_size]
            if batch_X.size(0) == 0:
                continue  # 跳過空批次
            batch_y = y_train_tensor[i:i + batch_size]

            optimizer.zero_grad()
            try:
                output = model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                num_batches += 1
            except RuntimeError as e:
                print(f"RuntimeError at batch {i}: {e}")
                continue

        if num_batches == 0:
            print(f"Epoch {epoch+1}: No valid batches processed.")
            break

        avg_train_loss = total_loss / num_batches
        train_losses.append(avg_train_loss)

        model.eval()
        with torch.no_grad():
            try:
                val_output = model(X_val_tensor)
                val_loss = criterion(val_output, y_val_tensor).item()
            except RuntimeError as e:
                print(f"Validation RuntimeError at epoch {epoch+1}: {e}")
                val_loss = float('inf')
            val_losses.append(val_loss)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}')

    return train_losses, val_losses

# 4. 主程式
if __name__ == "__main__":
    seq_length = 24
    try:
        X, y, scaler, num_locations, df_success = load_and_preprocess_data(file_path0, seq_length)
    except Exception as e:
        print(f"Error in data preprocessing: {e}")
        raise

    train_size = int(0.7 * len(X))
    val_size = int(0.15 * len(X))
    X_train, X_val, X_test = X[:train_size], X[train_size:train_size + val_size], X[train_size + val_size:]
    y_train, y_val, y_test = y[:train_size], y[train_size:train_size + val_size], y[train_size + val_size:]

    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_val shape: {X_val.shape}, y_val shape: {y_val.shape}")

    model = CNNLSTMModel(input_dim=5, hidden_dim=64, cnn_filters=32, lstm_layers=2, num_locations=num_locations, seq_length=seq_length)

    try:
        train_losses, val_losses = train_model(model, X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
    except Exception as e:
        print(f"Error during training: {e}")
        raise

    model.eval()
    with torch.no_grad():
        try:
            X_test_tensor = torch.FloatTensor(X_test)
            y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
            y_pred = model(X_test_tensor).numpy()

            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mse)
            print(f'\nTest Metrics - MSE: {mse:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}')
            print(f'目標達成：RMSE < 10% 基準？ (假設基準為資料變異標準差)')
        except Exception as e:
            print(f"Error during evaluation: {e}")

    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('CNN-LSTM Training and Validation Loss')
    plt.legend()
    plt.show()

    peak_hours = df_success[df_success['Hour'].between(17, 20)]['Pickup Location'].value_counts()
    print("\nHighest Pickup Location Top 5:", peak_hours.head())
    peak_hours.head(10).plot(kind='bar')
    plt.title('Peak Hour Pickup Location 需求')
    plt.show()