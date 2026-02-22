import torch
import torch.nn.functional as F
import json
import numpy as np
import pandas as pd
import pickle
from torch_geometric_temporal.signal import StaticGraphTemporalSignal
from torch_geometric_temporal.signal import temporal_signal_split
from torch_geometric_temporal.nn.recurrent import DCRNN
from tqdm import tqdm

class TrafficForecastEngine(torch.nn.Module):
    def __init__(self, node_features, hidden_dim):
        super(TrafficForecastEngine, self).__init__()
        self.recurrent = DCRNN(in_channels=node_features, out_channels=hidden_dim, K=2)
        self.linear = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, edge_weight):
        h = self.recurrent(x, edge_index, edge_weight)
        h = F.relu(h)
        return self.linear(h)

def load_local_pems_data(h5_filepath, pkl_filepath):
    print("Loading local PeMS-BAY dataset...")
    
    # 1. Load the adjacency matrix (graph structure)
    with open(pkl_filepath, 'rb') as f:
        sensor_ids, sensor_id_to_ind, adj_mx = pickle.load(f, encoding='latin1')
    
    # 2. Extract edge_index and edge_weight from the adjacency matrix
    edges = np.nonzero(adj_mx)
    edge_index = np.vstack((edges[0], edges[1]))
    edge_weight = adj_mx[edges]
    
    # 3. Load the time-series traffic speed data
    df = pd.read_hdf(h5_filepath)
    num_nodes = df.shape[1]
    
    # The data needs to be structured as (nodes, features, time_steps)
    # Feature 1: Speed. Feature 2: Time of day (normalized)
    time_series = df.values
    time_of_day = (df.index.values - df.index.values.astype("datetime64[D]")) / np.timedelta64(1, "D")
    
    # We will use 12 historical steps (1 hour) to predict the next 1 step (5 mins)
    num_historical_steps = 12
    num_future_steps = 1
    total_steps = len(time_series) - num_historical_steps - num_future_steps + 1
    
    # Prepare features (x) and targets (y)
    x = np.zeros((num_nodes, 2, num_historical_steps, total_steps))
    y = np.zeros((num_nodes, total_steps))
    
    print("Structuring time-series data...")
    for t in tqdm(range(total_steps), desc="Formatting Snapshots"):
        # Historical speeds for this window
        window_speeds = time_series[t : t + num_historical_steps, :].T
        # Historical time-of-day for this window
        window_tod = np.tile(time_of_day[t : t + num_historical_steps], (num_nodes, 1))
        
        x[:, 0, :, t] = window_speeds
        x[:, 1, :, t] = window_tod
        
        # Target speed is the immediate next time step
        y[:, t] = time_series[t + num_historical_steps, :]

    # Return the PyTorch Geometric Temporal dataset object
    dataset = StaticGraphTemporalSignal(
        edge_index=edge_index,
        edge_weight=edge_weight,
        features=list(x.transpose(3, 0, 1, 2)),
        targets=list(y.T)
    )
    return dataset

def main():
    print("Initializing PyTorch Forecasting Engine...")
    
    # Use our new local loader instead of PemsBayDatasetLoader()
    dataset = load_local_pems_data(
        h5_filepath='data/pems-bay.h5', 
        pkl_filepath='data/adj_mx_bay.pkl'
    )
    
    train_dataset, test_dataset = temporal_signal_split(dataset, train_ratio=0.8)
    
    # Note: We now have 12 historical steps per feature, so node_features is 24 (12 speeds + 12 times)
    model = TrafficForecastEngine(node_features=24, hidden_dim=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.MSELoss()
    
    model.train()
    # We will train on the first 500 snapshots to test the pipeline quickly
    subset = [snapshot for i, snapshot in enumerate(train_dataset) if i < 500]
    
    for time_snapshot in tqdm(subset, desc="Training (Subset)"):
        # Reshape the input to flatten the time dimension into features
        # from (nodes, 2, 12) -> (nodes, 24)
        x = time_snapshot.x.reshape(time_snapshot.x.shape[0], -1)
        x = torch.FloatTensor(x)
        y = torch.FloatTensor(time_snapshot.y)
        edge_weight = torch.FloatTensor(time_snapshot.edge_attr)
        edge_index = torch.LongTensor(time_snapshot.edge_index)

        optimizer.zero_grad()
        y_hat = model(x, edge_index, edge_weight)
        loss = criterion(y_hat.squeeze(), y)
        loss.backward()
        optimizer.step()
        
    print("\nGenerating future traffic predictions...")
    model.eval()
    with torch.no_grad():
        last_snapshot = next(iter(test_dataset))
        x = torch.FloatTensor(last_snapshot.x.reshape(last_snapshot.x.shape[0], -1))
        edge_index = torch.LongTensor(last_snapshot.edge_index)
        edge_weight = torch.FloatTensor(last_snapshot.edge_attr)
        
        future_speeds_tensor = model(x, edge_index, edge_weight)
    
    predictions_list = future_speeds_tensor.squeeze().tolist()
    
    print("Exporting predictions to JSON...")
    with open('traffic_predictions.json', 'w') as f:
        json.dump(predictions_list, f, indent=4)
        
    print("Success: traffic_predictions.json created.")

if __name__ == "__main__":
    main()