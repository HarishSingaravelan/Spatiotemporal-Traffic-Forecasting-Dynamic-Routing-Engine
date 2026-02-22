# Spatiotemporal Traffic Forecasting & Dynamic Routing Engine

An end-to-end Python pipeline that bridges Deep Learning (Graph Neural Networks) with Operations Research (A* Search) to dynamically optimize vehicle routing based on predicted traffic congestion. 

This project simulates a decoupled microservice architecture: a forecasting engine predicts future road network states using historical fleet/sensor data, and a separate routing engine calculates ETA-optimized paths across real-world geospatial graphs.

## 🚀 System Architecture

This pipeline is split into two independent modules communicating via a serialized JSON bridge:

1. **AI Traffic Forecaster (`train_forecast.py`)**
   * Uses a **Diffusion Convolutional Recurrent Neural Network (DCRNN)** via PyTorch Geometric Temporal.
   * Ingests high-volume spatiotemporal data (PeMS-BAY dataset: 326 sensors, 6 months of 5-minute interval traffic speeds).
   * Models the physical road network as a mathematical graph to predict future traffic speeds.
   * Exports predictions to `traffic_predictions.json`.

2. **Dynamic Routing Engine (`dynamic_routing.py`)**
   * Uses **OSMnx** and **NetworkX** to download and construct real-world drivable graph networks (Palo Alto, CA).
   * Ingests the AI-predicted speeds and dynamically updates graph edge weights (travel times).
   * Executes a custom **A* Search Algorithm** with a physics-based spatial heuristic to navigate around predicted congestion and minimize total ETA.
   * Visualizes the final optimized route using Matplotlib.

## 🛠️ Tech Stack
* **Machine Learning:** PyTorch, PyTorch Geometric Temporal
* **Operations Research & Geospatial:** OSMnx, NetworkX
* **Data Processing:** Pandas, NumPy, PyTables (HDF5)
* **Visualization:** Matplotlib

## 📦 Installation & Setup

**1. Clone the repository**
```bash
git clone https://github.com/YourUsername/TrafficPrediction.git
cd TrafficPrediction
```

**2. Install Core Dependencies**
```bash
pip install pandas tables numpy osmnx networkx matplotlib tqdm
```

**3. Install PyTorch & PyTorch Geometric**

Note: Ensure your PyTorch installation matches your system's CUDA version for GPU acceleration.

```bash
# Example for CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install torch_geometric
pip install torch-geometric-temporal
```

## 🗄️ Dataset Preparation

This project uses the PeMS-BAY benchmark dataset. You must download the raw data files manually:

1. Create a `data/` directory in the root folder.
2. Download the following two files from Zenodo (Record 4263971):
   * `pems-bay.h5` (Historical time-series speed data)
   * `adj_mx_bay.pkl` (Graph adjacency matrix / edge weights)
3. Place both files directly into the `data/` directory.

## 🚦 Usage

### Step 1: Train the Model and Generate Predictions

Run the PyTorch forecasting engine. This will load the local HDF5 data, train the DCRNN model on the spatiotemporal graph, and output a `traffic_predictions.json` file.

```bash
python train_forecast.py
```

### Step 2: Execute Dynamic Routing

Run the OSMnx routing engine. This script reads the JSON predictions, maps them to the Palo Alto OpenStreetMap graph, dynamically adjusts the edge weights, and calculates the A* shortest path.

```bash
python dynamic_routing.py
```

## 📊 Output

The console will output the total number of intersections traversed, and a Matplotlib window will launch displaying the AI-optimized route plotted cleanly over the Palo Alto road network.