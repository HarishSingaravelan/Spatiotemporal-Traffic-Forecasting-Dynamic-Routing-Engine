import json
import osmnx as ox
import networkx as nx
import random
import re
import matplotlib.pyplot as plt

def load_predictions(filepath):
    """Loads the AI predictions from the PyTorch JSON export."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: {filepath} not found. Run train_forecast.py first.")
        return None

def clean_maxspeed(speed_data, default=30.0):
    """Extracts the numeric speed value from messy OSM data."""
    # If it's a list (e.g., different speeds for different lanes), grab the first one
    if isinstance(speed_data, list):
        speed_data = speed_data[0]
        
    # If it's already a clean number, return it
    if isinstance(speed_data, (int, float)):
        return float(speed_data)
        
    # Use regex to find the first sequence of digits in the string
    match = re.search(r'\d+', str(speed_data))
    if match:
        return float(match.group())
    else:
        # Fallback if no numbers are found (e.g., 'signals' or 'none')
        return float(default)

def main():
    print("Loading traffic predictions from JSON...")
    predictions = load_predictions('traffic_predictions.json')
    if not predictions:
        return

    print("Downloading Palo Alto road network...")
    G = ox.graph_from_place("Palo Alto, California, USA", network_type='drive')
    
    # Map predictions to the graph (Simulated bridge for demonstration)
    edge_ids = []
    for u, v, key, data in G.edges(keys=True, data=True):
        osm_id = data.get('osmid')
        edge_ids.append(osm_id[0] if isinstance(osm_id, list) else osm_id)
        
    sampled_edges = random.sample(edge_ids, min(len(predictions), len(edge_ids)))
    predicted_speeds_dict = dict(zip(sampled_edges, predictions))
    
    print("Applying dynamic weights to graph edges...")
    for u, v, key, data in G.edges(keys=True, data=True):
        edge_id = data.get('osmid')
        edge_id = edge_id[0] if isinstance(edge_id, list) else edge_id
        length_meters = data['length']
        
        if edge_id in predicted_speeds_dict:
            speed_mps = max(predicted_speeds_dict[edge_id] * 0.44704, 1.0)
            data['dynamic_travel_time'] = length_meters / speed_mps
        else:
            # Use our new cleaning function here!
            fallback_mph = clean_maxspeed(data.get('maxspeed', 30))
            data['dynamic_travel_time'] = length_meters / max((fallback_mph * 0.44704), 1.0)

    nodes = list(G.nodes)
    start_node, end_node = nodes[100], nodes[-100]
    
    print(f"Running A* Search from {start_node} to {end_node}...")
    def astar_heuristic(n1, n2):
        # Updated to the new OSMnx v2.0+ syntax
        dist = ox.distance.great_circle(G.nodes[n1]['y'], G.nodes[n1]['x'], 
                                        G.nodes[n2]['y'], G.nodes[n2]['x'])
        return dist / 30.0
         

    ai_route = nx.astar_path(G, start_node, end_node, weight='dynamic_travel_time', heuristic=astar_heuristic)
    
    print("\n--- RESULTS ---")
    print(f"AI-Optimized A* Path calculated successfully across {len(ai_route)} intersections.")

    print("\nVisualizing the AI-Optimized Route...")
    
    # Plot the graph and the route visually
    fig, ax = ox.plot.plot_graph_route(
        G, 
        ai_route, 
        route_color="cyan", 
        route_linewidth=4, 
        node_size=0, 
        bgcolor="#111111" # Dark mode background
    )
    
    plt.show()

if __name__ == "__main__":
    main()

