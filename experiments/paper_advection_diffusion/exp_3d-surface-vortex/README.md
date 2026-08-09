# Experiment: 3D Surface with Vortex Flow

This experiment creates and visualizes a vortex flow on a 3D smooth surface, demonstrating directed graph signal processing on a curved 3D manifold.

## Overview

The experiment generates a directed graph embedded on various 3D smooth surfaces with a circular vortex flow pattern. This provides an interesting test case for:
- Graph signal processing on 3D surfaces
- Advection-diffusion operators on directed graphs
- Flow visualization on curved manifolds
- Visualization of vortex harmonics on different geometries

## Available Surface Types

The experiment supports three different smooth surfaces:

### 1. Inverted Parabola (Bowl-Shaped)
- **Equation**: `z = -(x² + y²) / scale`
- **Shape**: Downward-opening paraboloid (bowl)
- **Config**: `config_inverted_parabola.json`
- **Characteristics**: Uniform negative curvature, symmetric in all directions

### 2. Two-Hole Curve (Wave-Like)
- **Equation**: `z = sin(πx) * sin(πy) / scale`
- **Shape**: Saddle-like surface with four peaks
- **Config**: `config_two_hole_curve.json`
- **Characteristics**: Alternating positive and negative regions, periodic structure

### 3. Hyperbolic Paraboloid (Saddle Surface) ⭐ NEW
- **Equation**: `z = (x² - y²) / scale`
- **Shape**: Classic saddle with opposing curvatures
- **Config**: `config_hyperbolic_paraboloid.json` (default)
- **Characteristics**: Positive curvature along x-axis, negative along y-axis - excellent for visualizing vortex harmonics

## Objectives

1. Generate a 3D smooth surface using one of the available surface types
2. Create a directed graph with nodes positioned on the surface
3. Apply a counter-clockwise vortex flow pattern centered on the surface
4. Visualize the complete structure in 3D with flow arrows
5. Visualize vortex harmonics (eigenvectors) on the surface
6. Provide graph data compatible with Gyraph's Graph class

## Running the Experiment

```bash
# From the repository root
cd experiments/paper_advection_diffusion/exp_3d-surface-vortex

# Run with default surface (hyperbolic paraboloid)
python code/experiment.py

# To use a different surface, modify config/config.json
# or copy one of the pre-configured files:
# cp config/config_inverted_parabola.json config/config.json
# cp config/config_two_hole_curve.json config/config.json
# cp config/config_hyperbolic_paraboloid.json config/config.json
```

## Configuration

The experiment is controlled by parameters in `config/config.json`:

- **surface_type** (str): Type of surface to use (default: "hyperbolic_paraboloid")
  - Options: "inverted_parabola", "two_hole_curve", "hyperbolic_paraboloid"
- **grid_size** (int): Number of grid points along each axis (default: 100)
  - Total nodes = grid_size²
- **parabola_scale** (float): Controls the curvature of the surface (default: 2.0)
  - Smaller values create steeper surfaces
- **curve_scale** (float): Scaling factor for the surface coordinates (default: 1)
- **vortex_radius** (int): Radius of the vortex in grid units (default: 6)
  - Nodes within this radius participate in the vortex flow
- **max_distance** (float): Maximum distance between connected nodes (default: 2.5)
  - Controls edge connectivity in the vortex
- **arrow_scale** (float): Visual scale of flow arrows in the plot (default: 0.5)
- **upsample_factor** (int): Upsampling factor for smoother visualization (default: 4)
- **upsample_smooth_s** (float): Smoothing parameter for interpolation (default: 1)

## Outputs

The experiment generates the following files in the `results/` directory:

1. **3d_inverted_parabola_vortex.png** - 3D visualization showing:
   - The inverted parabola surface (semi-transparent colored surface)
   - Graph nodes (red points)
   - Directed edges with flow arrows (blue arrows showing vortex direction)

2. **adjacency_matrix.npy** - NumPy array containing the weighted adjacency matrix
   - Shape: (N, N) where N is the number of nodes
   - Can be loaded with `np.load()`

3. **graph_edges.txt** - Text file listing all directed edges
   - Format: one edge per line as "source_node target_node"

4. **experiment_results.json** - Metadata including:
   - Configuration parameters used
   - Timestamp
   - Number of nodes in the graph

## Using with Graph Class

The generated graph can be used with Gyraph's Graph class for signal processing:

```python
import numpy as np
from gyraph.graphs import Graph

# Load the adjacency matrix
adj_matrix = np.load("results/adjacency_matrix.npy")

# Create Graph instance
graph = Graph(adj_matrix=adj_matrix)

# Set an operator (e.g., advection-diffusion)
graph.set_operator(name="advection_diffusion", in_degree=True)

# Use for graph signal processing...
```

See `code/example_graph_usage.py` for a complete example.

## Graph Structure

- **Type**: Directed graph (DiGraph)
- **Nodes**: Positioned on an inverted parabola surface in 3D space
- **Edges**: Form a vortex pattern with counter-clockwise flow
- **Properties**:
  - Regular grid structure in 2D parameter space
  - 3D embedding with height z = -(x² + y²) / scale
  - Circular flow pattern within specified radius
  - Suitable for studying advection-diffusion dynamics

## Visualization Details

The 3D plot shows:
- **Surface**: The inverted parabola provides the geometric context
- **Nodes**: Red points show where graph vertices are located
- **Edges**: Blue lines connecting nodes according to the vortex pattern
- **Arrows**: Blue arrows indicate flow direction at each edge
- **Viewing angle**: Set to elevation=25°, azimuth=45° for optimal viewing

## Sub-experiments

| Sub-experiment | Description |
|----------------|-------------|
| `run_experiment` | Creates and visualizes the 3D vortex graph on a smooth surface with directed edges and flow arrows |
| `run_experiment2` | Visualizes a selected vortex harmonic (eigenvector) as a colored signal mapped onto the 3D surface |
| `run_experiment3` | Plots a zero-initialized signal on the 3D surface mesh as a reference colorbar visualization |
| `run_experiment4` | Renders the 3D surface mesh with upsampled signal interpolation for smoother visualization |
| `run_experiment5` | Compares angular, radial, and undirected harmonics plotted side-by-side on the 3D surface |
| `run_experiment6` | Renders an image signal (e.g. smiley face) mapped and filtered onto the 3D surface mesh |
