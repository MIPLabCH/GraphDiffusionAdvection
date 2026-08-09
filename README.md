## Graph Diffusion Advection Operator

This is the repository gathering the experiments for the paper ``Graph Diffusion-Advection Operator for Directed Graph Signal Processing". All figures found can be re-generated from this repository.

### Installation

Run the command:
`pip install GyRAPH`

### Run Experiments
```
# List all available experiments
python -m experiments.run --list

# Run a specific experiment
python -m experiments.run --paper paper_advection_diffusion --experiment exp_graph-filter
```

In each experiment folders are located config files you can change to modify the input parameters to experiments.

#### Contents

- Figures from paper ``Graph Diffusion-Advection Operator for Directed Graph Signal Processing"

### Core Module

This repository hosts the core [GyRAPH](https://github.com/miki998/GyRAPH/) implementation powering the Graph Diffusion-Advection Operator experiments and all reproducible figures from the paper.