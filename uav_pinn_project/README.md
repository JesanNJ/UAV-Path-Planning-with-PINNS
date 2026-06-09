# UAV Path Planning with Physics-Informed Neural Networks

This project implements a Physics-Informed Neural Network (PINN) approach for UAV path planning in dynamic environments, as described in the paper "A Physics-Informed Neural Network Approach for UAV Path Planning in Dynamic Environments".

## Project Structure

```
uav_pinn_project/
│
├── configs/
│   └── default.yaml
│
├── utils/
│   ├── seed.py
│   ├── logger.py
│   ├── helpers.py
│   └── device.py
│
├── environment/
│   ├── obstacles.py
│   ├── wind.py
│   ├── dynamics.py
│   ├── environment.py
│   └── validation_environment.py
│
├── visualization/
│   ├── plot_environment.py
│   ├── plot_wind.py
│   └── styles.py
│
├── outputs/
│   ├── figures/
│   ├── logs/
│   ├── csv/
│   └── gifs/
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   cd uav_pinn_project
   ```

2. Install the required packages:
   ```
   pip install -r requirements.txt
   ```

## Environment Setup

The project uses a conda environment or virtual environment. We recommend using a virtual environment:

```
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Configuration

The configuration file is located at `configs/default.yaml`. It contains:
- Environment parameters (start, goal, obstacle definitions)
- Wind field parameters
- UAV dynamics parameters
- Visualization settings
- Output directories
- Random seed for reproducibility

## Execution

To run the initial setup and generate visualizations of the environment and wind field:

```
python main.py
```

This will:
1. Load the configuration
2. Initialize the environment with obstacles and wind field
3. Generate plots of the environment and wind field
4. Save the figures to `outputs/figures/`

## Outputs

Generated figures and data will be saved in the `outputs` directory:
- `outputs/figures/`: Plots of the environment, wind field, etc.
- `outputs/logs/`: Log files
- `outputs/csv/`: CSV data (if any)
- `outputs/gifs/`: Animated GIFs (if any)

## Notes

- The code is designed for reproducibility with fixed random seeds.
- The current implementation includes the environment setup, obstacle system, wind field, and UAV dynamics.
- The PINN model and training loop will be implemented in subsequent steps.

## References

- The paper: "A Physics-Informed Neural Network Approach for UAV Path Planning in Dynamic Environments"