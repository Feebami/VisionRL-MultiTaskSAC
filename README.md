# VisionRL-MultiTaskSAC
 An Exploration of Multi-Task Soft Actor-Critic Reinforcement Learning for Vision-Based Object Manipulation with Simulated Table-Mounted Robot Arms in ManiSkill

## Overview

This repository presents a comprehensive study of multi-task reinforcement learning applied to vision-based robotic manipulation tasks. The project explores how Soft Actor-Critic (SAC) algorithms can be extended to handle multiple cube manipulation tasks simultaneously using only realistic observations from simulated robot arms in the ManiSkill environment.

## Key Features

- **Multi-Task Learning**: Unified agent capable of learning multiple cube manipulation tasks (push, pull, pick) simultaneously
- **Vision-Based Control**: RGB camera observations processed through CNN encoders for state representation
- **Soft Actor-Critic Architecture**: Implementation of SAC with multi-task extensions for continuous control
- **ManiSkill Integration**: Leverages the ManiSkill simulation environment for realistic robot manipulation scenarios
- **Comprehensive Evaluation**: Performance analysis across multipe learning scenarios

## Architecture Overview

### State Representation

The system employs two types of state representations:

#### Unrealistic State-Based Observations

![State-Based Observation Diagram](./assets/state_obs.png)

*State-Based Observations of PickCube task*

#### Realistic RGB + State Observations

![RGB + State Observation Diagram](./assets/rgb_obs.png)

*RGB + State Observations of PickCube task*

#### Multi-Task SAC System

![Multi-Task SAC Architecture](./assets//sac.png)

*Multi-Task SAC Architecture*

The architecture consists of:

- **CNN Encoder**: Processes RGB visual inputs to extract meaningful features
- **Multi-Layer Perceptron (MLP)**: Combines visual features, proprioceptive state information, and task-specific embeddings
- **Shared Actor Network**: Generates actions for all tasks using task-conditioned policies
- **Critic Networks**: Shared Q-function approximators conditioned on task embeddings

## Results

### Single-Task Performance

Initial experiments focused on single-task learning to establish baseline performance:

#### Pick Cube - First Success

![Pick Cube First Success](./assets/episode_120.gif)

### 2-task Multi-Task Learning

The agent successfully learned to perform poth push and pick operations:

| Pick Task | Push Task |
|:---------:|:---------:|
| ![2-task Pick](./assets/2task_pick.gif) | ![2-task Push](./assets/2task_push.gif) |

#### Success Rates

![2-task Success Rates](./assets/2task_graphs.png)

### 3-task Multi-Task Learning

The most challenging scenario involved learning three distinct manipulation primitives:

| Pick Task | Push Task | Pull Task |
|:---------:|:---------:|:---------:|
| ![3-task Pick](./assets/3task_pick.gif) | ![3-task Push](./assets/3task_push.gif) | ![3-task Pull](./assets/3task_pull.gif) |

#### Success Rates

![3-task Success Rates](./assets/3task_graphs.png)

## Installation

### Prerequisites

- Python 3.11 or higher
- CUDA-compatible GPU (recommended for training)

### Setup

1. Clone the repository:

```bash
git clone https://github.com/Feebami/VisionRL-MultiTaskSAC.git
cd VisionRL-MultiTaskSAC
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Single-Task Training:

#### State-Based Observations

Adjust the configuration file, [state/state_config.yaml](./state/state_config.yaml), as desired and run:

```bash
python -m state.main
```

#### Visual Observations

Adjust the configuration file, [rgb/rgb_config.yaml](./rgb/rgb_config.yaml), as desired and run:

```bash
python -m rgb.rgb_main
```

### Multi-Task Training:

Adjust the configuration file, [multi_task/mt_config.yaml](./multi_task/mt_config.yaml), as desired and run:

```bash
python -m multi_task.mt_main
```

### Evaluation

Metrics are logged using **TensorBoard**. To visualize training progress and evaluation results, run `tensorboard --logdir runs` for single-task evaluations or `tensorboard --logdir mt_runs` for multi-task evaluations.

## Configuration

The best performing hyperparameters for 3-task training are specified in [multi_task/mt_config.yaml](./multi_task/mt_config.yaml). Key parameters include:

- utd: Update-to-data ratio for actor and critic updates
- batch_size: Size of mini-batches sampled from the replay buffer
- Network architecture parameters: 
    - task_emb_dim: Dimension of task embeddings
    - mlp_layers: layer sizes for the MLPs
    - mlp_blocks: Number of MLP blocks in the actor and critic networks
    - ...

The configuration files are commented to provide explanations for each parameter.

## Repository Structure

```
VisionRL-MultiTaskSAC/
├── assets/                 # Diagrams and images used in the documentation
├── common/                 # Common utilities and components
|   ├── sac_trainer.py      # SAC trainer class used in all implementations
|   ├── wrappers.py         # Environment wrapper for flattening and filling multi-task observations
├── multi_task/             # Multi-task SAC implementation
│   ├── mt_config.yaml      # Configuration for multi-task training
│   ├── mt_main.py          # Main script for multi-task training
|   ├── mt_trainer.py       # Trainer using decoupled alpha and entropy tuning*
|   ├── sac_mt.py           # Multi-task SAC network implementation
├── rgb/                    # Vision-based single-task SAC implementation
│   ├── rgb_config.yaml     # Configuration for RGB-based training
│   ├── rgb_main.py         # Main script for RGB-based training
│   ├── sac_rgb.py          # RGB SAC network implementation
├── state/                  # State-based single-task SAC implementation
│   ├── state_config.yaml   # Configuration for state-based training
│   ├── state_main.py       # Main script for state-based training
│   ├── sac.py              # State SAC network implementation
├── requirements.txt        # Python package dependencies
├── README.md               # Project documentation
└── LICENSE                 # Project license
```

*Note: [mt_trainer.py](./multi_task/mt_trainer.py) needs code changes in [mt_main.py](./multi_task/mt_main.py) lines 24, 25, and 254 to be implemented instead of the base [sac_trainer.py](./common/sac_trainer.py). This is for future work to decouple alpha tuning and critic networks.

## Technical Details

### Multi-Task learning

- Interest driven curriculum (needs improvement) [(Rutherford et al., 2024)](https://arxiv.org/abs/2408.15099)
- Task embeddings for shared policy and Q-value estimation
- Priority Experience Replay of shared replay buffer [(Schaul et al., 2016)](https://arxiv.org/abs/1511.05952)

### Vision-Based Control

- RGB input (configurable resolution and camera position)
- CNN encoder for visual feature extraction
- Feature fusion of visual, proprioceptive, and task information

### Training Methodology

- Large-scale residual networks [(Nauman et al., 2024)](https://arxiv.org/abs/2405.16158)
- Weight decay and gradient clipping

## Performance Highlights 

- **Single-Task Success**: Achieved high success rates for individual tasks with realistic observations
- **2-Task Learning**: Successfully learned to perform push and pick tasks simultaneously (~75% success rate for both)
- **3-Task Learning**: Achieved reasonable performance across all three tasks, demonstrating the agent's ability to generalize across manipulation primitives (pick ~40%, push ~30%, pull ~75%)
- **Realistic Observations**: The agent effectively learned using only observations easily obtainable in real-world scenarios, such as RGB images and proprioceptive states

## Future Work

- Extension to real-world hardware
- Improved interest-driven curriculum learning
- More tasks
- Exploration of decoupled critic networks and alpha tuning

## License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.

## Acknowledgements

- [ManiSkill](https://maniskill.readthedocs.io/en/latest/index.html#) for providing the simulation environment
- [Soft Actor-Critic](https://arxiv.org/abs/1801.01290) for the foundational RL algorithm
- Other useful techniques and libraries:
    - [PyTorch](https://pytorch.org/) for deep learning
    - [OpenAI Gym](https://gym.openai.com/) for reinforcement learning environments
    - [TensorBoard](https://www.tensorflow.org/tensorboard) for visualization
    - [Bigger, Regularized, Optimistic: scaling for compute and sample-efficient continuous control](https://arxiv.org/abs/2405.16158)
    - [No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery](https://arxiv.org/abs/2408.15099)
    - [Priority Experience Replay](https://arxiv.org/abs/1511.05952)

## Citation

If you find this project useful, please cite it as follows:

```bibtex
@misc{VisionRL-MultiTaskSAC,
    title={An Exploration of Multi-Task Soft Actor-Critic Reinforcement Learning for Vision-Based Cube Manipulation with Simulated Table-Mounted Robot Arms in ManiSkill},
    author={Chandon Hamel},
    year={2025},
    url={https://github.com/Feebami/VisionRL-MultiTaskSAC}
}
```
