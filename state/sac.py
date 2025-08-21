import numpy as np
import torch
from torch import nn
from torchvision.ops import MLP

# Q-network for Soft Actor-Critic (estimates state-action values)
class SoftQ(nn.Module):
    # Initialize with environment and MLP layer sizes
    def __init__(self, env, mlp_layers):
        super().__init__()
        # MLP input: flattened obs + action dims, output: single Q-value
        self.mlp = MLP(np.array(env.single_observation_space.shape).prod() + np.array(env.single_action_space.shape).prod(), mlp_layers + [1])

    # Forward pass: compute Q-value for given obs and actions
    def forward(self, obs, actions):
        # Concatenate obs and actions along last dimension
        x = torch.cat([obs, actions], dim=-1)
        return self.mlp(x)
    
# Constants for clamping log standard deviation
LOG_STD_MAX = 2
LOG_STD_MIN = -20

# Actor (policy) network for SAC: Gaussian policy with tanh squashing
class Actor(nn.Module):
    # Initialize with environment and MLP layer sizes
    def __init__(self, env, mlp_layers):
        super().__init__()
        # Shared MLP for feature extraction
        self.mlp = MLP(np.array(env.single_observation_space.shape).prod(), mlp_layers)
        # Linear layers for mean and log_std of action distribution
        self.fc_mean = nn.Linear(mlp_layers[-1], np.prod(env.single_action_space.shape))
        self.fc_logstd = nn.Linear(mlp_layers[-1], np.prod(env.single_action_space.shape))

        # Action space bounds for scaling
        h, l = env.single_action_space.high, env.single_action_space.low
        # Register buffers for action scaling and biasing
        self.register_buffer("action_scale", torch.tensor((h - l) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((h + l) / 2.0, dtype=torch.float32))

    # Forward pass: compute mean and log_std for Gaussian distribution
    def forward(self, obs):
        x = self.mlp(obs)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        # Clamp log_std to prevent extreme values
        log_std = torch.clamp(log_std, min=LOG_STD_MIN, max=LOG_STD_MAX)

        return mean, log_std
    
    # Sample stochastic actions with reparameterization trick and log probs
    def get_action(self, x):
        mean, log_std = self(x)
        std = log_std.exp()  # Standard deviation
        # Normal distribution for sampling
        normal = torch.distributions.Normal(mean, std)
        x_t = normal.rsample()  # Reparameterized sample
        y_t = torch.tanh(x_t)  # Squash to [-1, 1]
        # Scale and bias to action space
        action = y_t * self.action_scale + self.action_bias
        # Log probability with Jacobian correction for tanh
        log_prob = normal.log_prob(x_t)
        log_prob -= torch.log(self.action_scale * (1 - y_t.pow(2)) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        # Scaled mean for reference
        mean = torch.tanh(mean) * self.action_scale + self.action_bias
        return action, log_prob, mean, std
    
    # Get deterministic (mean) actions for evaluation (no gradients)
    @torch.no_grad()
    def get_eval_action(self, obs):
        x = self.mlp(obs)
        mean = self.fc_mean(x)
        # Squash and scale mean action
        action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action
