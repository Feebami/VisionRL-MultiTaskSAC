# Core PyTorch modules for neural networks
import torch
import torch.nn as nn
from torchvision.transforms import v2

# Set device to GPU if available, otherwise CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# Optimize for high precision matrix multiplications
torch.set_float32_matmul_precision('high')

# Residual block for convolutional layers
class ResidualBlock(nn.Module):
    # Initialize with input/output channels and kernel size
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        # Main convolutional block with ReLU activations
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(True),
        )

        # Shortcut connection for residual
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    # Forward pass: add block output to shortcut
    def forward(self, x):
        return self.block(x) + self.shortcut(x)
    
# Double convolution block
class DoubleConv(nn.Sequential):
    # Initialize with input/output channels and kernel size
    def __init__(self, in_channels, out_channels, kernel_size):
        padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding),
            nn.ReLU(True),
        ]
        super().__init__(*layers)

# Single convolution block
class SingleConv(nn.Sequential):
    # Initialize with input/output channels and kernel size
    def __init__(self, in_channels, out_channels, kernel_size):
        padding = kernel_size // 2
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding), nn.ReLU(True)]
        super().__init__(*layers)
    
# Encoder for processing RGB images into latent features
class Encoder(nn.Module):
    # Initialize with config for channels, conv type, etc.
    def __init__(self, config, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _channels = [4, 8, 16, 32]  # Base channel progression
        channels = [min(int(c * config.channel_multiplier), config.max_channels) for c in _channels]
        final_resolution = int(config.resolution / 2**len(channels))

        # Image transformation pipeline
        self.transform = v2.Compose([
            v2.Lambda(lambda x: x.permute(0, 3, 1, 2)),  # [N, H, W, C] -> [N, C, H, W]
            v2.ToDtype(torch.float32, scale=True),  # Convert to dtype in [0,1]
            v2.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # Normalize to [-1,1]
        ])

        # Select convolution block type from config
        if config.conv_blocks == 'residual':
            conv = ResidualBlock
        elif config.conv_blocks == 'double':
            conv = DoubleConv
        elif config.conv_blocks == 'single':
            conv = SingleConv
        else:
            raise ValueError(f"Unsupported conv_block: {config.conv_blocks}. Supported values are: 'residual', 'double', 'single'.")
        
        # Input convolutional block followed by pooling
        self.input_block = nn.Sequential(
            conv(3, channels[0], kernel_size=config.kernel_size),
            nn.MaxPool2d(2)
        )

        # Backbone: series of conv blocks and poolings
        self.backbone = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.backbone.append(conv(channels[i], channels[i+1], kernel_size=config.kernel_size))
            self.backbone.append(nn.MaxPool2d(2))

        # Pooling layer (adaptive max if enabled)
        self.pool = nn.AdaptiveMaxPool2d(1) if config.encoder_pooling else nn.Identity()
        # Input size for final linear layer
        fc_in = channels[-1] if config.encoder_pooling else channels[-1] * final_resolution**2

        # Full encoder sequence
        self.encoder = nn.Sequential(
            self.input_block,
            *self.backbone,
            nn.Conv2d(channels[-1], channels[-1], 1), nn.ReLU(inplace=True),
            self.pool,
            nn.Flatten(),
            nn.Linear(fc_in, config.encoding_dim)
        )
    # Forward pass: transform and encode RGB input
    def forward(self, rgb):
        return self.encoder(self.transform(rgb))
    
# Multi-layer perceptron with residual connection and layer norms
class MLP(nn.Module):
    # Initialize with input size and hidden layer sizes
    def __init__(self, input_size, hidden_sizes, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert hidden_sizes[0] == hidden_sizes[-1], 'Unmatched residual connection sizes'

        # Input layer with norm and activation
        self.input_layer = nn.Sequential(
            nn.Linear(input_size, hidden_sizes[0], bias=False), nn.LayerNorm(hidden_sizes[0]), nn.ReLU(True)
        )

        # Main block of linear layers with norms and activations
        self.block = nn.Sequential()
        for i in range(len(hidden_sizes) - 1):
            self.block.add_module(f'linear_{i}', nn.Linear(hidden_sizes[i], hidden_sizes[i+1], bias=False))
            self.block.add_module(f'layernorm_{i}', nn.LayerNorm(hidden_sizes[i+1]))
            self.block.add_module(f'relu_{i}', nn.ReLU(True))

    # Forward pass: add residual to block output
    def forward(self, x):
        residual = self.input_layer(x)
        x = self.block(residual)
        assert residual.shape == x.shape
        return residual + x

# Q-network for Soft Actor-Critic with visual encoding
class SoftQ(nn.Module):
    # Initialize with config for encoder and MLP
    def __init__(self, config):
        super().__init__()

        # Encoder for RGB, MLP for combined features
        self.encoder = Encoder(config)
        self.mlp = MLP(config.encoding_dim + 7 + 29, config.mlp_layers)  # Encoding + action (7) + state (29)
        self.output = nn.Linear(config.mlp_layers[-1], 1)  # Single Q-value output

    # Forward pass: encode RGB, concat with action/state, compute Q
    def forward(self, obs, action):
        rgb = obs['rgb']
        state = obs['state']
        visual_encoding = self.encoder(rgb)
        x = torch.cat([visual_encoding, action, state], dim=1)
        x = self.mlp(x)
        return self.output(x)
    
# Constants for clamping log standard deviation
LOG_STD_MAX = 2
LOG_STD_MIN = -10

# Actor (policy) network for SAC: Gaussian policy with visual encoding
class Actor(nn.Module):
    # Initialize with config for encoder and MLP
    def __init__(self, config):
        super().__init__()

        # Encoder for RGB
        self.encoder = Encoder(config)

        # MLP for combined encoding + state
        self.mlp = MLP(config.encoding_dim + 29, config.mlp_layers)  # Encoding + state (29)

        # Linear layers for mean and log_std of action distribution
        self.fc_mean = nn.Linear(config.mlp_layers[-1], 7)  # 7-dimensional action space
        self.fc_logstd = nn.Linear(config.mlp_layers[-1], 7)
        # Action space bounds for scaling
        h, l = 1.0, -1.0
        self.register_buffer("action_scale", torch.tensor((h - l) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias", torch.tensor((h + l) / 2.0, dtype=torch.float32))
        # will be saved in the state_dict

    # Forward pass: compute mean and clamped log_std
    def forward(self, obs):
        rgb = obs['rgb']
        state = obs['state']
        visual_encoding = self.encoder(rgb)
        x = torch.cat([visual_encoding, state], dim=1)
        x = self.mlp(x)
        mean = self.fc_mean(x)
        log_std = self.fc_logstd(x)
        log_std = torch.clamp(log_std, min=LOG_STD_MIN, max=LOG_STD_MAX)

        return mean, log_std
    
    # Get deterministic (mean) actions for evaluation (no gradients)
    @torch.no_grad()
    def get_eval_action(self, obs):
        rgb = obs['rgb']
        state = obs['state']
        x = self.encoder(rgb)
        x = torch.cat([x, state], dim=1)
        x = self.mlp(x)
        mean = self.fc_mean(x)
        action = torch.tanh(mean) * self.action_scale + self.action_bias
        return action

    # Sample stochastic actions with reparameterization and log probs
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