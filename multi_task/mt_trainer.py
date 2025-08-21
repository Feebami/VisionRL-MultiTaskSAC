import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam, AdamW

# Set device to GPU if available, otherwise CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Multi-task SAC trainer with per-task entropy coefficients
class SACTrainer:
    # Initialize trainer with environment, config, and SAC networks
    def __init__(self, env, config, actor, q1, q2, q1_target, q2_target):
        self.config = config
        self.gamma = config.gamma  # Discount factor for future rewards
        self.tau = config.tau  # Soft update coefficient for target networks
        self.actor = actor  # Policy network
        self.q1 = q1  # Primary Q-function network
        self.q2 = q2  # Secondary Q-function network (mitigates overestimation bias)
        self.q1_target = q1_target  # Soft-updated target for primary Q-network
        self.q2_target = q2_target  # Soft-updated target for secondary Q-network
        # Choose optimizer based on config (AdamW or Adam)
        optimizer = AdamW if config.adamW else Adam
        # Optimizer for both Q-networks
        self.q_optimizer = optimizer(list(q1.parameters()) + list(q2.parameters()), lr=config.q_lr)
        # Optimizer for actor (policy) network
        self.a_optimizer = optimizer(actor.parameters(), lr=config.a_lr)
        # Learnable log_alphas for each task
        self.log_alphas = [torch.tensor([-1.0], requires_grad=True, device=device) 
                   for _ in range(len(config.task_list))]
        # Optimizers for each task's alpha
        self.alpha_optimizers = [Adam([log_alpha], lr=config.alpha_lr) for log_alpha in self.log_alphas]
        # Target entropy based on action space dimensionality
        self.target_entropy = -np.prod(env.single_action_space.shape) * config.entropy_scale

    # Get entropy coefficients (alphas) for given task indices
    def get_alpha(self, task_idx):
        alphas = torch.zeros_like(task_idx, dtype=torch.float32, device=device)
        for i, task_index in enumerate(task_idx):
            alphas[i, 0] = self.log_alphas[task_index.item()].exp().item()
        return alphas
    
    # Update Q-networks (critics) using task-specific alphas
    def update_critics(self, data):
        task_idx = data['obs']['task']  # Task indices for batch
        current_alpha = self.get_alpha(task_idx)  # Get alphas for tasks in batch

        # Compute target Q-values without gradients
        with torch.no_grad():
            # Sample next actions and log probs from policy
            next_state_actions, next_state_log_pi, _, _ = self.actor.get_action(data['next_obs'])
            # Get target Q-values from both target networks
            qf1_next_target = self.q1_target(data['next_obs'], next_state_actions)
            qf2_next_target = self.q2_target(data['next_obs'], next_state_actions)
            # Min of targets minus entropy term
            min_qf_next_target = torch.min(qf1_next_target, qf2_next_target) - current_alpha * next_state_log_pi
            # Bellman equation: reward + discounted min target (if not done)
            next_q_value = data['rewards'].flatten() + (1 - data['dones'].flatten()) * self.gamma * (min_qf_next_target).view(-1)
        # Current Q-values for observed state-action pairs
        qf1_a_values = self.q1(data['obs'], data['actions']).view(-1)
        qf2_a_values = self.q2(data['obs'], data['actions']).view(-1)
        # MSE loss for each Q-network
        qf1_loss = F.mse_loss(qf1_a_values, next_q_value)
        qf2_loss = F.mse_loss(qf2_a_values, next_q_value)
        qf_loss = qf1_loss + qf2_loss  # Total critic loss

        # Compute absolute TD error for logging/analysis
        td_error = (qf1_a_values - next_q_value).abs().detach()

        # Optimize critics
        self.q_optimizer.zero_grad()
        qf_loss.backward()
        # Gradient clipping to stabilize training
        clip_grad_norm_(self.q1.parameters(), max_norm=1.0)
        clip_grad_norm_(self.q2.parameters(), max_norm=1.0)
        self.q_optimizer.step()

        # Return loss value and TD error
        return qf_loss.item(), td_error
    
    # Update actor (policy) using task-specific alphas
    def update_actor(self, data):
        task_idx = data['obs']['task']  # Task indices for batch
        current_alpha = self.get_alpha(task_idx)  # Get alphas for tasks in batch

        # Sample actions and log probs from current policy
        state_actions, log_pi, _, _ = self.actor.get_action(data['obs'])
        # Get Q-values for sampled actions
        qf1_a_values = self.q1(data['obs'], state_actions)
        qf2_a_values = self.q2(data['obs'], state_actions)
        # Min Q-value across both networks
        min_qf_a_values = torch.min(qf1_a_values, qf2_a_values)

        # Actor loss: entropy-regularized policy gradient
        actor_loss = (current_alpha * log_pi - min_qf_a_values).mean()

        # Optimize actor
        self.a_optimizer.zero_grad()
        actor_loss.backward()
        # Gradient clipping for stability
        clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.a_optimizer.step()

        # Return loss value
        return actor_loss.item()
    
    # Soft update target networks towards current Q-networks
    def update_target_networks(self):
        # Update Q1 target
        for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
            target_param.data.copy_((1 - self.tau) * target_param.data + self.tau * param.data)
        # Update Q2 target
        for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
            target_param.data.copy_((1 - self.tau) * target_param.data + self.tau * param.data)

    # Update per-task entropy coefficients (alphas) grouped by task in batch
    def update_alpha(self, data):
        task_indices = data['obs']['task']  # Shape: [batch_size, 1]
        
        # Compute log probs without gradients
        with torch.no_grad():
            _, log_pi, _, _ = self.actor.get_action(data['obs'])
        
        # Flatten task indices for easier processing
        task_indices_flat = task_indices.flatten()  # Shape: [batch_size]
        
        # Get unique tasks in this batch
        unique_tasks = torch.unique(task_indices_flat)
        
        for task_id in unique_tasks:
            # Get mask for samples belonging to this task
            task_mask = (task_indices_flat == task_id)
            
            if task_mask.sum() == 0:
                continue
                
            # Get log_pi for samples from this task only
            task_log_pi = log_pi[task_mask]
            
            # Compute alpha loss for this specific task
            task_idx_int = task_id.item()  # Convert to integer
            alpha_loss = -(self.log_alphas[task_idx_int] * (task_log_pi + self.target_entropy).detach()).mean()
            
            # Update alpha for this task
            self.alpha_optimizers[task_idx_int].zero_grad()
            alpha_loss.backward()
            self.alpha_optimizers[task_idx_int].step()
