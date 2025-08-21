from argparse import ArgumentParser
import os
from time import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Import ManiSkill and related wrappers for RGB-based environments
import gymnasium as gym
import mani_skill.envs
from mani_skill.utils import gym_utils
from mani_skill.utils.wrappers import RecordEpisode, FlattenRGBDObservationWrapper
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
# Configuration and tensor utilities
from omegaconf import OmegaConf
from tensordict import TensorDict
import torch
from torch.utils.tensorboard import SummaryWriter
from torchrl.data import LazyTensorStorage, TensorDictPrioritizedReplayBuffer
from tqdm import trange

# Custom SAC components for RGB inputs
from .sac_rgb import Actor, SoftQ
from common.sac_trainer import SACTrainer

# Set device to GPU if available, otherwise CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Main execution block
if __name__ == '__main__':
    # Parse command-line arguments
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, default='rgb/rgb_config.yaml')
    args = parser.parse_args()

    # Load configuration from YAML file
    config = OmegaConf.load(args.config)

    # Extract key config parameters
    num_envs = config.num_envs
    buffer_size = config.buffer_size
    env_id = config.env_id
    global_steps = config.global_steps
    gamma = config.gamma
    tau = config.tau
    q_lr = config.q_lr
    a_lr = config.a_lr
    batch_size = config.batch_size
    initial_random_steps = config.initial_random_steps
    utd = config.utd  # Updates per time step
    control_mode = config.control_mode
    channel_multiplier = config.channel_multiplier
    kernel_size = config.kernel_size
    mlp_layers = config.mlp_layers
    resolution = config.resolution
    max_channels = config.max_channels
    encoding_dim = config.encoding_dim
    buffer_device = config.buffer_device
    buffer_alpha = config.buffer_alpha

    # Calculate gradient steps per iteration
    grad_steps_per_iter = int(num_envs * utd)
    # Sensor configs for RGB resolution
    sensor_configs = {
        'width': resolution, 
        'height': resolution, 
    }

    # Create vectorized training environment with RGB obs
    env = gym.make(
        env_id, 
        num_envs=num_envs, 
        obs_mode='rgb', 
        control_mode=control_mode, 
        reward_mode='normalized_dense',
        sensor_configs=sensor_configs
    )
    env = FlattenRGBDObservationWrapper(env)  # Flatten RGBD observations
    env = ManiSkillVectorEnv(env, num_envs=num_envs, ignore_terminations=True, auto_reset=False)
    # Print simulation details for debugging
    env.unwrapped.print_sim_details()
    # Determine steps per episode and total episodes
    steps_per_episode = gym_utils.find_max_episode_steps_value(env)
    episodes = global_steps // (num_envs * steps_per_episode)

    # Initialize prioritized replay buffer
    buffer = TensorDictPrioritizedReplayBuffer(
        alpha=buffer_alpha,
        beta=0.4,
        storage=LazyTensorStorage(buffer_size, device=buffer_device), 
        batch_size=batch_size, 
        pin_memory=True, 
        prefetch=2,
        priority_key='key'
    )

    # Fill buffer with initial random actions for exploration
    start_fill = time()
    random_steps = 0
    while len(buffer) < initial_random_steps:
        obs, info = env.reset()

        for _ in range(steps_per_episode):
            random_steps += num_envs
            actions = env.action_space.sample()  # Sample random actions
            next_obs, rewards, dones, truncated, info = env.step(actions)
            # Create TensorDict for experience replay
            data = TensorDict({
                "obs": obs,
                "actions": actions,
                "next_obs": next_obs,
                "rewards": rewards.unsqueeze(1),
                "dones": dones.unsqueeze(1).float(),
                'key': torch.ones((num_envs, 1))  # Initial priority keys
            }, batch_size=num_envs)

            # Add data to buffer
            buffer.extend(data)

            obs = next_obs
    fill_time = time() - start_fill
    # Log buffer filling performance
    print(f'{len(buffer)} steps in {fill_time} seconds: {(len(buffer)/fill_time):.2f} steps/second')

    # Generate unique run name based on env and timestamp
    run_name = f'{env_id}_{int(time())}'

    # Set up directory for video outputs
    render_output_dir = f'./runs/{run_name}/videos'
    # Create evaluation environment with rendering
    eval_env = gym.make(
        env_id, 
        num_envs=4, 
        obs_mode='rgb', 
        render_mode='rgb_array', 
        control_mode=control_mode, 
        reward_mode='sparse',
        sensor_configs=sensor_configs
    )
    eval_env = FlattenRGBDObservationWrapper(eval_env)
    eval_env = ManiSkillVectorEnv(eval_env, num_envs=4, ignore_terminations=True, auto_reset=False)
    # Wrap eval env to record episodes as videos
    eval_env = RecordEpisode(
        eval_env,
        output_dir=render_output_dir,
        avoid_overwriting_video=True,
        save_trajectory=False,
        max_steps_per_video=steps_per_episode,
        video_fps=25
    )

    # Initialize actor and Q-networks
    actor = Actor(config).to(device)
    q1 = SoftQ(config).to(device)
    q2 = SoftQ(config).to(device)
    q1_target = SoftQ(config).to(device)
    q2_target = SoftQ(config).to(device)
    # Sync target networks with initial Q-network states
    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())

    # Initialize SAC trainer
    trainer = SACTrainer(
        env=env,
        config=config,
        actor=actor,
        q1=q1,
        q2=q2,
        q1_target=q1_target,
        q2_target=q2_target,
    )

    # Count and print model parameters for reference
    actor_num_params = sum(p.numel() for p in actor.parameters())
    q1_num_params = sum(p.numel() for p in q1.parameters())
    q2_num_params = sum(p.numel() for p in q2.parameters())
    print(f'Actor parameters: {actor_num_params:,}, Critic parameters: {q1_num_params:,}')

    # Set up TensorBoard writer for logging
    writer = SummaryWriter(f'runs/{run_name}')
    # Save config for reproducibility
    OmegaConf.save(config=config, f=f'runs/{run_name}/config.yaml')

    # Training loop setup
    total_steps = 0
    pbar = trange(episodes, desc='Training')
    start_time = time()
    for episode in pbar:
        actor.train()  # Set actor to training mode
        obs, _ = env.reset()

        # Collect data for one episode
        for step in range(steps_per_episode):
            total_steps += num_envs
            with torch.no_grad():
                # Get actions from actor (with exploration)
                actions, log_probs, means, stds = actor.get_action(obs)
                actions = actions.detach()
            # Step environment
            next_obs, rewards, dones, truncated, info = env.step(actions)
            # Create TensorDict for new experiences
            data = TensorDict({
                "obs": obs,
                "actions": actions,
                "next_obs": next_obs,
                "rewards": rewards.unsqueeze(1),
                "dones": dones.unsqueeze(1).float(),
                'key': torch.ones((num_envs, 1))  # Priority keys
            }, batch_size=num_envs)

            # Add to buffer
            buffer.extend(data)

            obs = next_obs

            # Set models to training mode
            actor.train()
            q1.train()
            q2.train()

            # Perform gradient updates
            for _ in range(grad_steps_per_iter):
                # Sample batch from buffer
                sample = buffer.sample().to(device)

                # Update critics, actor, targets, and alpha
                qf_loss, td_error = trainer.update_critics(sample)
                actor_loss = trainer.update_actor(sample)
                trainer.update_target_networks()
                trainer.update_alpha(sample)

                # Update sample priorities based on TD error
                sample.set('key', td_error)
                buffer.update_tensordict_priority(sample)

            # Log histograms and scalars
            writer.add_histogram('actions', actions, total_steps)
            writer.add_histogram('log_probs', log_probs, total_steps)
            writer.add_histogram('means', means, total_steps)
            writer.add_histogram('stds', stds, total_steps)
            writer.add_histogram('rewards', rewards, total_steps)
            writer.add_scalar('qf_loss', qf_loss, total_steps)
            writer.add_scalar('actor_loss', actor_loss, total_steps)
            writer.add_scalar('alpha', trainer.alpha, total_steps)

        # Evaluate policy every 10 episodes
        if episode % 10 == 0:
            actor.eval()  # Set actor to evaluation mode
            obs, _ = eval_env.reset()
            eval_rewards = []
            for _ in range(steps_per_episode):
                # Get deterministic actions for evaluation
                actions = actor.get_eval_action(obs)
                next_obs, rewards, _, _, _ = eval_env.step(actions)
                eval_rewards.extend(rewards)
                obs = next_obs
            # Compute average eval reward
            eval_rewards = sum(eval_rewards) / len(eval_rewards)
            eval_rewards = eval_rewards.item()
            # Log eval reward
            writer.add_scalar('eval_reward', eval_rewards, total_steps)

            # Save model checkpoints
            os.makedirs(f'runs/{run_name}/ckpt', exist_ok=True)
            model_path = f'runs/{run_name}/ckpt/{episode}.pt'
            torch.save({
                'actor': actor.state_dict(),
                'q1': q1_target.state_dict(),
                'q2': q2_target.state_dict(),
                'log_alpha': trainer.log_alpha
            }, model_path)
            # Check training time limit
            if time() - start_time > 6 * 3600:
                print("Training stopped after 6 hours.")
                break

        # Update progress bar with metrics
        pbar.set_postfix(
            eval_rewards=eval_rewards if eval_rewards else 0,
            total_steps=total_steps
        )

    # Clean up environments and writer
    env.close()
    eval_env.close()
    writer.close()