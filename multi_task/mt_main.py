from argparse import ArgumentParser
import os
from time import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Import ManiSkill and related wrappers for multi-task environments
import gymnasium as gym
import mani_skill.envs
from mani_skill.utils import gym_utils, sapien_utils
from mani_skill.utils.wrappers import RecordEpisode
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
# Configuration and tensor utilities
from omegaconf import OmegaConf
from tensordict import TensorDict
import torch
from torch.utils.tensorboard import SummaryWriter
from torchrl.data import LazyTensorStorage, TensorDictPrioritizedReplayBuffer
from tqdm import trange

# Custom components for multi-task SAC
from common.wrappers import CustomFlattenWrapper
from .sac_mt import Actor, SoftQ
from common.sac_trainer import SACTrainer
# from .mt_trainer import SACTrainer # For decoupled alpha tuning

# Set device to GPU if available, otherwise CPU
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Main execution block
if __name__ == '__main__':
    # Parse command-line arguments
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, default='multi_task/mt_config.yaml')
    args = parser.parse_args()

    # Load configuration from YAML file
    config = OmegaConf.load(args.config)

    # Extract key config parameters
    num_envs = config.num_envs
    buffer_size = config.buffer_size
    episodes = config.episodes
    gamma = config.gamma
    tau = config.tau
    q_lr = config.q_lr
    a_lr = config.a_lr
    batch_size = config.batch_size
    initial_random_steps = config.initial_random_steps
    utd = config.utd  # Updates per time step
    control_mode = config.control_mode
    reward_mode = config.reward_mode
    channel_multiplier = config.channel_multiplier
    kernel_size = config.kernel_size
    mlp_layers = config.mlp_layers
    resolution = config.resolution
    max_channels = config.max_channels
    encoding_dim = config.encoding_dim
    buffer_device = config.buffer_device
    buffer_alpha = config.buffer_alpha
    task_list = config.task_list  # List of tasks for multi-task training
    interest_temp = config.interest_temp  # Temperature for interest softmax
    eye = config.eye  # Camera position for sensor

    # Calculate gradient steps per iteration
    grad_steps_per_iter = int(num_envs * utd)
    # Sensor configs including resolution and camera pose
    sensor_configs = {
        'width': resolution, 
        'height': resolution, 
        'pose': sapien_utils.look_at(eye=eye, target=[-0.1, 0.0, 0.1]),
    }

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

    # Fill buffer with initial random actions across tasks
    start_fill = time()
    fill_iter = 0
    while len(buffer) < initial_random_steps:
        task_idx = fill_iter % len(task_list)
        task_id = task_list[task_idx]
        fill_iter += 1
        # Create env for current task
        env = gym.make(
            task_id, 
            num_envs=num_envs, 
            obs_mode='rgb', 
            control_mode=control_mode, 
            reward_mode=reward_mode,
            sensor_configs=sensor_configs
        )
        env = CustomFlattenWrapper(env)  # Custom wrapper for flattening obs
        env = ManiSkillVectorEnv(env, num_envs=num_envs, ignore_terminations=True, auto_reset=False)
        # Determine steps per episode
        steps_per_episode = gym_utils.find_max_episode_steps_value(env)

        obs, info = env.reset()
        # Add task index to observations
        obs['task'] = torch.full((num_envs, 1), task_idx, device=buffer_device, dtype=torch.int)

        for _ in range(steps_per_episode):
            actions = env.action_space.sample()  # Sample random actions
            next_obs, rewards, dones, truncated, info = env.step(actions)
            # Add task index to next observations
            next_obs['task'] = torch.full((num_envs, 1), task_idx, device=buffer_device, dtype=torch.int)
            # Create TensorDict for experience replay
            data = TensorDict({
                "obs": obs,
                "actions": actions,
                "next_obs": next_obs,
                "rewards": rewards.unsqueeze(1),
                "dones": dones.unsqueeze(1).float(),
                'key': torch.ones((num_envs, 1)),  # Initial priority keys
            }, batch_size=num_envs)

            # Add data to buffer
            buffer.extend(data)

            obs = next_obs
    fill_time = time() - start_fill
    # Log buffer filling performance
    print(f'{len(buffer)} steps in {fill_time} seconds: {(len(buffer)/fill_time):.2f} steps/second')

    # Generate unique run name based on task count and timestamp
    run_name = f'{len(task_list)}task-{int(time())}'
    # Set up directory for video outputs
    render_output_dir = f'./mt_runs/{run_name}/videos'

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
    writer = SummaryWriter(f'mt_runs/{run_name}')
    # Save config for reproducibility
    OmegaConf.save(config=config, f=f'mt_runs/{run_name}/config.yaml')

    # Training loop setup
    total_steps = 0
    pbar = trange(episodes, desc='Training')
    start_time = time()
    # Track episode count per task
    task_episode_count = {task_name: 0 for task_name in task_list}
    selected_task_idx = 0
    selected_task_id = task_list[selected_task_idx]
    for episode in pbar:
        task_episode_count[selected_task_id] += 1
        # Log episode count for selected task
        writer.add_scalar(f'{selected_task_id}_episodes', task_episode_count[selected_task_id], total_steps)
        actor.train()  # Set actor to training mode
        # Create env for selected task
        env = gym.make(
            selected_task_id, 
            num_envs=num_envs, 
            obs_mode='rgb', 
            control_mode=control_mode, 
            reward_mode=reward_mode,
            sensor_configs=sensor_configs
        )
        env = CustomFlattenWrapper(env)
        env = ManiSkillVectorEnv(env, num_envs=num_envs, ignore_terminations=True, auto_reset=False)
        # Determine steps per episode
        steps_per_episode = gym_utils.find_max_episode_steps_value(env)
        obs, _ = env.reset()
        # Add task index to observations
        obs['task'] = torch.full((num_envs, 1), selected_task_idx, device=buffer_device, dtype=torch.int)

        # Collect data for one episode
        for step in range(steps_per_episode):
            total_steps += num_envs
            with torch.no_grad():
                # Get actions from actor (with exploration)
                actions, log_probs, means, stds = actor.get_action(obs)
                actions = actions.detach()
            # Step environment
            next_obs, rewards, dones, truncated, info = env.step(actions)
            # Add task index to next observations
            next_obs['task'] = torch.full((num_envs, 1), selected_task_idx, device=buffer_device, dtype=torch.int)
            # Create TensorDict for new experiences
            data = TensorDict({
                "obs": obs,
                "actions": actions,
                "next_obs": next_obs,
                "rewards": rewards.unsqueeze(1),
                "dones": dones.unsqueeze(1).float(),
                'key': torch.ones((num_envs, 1)),  # Priority keys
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
            writer.add_histogram(f'{selected_task_id}_rewards', rewards, total_steps)
            writer.add_scalar('qf_loss', qf_loss, total_steps)
            writer.add_scalar('actor_loss', actor_loss, total_steps)
            writer.add_scalar('alpha', trainer.alpha, total_steps) # Comment out if using mt_trainer

        # Compute interest (success variance) for task selection
        interests = []
        for task_idx, task_id in enumerate(task_list):
            actor.eval()  # Set actor to evaluation mode
            # Create eval env for task
            eval_env = gym.make(
                task_id,
                num_envs=64,
                obs_mode='rgb',
                control_mode=config.control_mode,
                reward_mode='sparse',
                sensor_configs=sensor_configs
            )
            eval_env = CustomFlattenWrapper(eval_env)
            eval_env = ManiSkillVectorEnv(eval_env, num_envs=64, ignore_terminations=True, auto_reset=False)
            # Determine steps per episode
            steps_per_episode = gym_utils.find_max_episode_steps_value(eval_env)

            obs, info = eval_env.reset()
            # Add task index to observations
            obs['task'] = torch.full((64, 1), task_idx, device=buffer_device, dtype=torch.int)

            for _ in range(steps_per_episode):
                # Get deterministic actions
                actions = actor.get_eval_action(obs)
                next_obs, _, _, _, info = eval_env.step(actions)
                # Add task index to next observations
                next_obs['task'] = torch.full((64, 1), task_idx, device=buffer_device, dtype=torch.int)
                obs = next_obs
            successes = info['success']
            success_rate = successes.float().mean()
            # Log success rate
            writer.add_scalar(f'{task_id}_success_rate', success_rate, total_steps)
            # Interest: success_rate * (1 - success_rate)
            interests.append(success_rate * (1 - success_rate))
        
        # Softmax over tempered interests for task probabilities
        interest_values = torch.tensor(interests, dtype=torch.float32) * interest_temp
        task_probs = torch.softmax(interest_values, dim=0)
        # Sample next task
        selected_task_idx = torch.multinomial(task_probs, 1).item()
        selected_task_id = task_list[selected_task_idx]

        # Full evaluation and video recording every 10 episodes
        if episode % 10 == 0:
            for task_idx, task_id in enumerate(task_list):
                # Create recording eval env
                eval_env = gym.make(
                    task_id,
                    num_envs=4,
                    obs_mode='rgb',
                    render_mode='rgb_array',
                    control_mode=config.control_mode,
                    reward_mode='sparse',
                    sensor_configs=sensor_configs
                )
                eval_env = CustomFlattenWrapper(eval_env)
                eval_env = ManiSkillVectorEnv(eval_env, num_envs=4, ignore_terminations=True, auto_reset=False)
                steps_per_episode = gym_utils.find_max_episode_steps_value(eval_env)
                eval_env = RecordEpisode(
                    eval_env,
                    output_dir=render_output_dir,
                    avoid_overwriting_video=True,
                    save_trajectory=False,
                    max_steps_per_video=steps_per_episode,
                    video_fps=25
                )
                actor.eval()
                obs, _ = eval_env.reset()
                # Add task index to observations
                obs['task'] = torch.full((4, 1), task_idx, device=buffer_device, dtype=torch.int)
                for _ in range(steps_per_episode):
                    # Get deterministic actions
                    actions = actor.get_eval_action(obs)
                    next_obs, rewards, _, _, _ = eval_env.step(actions)
                    # Add task index to next observations
                    next_obs['task'] = torch.full((4, 1), task_idx, device=buffer_device, dtype=torch.int)
                    obs = next_obs
                # Rename recorded video
                video_path = os.path.join(render_output_dir, f'{eval_env._video_id}.mp4')
                new_video_path = os.path.join(render_output_dir, f'{task_id}_{total_steps}.mp4')
                if os.path.exists(video_path):
                    os.rename(video_path, new_video_path)

            # Save model checkpoints
            os.makedirs(f'mt_runs/{run_name}/ckpt', exist_ok=True)
            model_path = f'mt_runs/{run_name}/ckpt/{episode}.pt'
            torch.save({
                'actor': actor.state_dict(),
                'q1': q1_target.state_dict(),
                'q2': q2_target.state_dict(),
            }, model_path)

        # Update progress bar with metrics
        pbar.set_postfix(
            total_steps=total_steps,
            task=selected_task_id
        )

    # Clean up environments and writer
    env.close()
    eval_env.close()
    writer.close()