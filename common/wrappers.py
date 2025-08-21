from mani_skill.utils.wrappers.flatten import FlattenRGBDObservationWrapper
import torch
    
# Custom wrapper to flatten RGBD observations with canonical 'extra' field order
class CustomFlattenWrapper(FlattenRGBDObservationWrapper):
    # Initialize with options for RGB, depth, state, and depth separation
    def __init__(self, env, rgb=True, depth=True, state=True, sep_depth=True):
        super().__init__(env, rgb, depth, state, sep_depth)

    # Fill or recreate 'extra' dict in canonical order, providing defaults if needed
    def _fill_obs(self, obs):
        # Get existing values with defaults
        tcp_pose = obs['extra']['tcp_pose']
        is_grasped = obs['extra'].get('is_grasped', 
                                    torch.zeros((self.num_envs, 1), 
                                                device=obs['agent']['qpos'].device, dtype=torch.bool))
        goal_pos = obs['extra'].get('goal_pos',
                                torch.zeros((self.num_envs, 3), 
                                            device=obs['agent']['qpos'].device))
        
        # Recreate 'extra' dict in canonical order (matching PickCube's natural order)
        obs['extra'] = {
            'is_grasped': is_grasped, 
            'tcp_pose': tcp_pose,
            'goal_pos': goal_pos
        }
        return obs

    # Process observation: fill extras first, then flatten via parent class
    def observation(self, observation):
        observation = self._fill_obs(observation)
        return super().observation(observation)