import torch
import numpy as np
from environment import *

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class BaselineAgent:
    
    def __init__(self, n_row, n_aisle, arrival_rate, capacity, depot, inter_aisle_distance, 
                 pick_up_time, drop_off_time, alpha):
        self.n_row = n_row
        self.n_aisle = n_aisle
        self.n_col = n_aisle * 3
        self.capacity = capacity
        self.depot = depot
        self.alpha = alpha
        
        # Track S-pattern state
        # Start at depot aisle, going up
        self.target_aisle = depot  # Current target aisle in S-pattern
        self.aisle_direction = 1  # 1 = going up through aisle, -1 = going down through aisle
        
        # Create environment (same as DQN agent)
        self.env = Env(n_row, n_aisle, arrival_rate, capacity, depot, 
                      inter_aisle_distance, pick_up_time, drop_off_time, alpha)
    
    def select_optimal_action(self, stateM, stateP, allowed_actions):

        # Convert to numpy for easier manipulation
        stateM_np = stateM.cpu().numpy()
        
        # Convert allowed_actions to list format
        if isinstance(allowed_actions, list):
            allowed_actions_list = allowed_actions
        elif isinstance(allowed_actions, torch.Tensor):
            allowed_actions_list = allowed_actions.cpu().tolist()
        else:
            allowed_actions_list = list(allowed_actions)
        
        # Extract state information
        direction = stateM_np[0] 
        left_bound = int(stateM_np[1])
        current_capacity = int(stateM_np[3])
        current_aisle = int(left_bound // 2)  
        
        if current_aisle == self.depot and direction == 1 and current_capacity == self.capacity:
            self.target_aisle = self.depot
            self.aisle_direction = 1
            if 3 in allowed_actions_list:
                return torch.tensor(3, device=device)
        
        # Rule 1: If capacity is full (but not at depot), go to depot to drop off
        if current_capacity == 0:
            if direction < 1:  # Not at bottom
                # Go down to reach bottom
                if 4 in allowed_actions_list:
                    return torch.tensor(4, device=device)
            else:
                # At bottom, navigate to depot
                if current_aisle < self.depot:
                    if 1 in allowed_actions_list:
                        return torch.tensor(1, device=device)
                elif current_aisle > self.depot:
                    if 2 in allowed_actions_list:
                        return torch.tensor(2, device=device)
                else:
                    # At depot, drop off
                    if 0 in allowed_actions_list:
                        # Reset S-pattern after unloading: start at depot, going up
                        self.target_aisle = self.depot
                        self.aisle_direction = 1
                        return torch.tensor(0, device=device)
        
        # Rule 2: If at depot and capacity is not full, start S-pattern immediately
        if current_aisle == self.depot and direction == 1 and current_capacity < self.capacity:
            # Start S-pattern from depot - prioritize movement, never wait
            self.target_aisle = self.depot
            self.aisle_direction = 1  # Start going up
            # Try to move up first
            if 3 in allowed_actions_list:
                return torch.tensor(3, device=device)
            # If can't go up, try other movement actions
            elif 1 in allowed_actions_list:  # Move right
                return torch.tensor(1, device=device)
            elif 2 in allowed_actions_list:  # Move left
                return torch.tensor(2, device=device)
            elif 4 in allowed_actions_list:  # Move down 
                return torch.tensor(4, device=device)
            # Only wait if no movement is possible 
            elif 0 in allowed_actions_list:
                return torch.tensor(0, device=device)
        
        # Rule 3: S-pattern - navigate to target aisle if not there yet
        if current_aisle != self.target_aisle:
            # Move horizontally to reach target aisle
            if current_aisle < self.target_aisle:
                if 1 in allowed_actions_list:  # Move right
                    return torch.tensor(1, device=device)
                # If can't move right, try vertical movement to continue pattern
                elif 3 in allowed_actions_list:  # Move up
                    return torch.tensor(3, device=device)
                elif 4 in allowed_actions_list:  # Move down
                    return torch.tensor(4, device=device)
            elif current_aisle > self.target_aisle:
                if 2 in allowed_actions_list:  # Move left
                    return torch.tensor(2, device=device)
                # If can't move left, try vertical movement to continue pattern
                elif 3 in allowed_actions_list:  # Move up
                    return torch.tensor(3, device=device)
                elif 4 in allowed_actions_list:  # Move down
                    return torch.tensor(4, device=device)
        
        # Rule 4: In target aisle, follow S-pattern (up or down based on aisle direction)
        if current_aisle == self.target_aisle:
            # If going up through this aisle
            if self.aisle_direction == 1:
                if direction == -1:  # Reached top of aisle
                    # Move to next aisle (right) and change direction to down
                    if self.target_aisle < self.n_aisle - 1:
                        self.target_aisle += 1
                        self.aisle_direction = -1
                        if 1 in allowed_actions_list:  # Move right to next aisle
                            return torch.tensor(1, device=device)
                    else:
                        # Reached last aisle, wrap around: go back to first aisle (0)
                        self.target_aisle = 0
                        self.aisle_direction = 1  # Start going up in first aisle
                        if 2 in allowed_actions_list:  # Move left to first aisle
                            return torch.tensor(2, device=device)
                elif direction == 1:  # At bottom, start going up
                    if 3 in allowed_actions_list:
                        return torch.tensor(3, device=device)
                    # If can't go up, try side movement
                    elif 1 in allowed_actions_list:  # Move right
                        return torch.tensor(1, device=device)
                    elif 2 in allowed_actions_list:  # Move left
                        return torch.tensor(2, device=device)
                else:  # In middle, continue going up
                    if 3 in allowed_actions_list:
                        return torch.tensor(3, device=device)
                    # If can't go up, try side movement
                    elif 1 in allowed_actions_list:  # Move right
                        return torch.tensor(1, device=device)
                    elif 2 in allowed_actions_list:  # Move left
                        return torch.tensor(2, device=device)
            
            # If going down through this aisle
            elif self.aisle_direction == -1:
                if direction == 1:  # Reached bottom of aisle
                    if self.target_aisle < self.n_aisle - 1:
                        self.target_aisle += 1
                        self.aisle_direction = 1
                        if 1 in allowed_actions_list:  # Move right to next aisle
                            return torch.tensor(1, device=device)
                    else:
                        self.target_aisle = 0
                        self.aisle_direction = 1  # Start going up in first aisle
                        if 2 in allowed_actions_list:  # Move left to first aisle
                            return torch.tensor(2, device=device)
                elif direction == -1:  # At top, start going down
                    if 4 in allowed_actions_list:
                        return torch.tensor(4, device=device)
                    # If can't go down, try horizontal movement
                    elif 1 in allowed_actions_list:  # Move right
                        return torch.tensor(1, device=device)
                    elif 2 in allowed_actions_list:  # Move left
                        return torch.tensor(2, device=device)
                else:  # In middle, continue going down
                    if 4 in allowed_actions_list:
                        return torch.tensor(4, device=device)
                    # If can't go down, try horizontal movement
                    elif 1 in allowed_actions_list:  # Move right
                        return torch.tensor(1, device=device)
                    elif 2 in allowed_actions_list:  # Move left
                        return torch.tensor(2, device=device)
        

        movement_actions = [1, 2, 3, 4]  # right, left, up, down
        for action in movement_actions:
            if action in allowed_actions_list:
                return torch.tensor(action, device=device)
        
        # If no movement action is available, use action 0 (should be rare)
        if 0 in allowed_actions_list:
            return torch.tensor(0, device=device)
        else:
            return torch.tensor(allowed_actions_list[0], device=device)
    
    def select_action(self, stateM, stateP, allowed_actions):
        return self.select_optimal_action(stateM, stateP, allowed_actions)

