import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

class GridWorld:
    def __init__(self):
        # Grid dimensions [cite: 13-24]
        self.rows = 6
        self.cols = 6
        self.gamma = 0.99  # Discount factor [cite: 31]
        
        # Reward constants [cite: 27]
        self.r_white = -0.05
        self.r_green = 1.0
        self.r_brown = -1.0
        
        # Initialize rewards and utilities
        self.rewards = np.full((self.rows, self.cols), self.r_white)
        self.utilities = np.zeros((self.rows, self.cols))
        self.walls = np.zeros((self.rows, self.cols), dtype=bool)
        
        # Define coordinates based on the assignment image 
        self.green_squares = [(0,0), (0,2), (0,5), (1,3), (2,4), (3,5)]
        self.brown_squares = [(1,1), (1,5), (2,2), (3,3), (4,4)]
        self.walls_squares = [(0,1), (1,4), (4,1), (4,2), (4,3)]
        self.start_pos = (3, 2)
        
        # Define actions
        self.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
        
        self._setup_maze()

    def _setup_maze(self):
        """Sets up the specific maze layout from the assignment [cite: 13-24]."""
        # Green Squares (+1)
        for r, c in self.green_squares: self.rewards[r, c] = self.r_green
            
        # Brown Squares (-1)
        for r, c in self.brown_squares: self.rewards[r, c] = self.r_brown
        
        for r, c in self.walls_squares: self.walls[r, c] = True
        

    def get_next_state(self, r, c, action):
        """Calculates destination. If hits wall/edge, stays put."""
        if action == 'UP': next_r, next_c = r - 1, c
        elif action == 'DOWN': next_r, next_c = r + 1, c
        elif action == 'LEFT': next_r, next_c = r, c - 1
        elif action == 'RIGHT': next_r, next_c = r, c + 1
        
        if 0 <= next_r < self.rows and 0 <= next_c < self.cols and not self.walls[next_r, next_c]:
            return next_r, next_c
        return r, c

    def get_transition_prob(self, r, c, action):
        """
        Returns a list of (probability, next_state_utility) 
        based on the 0.8 / 0.1 / 0.1 rule.
        """
        probs = []
        # Intended direction (0.8)
        probs.append((0.8, self.get_next_state(r, c, action)))
        
        # Orthogonal directions (0.1 each)
        if action in ['UP', 'DOWN']:
            probs.append((0.1, self.get_next_state(r, c, 'LEFT')))
            probs.append((0.1, self.get_next_state(r, c, 'RIGHT')))
        else:
            probs.append((0.1, self.get_next_state(r, c, 'UP')))
            probs.append((0.1, self.get_next_state(r, c, 'DOWN')))
        return probs

    def visualize(self, current_utilities=None, policy=None):
        """Visualizes the grid, utilities, and policy[cite: 30]."""
        data = current_utilities if current_utilities is not None else self.utilities
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(data, cmap='RdYlGn', interpolation='nearest')
        
        for r in range(self.rows):
            for c in range(self.cols):
                if self.walls[r, c]:
                    ax.text(c, r, 'WALL', ha='center', va='center', weight='bold')
                else:
                    # Display Utility Value
                    ax.text(c, r, f'{data[r, c]:.2f}', ha='center', va='bottom')
                    # If policy is provided, draw arrows
                    if policy:
                        move = policy[r, c]
                        arrow = {'UP': '↑', 'DOWN': '↓', 'LEFT': '←', 'RIGHT': '→'}.get(move, '')
                        ax.text(c, r, arrow, ha='center', va='top', fontsize=15, color='blue')
        plt.show()
    
    def visualize_grid(self, utilities, policy=None, title="GridWorld Utilities"):
        """
        Visualizes the grid with utilities and an optional policy overlay.
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Create a masked array for the utilities to handle walls visually
        display_data = np.copy(utilities)
        
        # Use a diverging colormap: Red (Low) -> Yellow -> Green (High)
        im = ax.imshow(display_data, cmap='RdYlGn', interpolation='nearest')
        
        # Add colorbar for scale
        plt.colorbar(im, ax=ax, label='Utility (U)')

        # Label formatting
        ax.set_xticks(np.arange(self.cols))
        ax.set_yticks(np.arange(self.rows))
        ax.set_xticklabels([f'C{i}' for i in range(self.cols)])
        ax.set_yticklabels([f'R{i}' for i in range(self.rows)])

        for r in range(self.rows):
            for c in range(self.cols):
                if self.walls[r, c]:
                    # Draw a grey box for walls [cite: 23]
                    ax.add_patch(plt.Rectangle((c-0.5, r-0.5), 1, 1, color='grey'))
                    ax.text(c, r, 'WALL', ha='center', va='center', weight='bold', color='white')
                else:
                    # 1. Display Utility Value [cite: 47, 52]
                    color = "black"
                    ax.text(c, r, f'U={utilities[r, c]:.3f}', ha='center', va='center', 
                            color=color, fontsize=9, fontweight='bold')
                    
                    # 2. Overlay Policy Arrows if provided 
                    if policy is not None:
                        action = policy[r, c]
                        dx, dy = 0, 0
                        if action == 'UP': dy = -0.3
                        elif action == 'DOWN': dy = 0.3
                        elif action == 'LEFT': dx = -0.3
                        elif action == 'RIGHT': dx = 0.3
                        
                        if dx != 0 or dy != 0:
                            ax.arrow(c, r, dx, dy, head_width=0.1, head_length=0.1, 
                                    fc='blue', ec='blue', alpha=0.6)

        plt.title(title)
        plt.grid(visible=False)
        plt.show()
    
    def visualize_initial_state(self):
        """
        Renders the starting environment with rewards and walls 
        as specified in the assignment.
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Set up grid boundaries
        ax.set_xlim(0, self.cols)
        ax.set_ylim(0, self.rows)
        ax.set_xticks(np.arange(0, self.cols, 1))
        ax.set_yticks(np.arange(0, self.rows, 1))
        ax.grid(True, color='black', linewidth=1)
        
        # Ensure (0,0) is at the top-left to match the grid layout 
        ax.invert_yaxis()

        for r in range(self.rows):
            for c in range(self.cols):
                coords = (r, c)
                
                # Determine color and label based on state type 
                if coords in self.walls_squares:
                    facecolor = '#808080' # Grey
                    text = "Wall"
                elif coords in self.green_squares:
                    facecolor = '#32CD32' # LimeGreen (+1)
                    text = "+1"
                elif coords in self.brown_squares:
                    facecolor = '#D2691E' # Chocolate/Brown (-1)
                    text = "-1"
                else:
                    facecolor = '#FFFFFF' # White (-0.05)
                    text = ""
                
                # Draw the cell
                rect = mpatches.Rectangle((c, r), 1, 1, facecolor=facecolor, edgecolor='black')
                ax.add_patch(rect)
                
                # Add "Start" label specifically 
                if coords == self.start_pos:
                    ax.text(c + 0.5, r + 0.5, "Start", va='center', ha='center', weight='bold')
                elif text:
                    ax.text(c + 0.5, r + 0.5, text, va='center', ha='center', 
                            weight='bold', color='white' if facecolor != '#FFFFFF' else 'black')

        plt.title("SC4003 Assignment 1: Initial Maze Setup", pad=20)
        plt.show()
    


# Instantiate the environment
# env = GridWorld()
# env.visualize_initial_state()
# env.visualize()

# Assuming 'final_utilities' and 'optimal_policy' are NumPy arrays from your math logic
# env.visualize_grid(final_utilities, policy=optimal_policy, title="Optimal Policy (Value Iteration)")