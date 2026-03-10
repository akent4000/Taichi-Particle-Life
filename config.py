"""
Configuration module for the Particle Life simulation.
Contains all global constants, grid setup, and initial physics parameters.
"""
import math

# --- MAIN SETTINGS ---
WIDTH, HEIGHT = 700, 700       # Window dimensions in pixels
NUM_ATOMS = 20000                # Total number of simulated particles
NUM_TYPES = 12                   # Number of distinct particle types (colors/behaviors)

# --- SPATIAL GRID OPTIMIZATION ---
# The grid is used to partition space, reducing neighbor search complexity 
# from O(N^2) to roughly O(N).
GRID_CELL_SIZE = 40.0  
GRID_COLS = math.ceil(WIDTH / GRID_CELL_SIZE)
GRID_ROWS = math.ceil(HEIGHT / GRID_CELL_SIZE)
NUM_CELLS = GRID_COLS * GRID_ROWS

# --- PHYSICS ENGINE SETTINGS ---
DT_VAL = 0.02                    # Base delta time per frame
SUBSTEPS = 4                     # Physics iterations per frame for calculation stability
EPSILON = 0.1                    # Small constant to prevent division by zero during force calculations