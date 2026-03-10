"""
Core GPU simulation module powered by Taichi.
Handles memory allocation, spatial hashing, physics updates, and rendering.
"""
import taichi as ti
import config

# Initialize Taichi on the GPU before defining fields
ti.init(arch=ti.gpu)

# --- TAICHI FIELDS (GPU Memory Allocation) ---

# Particle properties: position, velocity, and type
x = ti.Vector.field(2, dtype=ti.f32, shape=config.NUM_ATOMS)
v = ti.Vector.field(2, dtype=ti.f32, shape=config.NUM_ATOMS)
atom_type = ti.field(dtype=ti.i32, shape=config.NUM_ATOMS)

# Sorted properties (used to improve memory locality and cache hits during neighbor search)
x_sorted = ti.Vector.field(2, dtype=ti.f32, shape=config.NUM_ATOMS)
v_sorted = ti.Vector.field(2, dtype=ti.f32, shape=config.NUM_ATOMS)
type_sorted = ti.field(dtype=ti.i32, shape=config.NUM_ATOMS)

# Simulation rules and aesthetics
rules = ti.field(dtype=ti.f32, shape=(config.NUM_TYPES, config.NUM_TYPES))
base_colors = ti.Vector.field(3, dtype=ti.f32, shape=config.NUM_TYPES)
pixels = ti.Vector.field(3, dtype=ti.f32, shape=(config.WIDTH, config.HEIGHT))

# Spatial grid data structures (Countingsort algorithm implementation on GPU)
grid_counts = ti.field(dtype=ti.i32, shape=config.NUM_CELLS)
grid_offsets = ti.field(dtype=ti.i32, shape=config.NUM_CELLS)
temp_offsets = ti.field(dtype=ti.i32, shape=config.NUM_CELLS) 

# Global interactive variables (scalars and vectors)
friction = ti.field(dtype=ti.f32, shape=())
force_factor = ti.field(dtype=ti.f32, shape=())
r_max_dynamic = ti.field(dtype=ti.f32, shape=())
camera_offset = ti.Vector.field(2, dtype=ti.f32, shape=())
zoom = ti.field(dtype=ti.f32, shape=())
p_diameter = ti.field(dtype=ti.f32, shape=())
mouse_pos_world = ti.Vector.field(2, dtype=ti.f32, shape=())
mouse_force = ti.field(dtype=ti.f32, shape=())
mouse_radius = ti.field(dtype=ti.f32, shape=())
mouse_force_mag = ti.field(dtype=ti.f32, shape=())
trail_decay = ti.field(dtype=ti.f32, shape=())

# Set default interactive values
friction[None], force_factor[None], r_max_dynamic[None] = 0.5, 0.5, 40.0
camera_offset[None], zoom[None], p_diameter[None] = [0.0, 0.0], 1.0, 1.0
mouse_radius[None] = 300.0
mouse_force_mag[None] = 7.0
trail_decay[None] = 0.85
@ti.func
def get_cell_index(pos):
    """Calculates the 1D grid array index for a given 2D position."""
    c = ti.cast(pos.x / config.GRID_CELL_SIZE, ti.i32)
    r = ti.cast(pos.y / config.GRID_CELL_SIZE, ti.i32)
    return ti.math.clamp(c, 0, config.GRID_COLS-1) * config.GRID_ROWS + ti.math.clamp(r, 0, config.GRID_ROWS-1)

@ti.kernel
def init_universe():
    """Initializes particle positions, types, and base colors based on hues."""
    for i in x:
        x[i] = [ti.random() * config.WIDTH, ti.random() * config.HEIGHT]
        atom_type[i] = ti.cast(ti.random() * config.NUM_TYPES, ti.i32)
        v[i] = [0.0, 0.0]
    
    for i in base_colors:
        hue = float(i) / config.NUM_TYPES
        # Convert hue to RGB representation
        base_colors[i] = ti.math.clamp(ti.Vector([ti.abs(hue*6-3)-1, 2-ti.abs(hue*6-2), 2-ti.abs(hue*6-4)]), 0.0, 1.0)

@ti.kernel
def randomize_rules():
    """Generates a random interaction matrix ranging from -1.0 (repulsion) to 1.0 (attraction)."""
    for i, j in rules: 
        rules[i, j] = (ti.random() - 0.5) * 2.0

@ti.kernel
def update_grid_structure():
    """Step 1 of spatial sorting: Counts particles in each cell and calculates prefix sums."""
    grid_counts.fill(0)
    
    for i in x:
        ti.atomic_add(grid_counts[get_cell_index(x[i])], 1)
    
    # Calculate prefix sum (offsets) serially
    ti.loop_config(serialize=True)
    grid_offsets[0] = 0
    for i in range(1, config.NUM_CELLS):
        grid_offsets[i] = grid_offsets[i-1] + grid_counts[i-1]
    
    # Copy offsets to a temporary field for the reordering step
    for i in range(config.NUM_CELLS):
        temp_offsets[i] = grid_offsets[i]

@ti.kernel
def reorder_particles():
    """Step 2 of spatial sorting: Places particles into sorted arrays based on their grid cell."""
    for i in x:
        cell_idx = get_cell_index(x[i])
        dest_idx = ti.atomic_add(temp_offsets[cell_idx], 1)
        
        # Prevent Illegal Address memory access
        if dest_idx < config.NUM_ATOMS: 
            x_sorted[dest_idx] = x[i]
            v_sorted[dest_idx] = v[i]
            type_sorted[dest_idx] = atom_type[i]

@ti.kernel
def update_physics(dt: ti.f32):
    """Calculates forces and updates velocities/positions for all particles."""
    ti.block_local(rules) # Optimize shared memory access for the rules matrix
    
    cur_rmax, cur_rmax2 = r_max_dynamic[None], r_max_dynamic[None]**2
    m_f, m_pos = mouse_force[None], mouse_pos_world[None]
    act_fric = ti.pow(friction[None], dt)
    world_size = ti.Vector([float(config.WIDTH), float(config.HEIGHT)])
    
    # Determine how many grid cells we need to check based on the interaction radius
    search_range = ti.cast(ti.ceil(cur_rmax / config.GRID_CELL_SIZE), ti.i32)

    for i in range(config.NUM_ATOMS):
        pos_i, vel_i, type_i = x_sorted[i], v_sorted[i], type_sorted[i]
        force = ti.Vector([0.0, 0.0])

        # 1. Apply interactive mouse forces
        if m_f != 0:
            diff_m = (m_pos - pos_i + world_size * 0.5) % world_size - world_size * 0.5
            if diff_m.norm_sqr() < mouse_radius[None]**2: 
                force += diff_m.normalized() * m_f * 5.0

        # 2. Calculate particle interactions using the spatial grid
        c_i, r_i = ti.cast(pos_i.x / config.GRID_CELL_SIZE, ti.i32), ti.cast(pos_i.y / config.GRID_CELL_SIZE, ti.i32)
        
        # Loop over neighboring cells
        for dc, dr in ti.ndrange((-search_range, search_range + 1), (-search_range, search_range + 1)):
            idx = ((c_i + dc + config.GRID_COLS) % config.GRID_COLS) * config.GRID_ROWS + ((r_i + dr + config.GRID_ROWS) % config.GRID_ROWS)
            
            # Loop over particles within the current neighboring cell
            for j in range(grid_offsets[idx], grid_offsets[idx] + grid_counts[idx]):
                diff = (x_sorted[j] - pos_i + world_size * 0.5) % world_size - world_size * 0.5
                d2 = diff.norm_sqr()
                
                if 0.0 < d2 < cur_rmax2:
                    dist = ti.sqrt(d2 + config.EPSILON)
                    g = rules[type_i, type_sorted[j]]
                    
                    # Core Artificial Life algorithm: strong repulsion at close range, 
                    # attraction/repulsion based on rule matrix at medium range.
                    f = (dist/20.0-1.0)*2.0 if dist < 20.0 else g*(1.0-ti.abs(2.0*dist-cur_rmax-20.0)/(cur_rmax-20.0))
                    force += (diff / dist) * f * force_factor[None]

        # 3. Apply forces, integrate velocity and update position
        v[i] = (vel_i + force * dt) * act_fric
        x[i] = (pos_i + v[i] * dt) % world_size
        atom_type[i] = type_i

@ti.kernel
def render():
    """Draws particles to the pixel buffer with camera offset and zoom applied."""
    # Fade out previous frame (creates a trailing effect)
    decay = trail_decay[None]
    for I in ti.grouped(pixels): 
        pixels[I] *= decay
        
    cam, z = camera_offset[None], zoom[None]
    center, world_size = ti.Vector([config.WIDTH/2, config.HEIGHT/2]), ti.Vector([config.WIDTH, config.HEIGHT])
    
    r_float = p_diameter[None] * z * 0.5
    r_sq, loop_range = r_float**2, ti.cast(ti.ceil(r_float), ti.i32) + 1

    for i in range(config.NUM_ATOMS):
        # Transform world position to screen position
        screen_pos = ((x[i] + cam) % world_size - center) * z + center
        
        # Only render if within screen bounds
        if -r_float < screen_pos.x < config.WIDTH+r_float and -r_float < screen_pos.y < config.HEIGHT+r_float:
            base, col = ti.cast(ti.floor(screen_pos), ti.i32), base_colors[atom_type[i]]
            
            # Draw particle as a circle
            for dx, dy in ti.ndrange((-loop_range, loop_range + 1), (-loop_range, loop_range + 1)):
                if float(dx**2 + dy**2) <= r_sq:
                    px, py = base.x + dx, base.y + dy
                    if 0 <= px < config.WIDTH and 0 <= py < config.HEIGHT: 
                        pixels[px, py] = col