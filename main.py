"""
Main entry point for the Particle Life simulation.
Orchestrates the lifecycle of the application, including input handling, 
camera transformations, physics stepping, and UI rendering.
"""
import taichi as ti
import numpy as np
import time
import config
import simulation as sim
import gui_panel # Custom module for UI abstraction

def main():
    # 1. INITIALIZATION
    # Set up the initial random positions and interaction matrices
    sim.init_universe()
    sim.randomize_rules()
    
    # Initialize the GGUI window and its components
    window = ti.ui.Window("Particle Life", (config.WIDTH, config.HEIGHT))
    canvas = window.get_canvas()
    gui = window.get_gui()
    
    # Application state flags
    paused = False
    show_gui = True
    prev_mouse = None
    
    # Cached NumPy buffers for GUI editing to avoid heavy GPU-CPU sync every frame
    rules_np = sim.rules.to_numpy()
    colors_np = sim.base_colors.to_numpy()
    
    # Frame rate tracking
    last_time = time.time()
    fps = 0.0

    # 2. MAIN APPLICATION LOOP
    while window.running:
        # Calculate Delta Time and FPS for the performance monitor
        curr_time = time.time()
        fps = 1.0 / (curr_time - last_time) if curr_time != last_time else 0.0
        last_time = curr_time

        # Get current mouse position (normalized 0-1) and scale to pixel coordinates
        curr_m = np.array(window.get_cursor_pos()) * [config.WIDTH, config.HEIGHT]
        
        # 3. EVENT HANDLING (Keyboard/Clicks)
        for e in window.get_events(ti.ui.PRESS):
            if e.key == ti.ui.ESCAPE: window.running = False
            if e.key == ti.ui.SPACE: paused = not paused  # Toggle simulation state
            if e.key == ti.ui.TAB: show_gui = not show_gui # Toggle UI visibility
            if e.key == 'r': 
                # Quick randomization shortcut
                sim.randomize_rules()
                rules_np = sim.rules.to_numpy()

        # Handle zoom levels via mouse wheel scroll
        for e in window.get_events():
            if hasattr(e, 'delta'): 
                sim.zoom[None] = max(0.1, sim.zoom[None] + e.delta[1] * 0.05)

        # 4. CAMERA CONTROLS
        # Middle Mouse Button (MMB) for panning the simulation view
        if window.is_pressed(ti.ui.MMB) and prev_mouse is not None:
            sim.camera_offset[None] += ti.Vector([
                (curr_m[0] - prev_mouse[0]) / sim.zoom[None], 
                (curr_m[1] - prev_mouse[1]) / sim.zoom[None]
            ])
        prev_mouse = curr_m

        # 5. MOUSE INTERACTION LOGIC
        # We disable world interaction if the UI is visible to prevent "click-through"
        if show_gui:
            sim.mouse_force[None] = 0.0 
        else:
            # LMB for Attraction, RMB for Repulsion
            mag = sim.mouse_force_mag[None]
            sim.mouse_force[None] = mag if window.is_pressed(ti.ui.LMB) else \
                                   (-mag if window.is_pressed(ti.ui.RMB) else 0)
        
        # Transform Screen coordinates to World coordinates (accounting for Zoom and Offset)
        center_v = ti.Vector([config.WIDTH/2, config.HEIGHT/2])
        m_world = (ti.Vector([curr_m[0], curr_m[1]]) - center_v) / sim.zoom[None] + center_v
        sim.mouse_pos_world[None] = (m_world - sim.camera_offset[None]) % ti.Vector([config.WIDTH, config.HEIGHT])

        # 6. PHYSICS UPDATE
        if not paused:
            # Split the time step into multiple substeps for numerical stability
            for _ in range(config.SUBSTEPS):
                sim.update_grid_structure() # Rebuild spatial grid
                sim.reorder_particles()    # Sort for memory locality
                sim.update_physics(config.DT_VAL / config.SUBSTEPS)

        # 7. RENDERING
        # Compute the final pixel buffer on the GPU
        sim.render()
        # Display the computed buffer to the window canvas
        canvas.set_image(sim.pixels)

        # Draw the Settings Panel from the GUI module
        if show_gui:
            rules_np, colors_np = gui_panel.draw_settings_panel(gui, fps, rules_np, colors_np)
                    
        # Update the window display
        window.show()

if __name__ == "__main__":
    main()