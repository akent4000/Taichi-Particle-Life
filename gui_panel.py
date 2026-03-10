"""
GUI module for the Particle Life simulation.
Handles the rendering of the settings panel and synchronizes UI changes with GPU fields.
"""
import config
import simulation as sim

def draw_settings_panel(gui, fps, rules_np, colors_np):
    """
    Draws the interactive UI panel and manages data flow between NumPy arrays 
    and Taichi GPU fields.
    """
    # Create a floating sub-window with defined coordinates and size
    with gui.sub_window("Settings Panel", 0.02, 0.02, 0.45, 0.9):
        # Display real-time simulation statistics
        gui.text(f"Atoms: {config.NUM_ATOMS} | FPS: {fps:.1f}")
        
        # --- VISUAL SETTINGS ---
        gui.text("Visuals:")
        # Control the fading effect (0.0 = no trails, 1.0 = permanent trails)
        sim.trail_decay[None] = gui.slider_float("Trail Decay", sim.trail_decay[None], 0.0, 1.0)
        # Global particle rendering size
        sim.p_diameter[None] = gui.slider_float("Size", sim.p_diameter[None], 1.0, 8.0)

        # --- PHYSICS PARAMETERS ---
        gui.text("Physics:")
        # Velocity damping (lower values make particles feel 'heavier')
        sim.friction[None] = gui.slider_float("Friction", sim.friction[None], 0.1, 0.99)
        # Global interaction force multiplier
        sim.force_factor[None] = gui.slider_float("Force", sim.force_factor[None], 0.1, 5.0)
        # The maximum distance at which particles attract/repel each other
        sim.r_max_dynamic[None] = gui.slider_float("Radius", sim.r_max_dynamic[None], 10.0, 150.0)
        
        # --- MOUSE INTERACTION ---
        gui.text("Mouse Interaction:")
        # Area of effect for the mouse brush
        sim.mouse_radius[None] = gui.slider_float("Mouse Radius", sim.mouse_radius[None], 50.0, 800.0)
        # Intensity of attraction (LMB) or repulsion (RMB)
        sim.mouse_force_mag[None] = gui.slider_float("Mouse Force", sim.mouse_force_mag[None], 1.0, 30.0)
        
        # --- INTERACTION RULES ---
        if gui.button("Randomize (R)"): 
            sim.randomize_rules()
            # Sync the NumPy buffer with the newly generated GPU rules
            rules_np[:] = sim.rules.to_numpy()
        
        changed = False
        # Iterate through each particle type to build the rule matrix
        for i in range(config.NUM_TYPES):
            # Color picker for each species
            new_c = gui.color_edit_3(f"T{i}", tuple(colors_np[i]))
            if new_c != tuple(colors_np[i]): 
                colors_np[i], changed = new_c, True
            
            for j in range(config.NUM_TYPES):
                # Unique ID (##i j) is required for ImGui labels to prevent conflicts
                new_val = gui.slider_float(f"{i}->{j}##{i}{j}", rules_np[i, j], -1.0, 1.0)
                if new_val != rules_np[i, j]: 
                    rules_np[i, j], changed = new_val, True
        
        # Push updated CPU values back to GPU memory if any changes occurred
        if changed: 
            sim.rules.from_numpy(rules_np)
            sim.base_colors.from_numpy(colors_np)
            
    return rules_np, colors_np