
# GPU-Accelerated Particle Life Simulation
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg)

> **Note:** If the video doesn't load, check the `assets/` folder.



https://github.com/user-attachments/assets/67f9e36e-d2d6-4f02-8c6c-586c2690f802



A high-performance interactive simulation of emergent life-like patterns, built with **Python** and **Taichi Lang**. This project leverages GPU parallel computing to simulate 30,000+ particles with $O(N)$ complexity using spatial partitioning.

## Technical Highlights

* **Massively Parallel Architecture:** All physics calculations and rendering are offloaded to the GPU via Taichi kernels, ensuring high FPS even with high particle counts.
* **Spatial Grid Optimization:** Implements a spatial hashing (grid-based) neighbor search. By partitioning the 2D world into a uniform grid, the complexity of force calculations is reduced from $O(N^2)$ to $O(N)$.
* **Numerical Stability:** Uses a substepping integration method to maintain simulation stability at higher force magnitudes.
* **Memory Locality:** Implements a GPU-based counting sort to reorder particle data in memory according to their spatial grid cells, significantly improving cache hit rates during neighbor lookups.
* **Modular Design:** Separated into logical modules for configuration, physics engine, GUI abstraction, and main orchestration.

## Quick Start

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```


2. **Run the simulation:**
```bash
python main.py
```

## Controls & Interaction

* **LMB / RMB:** Apply attractive or repulsive forces (Interactive Brush).
* **Mouse Wheel:** Dynamic zoom.
* **MMB + Drag:** Camera panning.
* **TAB:** Toggle the **ImGui-based** Settings Panel.
* **SPACE:** Pause/Resume physics integration.
* **R:** Randomize the interaction rule matrix.

## Configurable Parameters

The simulation allows real-time adjustment of:

* **Interaction Rules:** A $12 \times 12$ matrix defining attraction/repulsion between species.
* **Physics:** Friction (damping), global force scale, and interaction radius.
* **Visuals:** Particle size and **Trail Decay** (framebuffer persistence factor).
* **Input:** Mouse interaction radius and force magnitude.
