"""
Program to read a vtu file and plot the evolution of 
the mesh over time.

Jorge Arrieta 
April 2026
"""

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

# 1. Load the FreeFEM VTU
mesh = pv.read("datos_500.vtu")
print(mesh.array_names)
print(mesh)
malla=mesh["Label"]  # Assuming 'malla' is the name of the array with the data

# 2. Build a regular grid covering the mesh bounding box
xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
#nx, ny = 100, 20           # resolution you want for plotting