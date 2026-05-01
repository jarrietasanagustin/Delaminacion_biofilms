"""
Program to read a vtu file and plot the evolution of 
the mesh over time.

Jorge Arrieta 
April 2026
"""
import numpy as np
import pyvista as pv
import matplotlib as mpl
import matplotlib.pyplot as plt


# --- Publication-style defaults ---
mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Computer Modern Roman', 'Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.linewidth': 0.8,
    'lines.linewidth': 1.0,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'text.usetex': True, 
})

# --- Load data ---
step = 500
mesh = pv.read(f'datos_{step}.vtu')
#mesh = mesh.cell_data_to_point_data()
u = mesh.point_data['U']
v = mesh.point_data['V']
mesh.point_data['speed'] = np.sqrt(u**2 + v**2)
mesh.point_data['velocity'] = np.column_stack([u, v, np.zeros_like(u)])

# --- Resample to regular grid (PyVista does this fast and robustly) ---
xb = mesh.bounds
nx, ny = 600, 80
grid = pv.ImageData(
    dimensions=(nx, ny, 1),
    spacing=((xb[1]-xb[0])/(nx-1), (xb[3]-xb[2])/(ny-1), 1),
    origin=(xb[0], xb[2], 0),
)
sampled = grid.sample(mesh)

# Reshape to 2D arrays for matplotlib
speed = sampled['speed'].reshape(ny, nx)
U = sampled['velocity'][:, 0].reshape(ny, nx)
V = sampled['velocity'][:, 1].reshape(ny, nx)
mask = sampled['vtkValidPointMask'].reshape(ny, nx).astype(bool)

# Mask points outside the deformed domain
speed = np.ma.array(speed, mask=~mask)
U = np.ma.array(U, mask=~mask)
V = np.ma.array(V, mask=~mask)

xi = np.linspace(xb[0], xb[1], nx)
yi = np.linspace(xb[2], xb[3], ny)

# --- Plot ---
fig, ax = plt.subplots(figsize=(7.0, 1.6), constrained_layout=True)

cf = ax.contourf(xi, yi, speed, levels=100, cmap='jet')
#ax.contour(xi, yi, speed, levels=10, colors='black',
#           linewidths=0.3, alpha=0.4)

# Streamlines on the same regular grid — fast and clean
ax.streamplot(xi, yi, U, V, color='white', density=1.4,
              linewidth=0.5, arrowsize=0.7)

ax.set_xlabel(r'$x$')
ax.set_ylabel(r'$y$')
ax.set_aspect('equal')
ax.set_xlim(xb[0], xb[1])
ax.set_ylim(xb[2], xb[3])

cbar = fig.colorbar(cf, ax=ax, pad=0.02, aspect=12, shrink=0.9)
cbar.set_label(r'$|\mathbf{u}|$')
vmax = speed.max()
vmin = speed.min()
print(vmin)
cbar.set_ticks(np.linspace(vmin, vmax, 4))
cbar.outline.set_linewidth(0.6)

fig.savefig(f'flow_{step}.pdf')   # PDF for vector-quality figures
fig.savefig(f'flow_{step}.png', dpi=300)
plt.close(fig)

mesh.point_data['speed'] = np.sqrt(u**2 + v**2)
mesh.plot(scalars='speed', cmap='viridis', cpos='xy',
          off_screen=True, screenshot='flow_pv.png',
          window_size=[1400, 300])
print('saved flow_pv.png')