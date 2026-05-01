import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.tri as mtri



data = np.loadtxt("surface_100.txt")

# Sort by x and remove duplicates
order = np.argsort(data[:, 0])
data = data[order]
# Drop near-duplicate x values
_, unique = np.unique(np.round(data[:, 0], 8), return_index=True)
data = data[np.sort(unique)]

x, y = data[:, 0], data[:, 1]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, y, "b-", lw=1.5, marker="o", ms=3)
ax.set_xlabel(r"$x$")
ax.set_ylabel(r"$y$")
ax.set_title(r"Free surface at step 100")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()