# ===============================
# IMPORT LIBRARIES
# ===============================
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.datasets import mnist
from mpl_toolkits.mplot3d import Axes3D

# ===============================
# PART A: 2D TRIANGLE TRANSFORMATIONS
# ===============================
print("Running Part A: 2D Transformations...")

triangle = np.array([[1, 1], [5, 1], [3, 4]])

def plot_triangle(ax, original, transformed, title, color='red'):
    pts_orig = np.vstack([original, original[0]])
    ax.plot(pts_orig[:,0], pts_orig[:,1], marker='o', color='black', label='Original')
    pts_tr = np.vstack([transformed, transformed[0]])
    ax.plot(pts_tr[:,0], pts_tr[:,1], marker='o', color=color, label=title)
    ax.set_title(title)
    ax.grid()
    ax.axis('equal')
    ax.legend()

# Transformations
translation = triangle + np.array([2, -1])
scaling = triangle * np.array([2, 0.5])
theta = np.radians(60)
rot_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta),  np.cos(theta)]])
rotation = triangle @ rot_matrix.T
reflection = triangle * np.array([-1, 1])
shear_matrix = np.array([[1, 0],
                         [1, 1]])
shear = triangle @ shear_matrix.T
projection = triangle * np.array([0, 1])
composite = scaling @ rot_matrix.T

transforms2D = [translation, scaling, rotation, reflection, shear, projection, composite]
titles2D = ["Translated", "Scaled", "Rotated", "Reflected", "Sheared", "Projected", "Composite"]
colors2D = ['blue', 'green', 'red', 'purple', 'orange', 'brown', 'cyan']

# Create separate figure for Part A
figA, axesA = plt.subplots(1, len(transforms2D), figsize=(20, 4))
for ax, tr, title, color in zip(axesA, transforms2D, titles2D, colors2D):
    plot_triangle(ax, triangle, tr, title, color)
plt.suptitle("Part A: 2D Triangle Transformations")
plt.show(block=False)

# ===============================
# PART B: MNIST TRANSFORMATIONS
# ===============================
print("Running Part B: MNIST Transformations...")

(x_train, y_train), _ = mnist.load_data()
image = x_train[0]
points = np.column_stack(np.where(image > 0))

theta = np.radians(45)
rot_matrix = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta),  np.cos(theta)]])
rotated = points @ rot_matrix.T
reflected = points * np.array([-1, 1])
scaled = points * 2
shear_matrix = np.array([[1, 0],
                         [0.5, 1]])
sheared = points @ shear_matrix.T
projection = points * np.array([1, 0])

datasets = [rotated, reflected, scaled, sheared, projection]
titles = ["Rotated", "Reflected", "Scaled", "Sheared", "Projected"]
colors = ['red', 'purple', 'green', 'orange', 'brown']

# Separate figure for Part B
figB, axesB = plt.subplots(1, len(datasets), figsize=(20, 4))
for ax, data, title, color in zip(axesB, datasets, titles, colors):
    ax.scatter(points[:,1], -points[:,0], s=1, color='black', label='Original')
    ax.scatter(data[:,1], -data[:,0], s=1, color=color, label=title)
    ax.set_title(title)
    ax.axis('off')
    ax.legend(markerscale=5)
plt.suptitle("Part B: MNIST Transformations")
plt.show(block=False)

# ===============================
# PART C: 3D EARTHQUAKE TRANSFORMATIONS
# ===============================
print("Running Part C: 3D Earthquake Transformations...")

points3D = None
try:
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.csv"
    data = pd.read_csv(url)
    data = data[['latitude', 'longitude', 'depth']].dropna().head(50)
    points3D = data.values
except Exception as e:
    print(" Failed to load online earthquake data:", e)

if points3D is not None:
    translated = points3D + np.array([1, 1, -10])
    scaled3D = points3D * np.array([1, 1, 2])
    theta = np.radians(45)
    rot_z = np.array([[np.cos(theta), -np.sin(theta), 0],
                      [np.sin(theta),  np.cos(theta), 0],
                      [0, 0, 1]])
    rotated3D = points3D @ rot_z.T
    projection3D = points3D.copy()
    projection3D[:,2] = 0

    datasets3D = [translated, scaled3D, rotated3D, projection3D]
    titles3D = ["Translated", "Scaled", "Rotated", "Projected"]
    colors3D = ['blue', 'green', 'red', 'orange']

    # Separate figure for Part C
    figC, axesC = plt.subplots(1, len(datasets3D), figsize=(20, 5), subplot_kw={'projection':'3d'})
    for ax, data, title, color in zip(axesC, datasets3D, titles3D, colors3D):
        ax.scatter(points3D[:,1], points3D[:,0], -points3D[:,2], c='black', label='Original')
        ax.scatter(data[:,1], data[:,0], -data[:,2], c=color, label=title)
        ax.set_title(title)
        ax.set_xlabel('Longitude')
        ax.set_ylabel('Latitude')
        ax.set_zlabel('Depth')
        ax.legend()
    plt.suptitle("Part C: 3D Earthquake Transformations")
    plt.show(block=False)
else:
    print("Skipping Part C (no data available)")

# ===============================
# FINAL BLOCK TO KEEP ALL WINDOWS OPEN
# ===============================
plt.show()
print("All parts completed. All figures should be open simultaneously.")