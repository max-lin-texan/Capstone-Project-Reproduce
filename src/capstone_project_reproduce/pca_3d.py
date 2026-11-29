"""Render patient scatter and smoothed voxel density in three PCA dimensions."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA


SCATTER_SIZE = 8
SCATTER_ALPHA = 0.72
DENSITY_GRID_SIZE = 180
DENSITY_SIGMA = 1.0
DENSITY_TRUNCATE = 5
DENSITY_PAD = 0.05


def density_core_faces(points, labels):
    low, high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(high - low, 1e-6)
    edges = [np.linspace(lo - DENSITY_PAD * width, hi + DENSITY_PAD * width,
                         DENSITY_GRID_SIZE + 1)
             for lo, hi, width in zip(low, high, span)]
    origins = np.array([axis[0] for axis in edges])
    steps = np.array([axis[1] - axis[0] for axis in edges])
    for cluster in np.unique(labels):
        counts, _ = np.histogramdd(points[labels == cluster], bins=edges)
        density = gaussian_filter(counts, sigma=DENSITY_SIGMA, truncate=DENSITY_TRUNCATE,
                                  mode="reflect")
        ranked = np.sort(density[density > 0])[::-1]
        threshold = ranked[np.searchsorted(np.cumsum(ranked), .60 * ranked.sum())]
        occupied = density >= threshold
        padded = np.pad(occupied, 1)
        faces = []
        for axis in range(3):
            other = [index for index in range(3) if index != axis]
            for direction in (-1, 1):
                slices = [slice(1, -1)] * 3
                slices[axis] = slice(None, -2) if direction == -1 else slice(2, None)
                boundary = np.argwhere(occupied & ~padded[tuple(slices)])
                corners = np.zeros((4, 3))
                corners[:, axis] = direction == 1
                corners[:, other] = [(0, 0), (0, 1), (1, 1), (1, 0)]
                faces.append(origins + (boundary[:, None, :] + corners) * steps)
        yield int(cluster), np.concatenate(faces)


def plot_density_cores(axis, points, labels, color):
    limits = []
    for cluster, faces in density_core_faces(points, labels):
        tint = color(cluster)
        opacity = .13 if cluster == -1 else .42
        axis.add_collection3d(Poly3DCollection(
            faces, facecolors=to_rgba(tint, opacity),
            edgecolors=to_rgba(tint, opacity * .28), linewidths=.18,
        ))
        limits.extend((faces.min(axis=(0, 1)), faces.max(axis=(0, 1))))
    axis.auto_scale_xyz(*np.asarray(limits).T)


def plot_pca_3d_panels(panels, color, title, scatter_path: Path, density_path: Path, *,
                       scatter_size=SCATTER_SIZE, scatter_alpha=SCATTER_ALPHA):
    prepared = []
    for name, values, labels in panels:
        if min(values.shape) < 3:
            raise ValueError(f"{name}: three principal components require three rows and features")
        pca = PCA(n_components=3, random_state=42)
        points = pca.fit_transform(values)
        prepared.append((name, points, pca.explained_variance_ratio_, labels))

    for density, path in ((False, scatter_path), (True, density_path)):
        figure = plt.figure(figsize=(9 * len(prepared), 8), layout="constrained")
        for index, (name, points, explained, labels) in enumerate(prepared, 1):
            axis = figure.add_subplot(1, len(prepared), index, projection="3d")
            unique = np.unique(labels)
            if density:
                plot_density_cores(axis, points, labels, color)
            else:
                for cluster in unique:
                    axis.scatter(*points[labels == cluster].T, s=scatter_size,
                                 alpha=scatter_alpha,
                                 color=color(int(cluster)), linewidths=0,
                                 depthshade=False, rasterized=True)
            for dimension, ratio in enumerate(explained, 1):
                getattr(axis, f"set_{'xyz'[dimension - 1]}label")(f"PC{dimension} ({ratio:.1%})", fontsize=13, labelpad=10)
            axis.set_title(name or f"First 3 PCs explain {explained.sum():.1%} of variance", fontsize=13)
            axis.tick_params(labelsize=11)
            axis.set_box_aspect((1, 1, .88), zoom=1.08)
            axis.legend(handles=[
                Line2D([], [], marker="o", linestyle="none", color=color(int(cluster)),
                       label="Noise" if cluster == -1 else f"Cluster {cluster}")
                for cluster in unique
            ], fontsize=10, loc="upper right")
            axis.view_init(elev=24, azim=-58)
        subtitle = "3D density cores (60% of each group’s smoothed density)" if density else "Patient scatter"
        figure.suptitle(f"{title}\n{subtitle}", fontsize=16)
        figure.savefig(path, dpi=200)
        plt.close(figure)
