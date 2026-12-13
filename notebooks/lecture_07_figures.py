"""From the repository root: python notebooks/lecture_07_figures.py [output_dir]."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figure_style import WIDTH_MM, figure_style
from figure_utils import save_theme_variants


def control_volumes():
    plt.rcParams.update(figure_style())
    width = WIDTH_MM["double"] / 25.4
    fig, ax = plt.subplots(figsize=(width, 0.47 * width))
    ink = plt.rcParams["text.color"]
    # Two parallelograms sharing the vertical face from (0,0) to (0,2).
    centers = [(-1.3, 0.55), (1.45, 1.12)]
    for x, y in centers:
        offset = np.array([2*x, 2*(y-1)])
        face = np.array([[0, 0], [0, 2]])
        polygon = np.vstack([face, face[::-1] + offset, face[0]])
        ax.plot(*polygon.T, color=ink)
    ax.plot(*np.array(centers).T, '--', color=ink, linewidth=1)
    ax.plot([0, 0], [0, 2], color='C0', linewidth=2.5)
    for (x, y), name, label in zip(centers, ['P', 'N'], [17, 42]):
        ax.plot(x, y, 'o', color=ink)
        ax.text(x, y-0.18, rf'${name}\ (\mathbf{{x}}_{name})$', va='top', ha='center')
        ax.text(x, y+0.46, rf'Cell {label} ($V_{name}$)', ha='center')
    ax.plot(0, 1, 's', color='C0')
    ax.text(-0.1, 1.13, r'$\mathbf{x}_f$', ha='right')
    ax.annotate('', (0.95, 1), (0, 1), arrowprops=dict(arrowstyle='->', color='C1', lw=1.6))
    ax.text(0.55, 1.15, r'$\mathbf{S}_f$')
    ax.text(0.12, 1.75, r'$f$')
    ax.set(xlim=(-2.85, 3.15), ylim=(-1.1, 2.45), aspect='equal')
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return fig


def panels(rows, cols, ratio):
    plt.rcParams.update(figure_style())
    width = WIDTH_MM['double'] / 25.4
    fig, axes = plt.subplots(rows, cols, figsize=(width, width * ratio), squeeze=False)
    for ax in axes.flat:
        ax.set_aspect('equal')
        ax.axis('off')
    return fig, axes


def outline(ax, points, **style):
    loop = np.vstack([points, points[0]])
    ax.plot(*loop.T, **style)


def shapes():
    fig, axes = panels(2, 3, 0.55)
    dual = json.loads(Path(__file__).with_name('media').joinpath('fv-dual-cells.json').read_text())
    for ax, n, label in zip(axes[0], [3, 4, 6], ['Triangle', 'Quadrilateral', 'Dual polygon']):
        theta = 2*np.pi*np.arange(n)/n + (np.pi/4 if n == 4 else np.pi/2)
        points = dual['polygon'] if n == 6 else np.column_stack((np.cos(theta), np.sin(theta)))
        outline(ax, points, color='C0')
        ax.set_title(label)
    # Oblique projection. Face winding is outward; hidden edges are dashed.
    for ax, n, label in zip(axes[1], [3, 4, 6], ['Tetrahedron', 'Hexahedron', 'Dual polyhedron']):
        theta = 2*np.pi*np.arange(n)/n + np.pi/4
        base = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))
        if n == 3:
            vertices = np.vstack([base, [0, 0, 1.65]])
            sides = [[k, (k+1)%n, n] for k in range(n)]
        elif n == 4:
            vertices = np.vstack([base, base + [0, 0, 1.4]])
            sides = [[k, (k+1)%n, (k+1)%n+n, k+n] for k in range(n)]
            sides.append(list(range(n, 2*n)))
        if n == 6:
            vertices = np.array(dual['polyhedron']['vertices'])
            faces = dual['polyhedron']['faces']
        else:
            faces = [list(reversed(range(n))), *sides]
        projection = np.array([[1, 0], [0.46, 0.44], [0, 1]])
        view = np.cross(*projection.T)
        edges = {}
        for face in faces:
            a, b, c = vertices[face[:3]]
            visible = np.dot(np.cross(b-a, c-a), view) > 0
            for k, end in zip(face, np.roll(face, -1)):
                key = tuple(sorted([k, end]))
                edges[key] = edges.get(key, False) or visible
        for edge, visible in edges.items():
            ax.plot(*(vertices[list(edge)] @ projection).T, color="C0",
                    linestyle='-' if visible else '--', linewidth=1.5 if visible else 0.8)
        ax.set_title(label)
    fig.subplots_adjust(hspace=0.58, top=0.90, bottom=0.03)
    return fig


def face_geometry(skewed):
    fig, axes = panels(1, 1, 0.53)
    ax = axes[0, 0]
    ink = plt.rcParams['text.color']
    face = np.array([[0, -0.85], [0, 0.85]])
    # Translating the common edge gives parallelograms with exact centroids.
    centers = np.array([[-1.3, -0.47], [1.3, -0.47 if skewed else 0.47]])
    for (x, y), name in zip(centers, ['P', 'N']):
        outline(ax, np.vstack([face, face[::-1] + [2*x, 2*y]]), color=ink, linewidth=1)
        ax.plot(x, y, 'o', color=ink)
        ax.text(x, y-0.09, f'\u0024{name}\u0024', ha='center', va='top')
    ax.plot(*face.T, color='C0', linewidth=2)
    ax.plot(*centers.T, '--', color=ink, linewidth=1.1)
    ax.plot(0, 0, 's', color='C0')
    ax.annotate('', (1, 0), (0, 0), arrowprops=dict(arrowstyle='->', color='C1', lw=1.7))
    ax.text(1.02, -0.05, r'$\mathbf n_f$', va='center')
    if skewed:
        y = centers[0, 1]
        ax.plot(0, y, 'o', markerfacecolor=ax.get_facecolor(), markeredgecolor=ink)
        ax.text(-0.09, y-0.10, r'$\mathbf x_*$', ha='right', va='top')
        ax.text(-0.09, 0.06, r'$\mathbf x_f$', ha='right')
        ax.annotate('', (0, 0), (0, y), arrowprops=dict(arrowstyle='->', color='C3', lw=2))
        ax.text(0.13, y/2, r'$\mathbf x_f-\mathbf x_*$', va='center')
    else:
        angle = np.arctan2(centers[1, 1], centers[1, 0])
        arc = np.linspace(0, angle, 40)
        ax.plot(0.54*np.cos(arc), 0.54*np.sin(arc), color=ink, linewidth=1)
        ax.text(0.63, 0.07, r'$\theta$', va='bottom')
        ax.text(0.79, 0.40, r'$\hat{\mathbf d}$', ha='center')
        ax.text(-0.10, 0.09, r'$\mathbf x_*=\mathbf x_f$', ha='right')
    ax.set_xlim(-2.78, 2.78)
    ax.margins(y=0.07)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.99, bottom=0.01)
    return fig


def arrangements():
    fig, axes = panels(1, 2, 0.46)
    angles = np.arange(6)*np.pi/3
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    ring[0] += [0.15, 0.06]
    center = np.array([0.12, -0.07])
    triangles = [np.array([center, a, b]) for a, b in zip(ring, np.roll(ring, -1, axis=0))]
    dual = []
    for tri in triangles:
        dual.extend([(tri[0]+tri[1])/2, tri.mean(axis=0)])
    for ax, label, volume, point in zip(axes.flat, ['Cell-centered', 'Vertex-centered'],
                                        [triangles[1], dual], [triangles[1].mean(axis=0), center]):
        for tri in triangles:
            outline(ax, tri, color=plt.rcParams['text.color'], linewidth=0.9)
        ax.fill(*np.asarray(volume).T, color='C0', alpha=0.23)
        outline(ax, volume, color='C0', linewidth=2)
        ax.plot(*point, 'o', color='C1')
        ax.set_title(label)
    return fig


def hybrid_mesh():
    from matplotlib.tri import Triangulation
    from matplotlib.path import Path as PlotPath

    fig, axes = panels(1, 1, 0.41)
    ax = axes[0, 0]
    ink = plt.rcParams['text.color']
    theta = np.linspace(0, 2*np.pi, 4097)
    # Smooth convex airfoil section and parallel near-wall layers.
    x = -np.cos(theta)
    y = 0.17*np.sin(theta)*(1-0.45*x)
    dx = np.sin(theta)
    dy = 0.17*(np.cos(theta)*(1-0.45*x)-0.45*np.sin(theta)*dx)
    normal = np.column_stack([dy, -dx])/np.hypot(dx, dy)[:, None]
    # The parametrization is clockwise, so the left normal points outward.
    wall = np.column_stack([x, y])
    layers = [wall - distance*normal for distance in [0, 0.012, 0.031, 0.060, 0.105]]
    outer = layers[-1]
    # Match the wall-layer interface edge length to the first row of triangles.
    spacing = 0.058

    patch_threshold = 0.26

    def refinement_intensity(midpoint):
        shock = np.exp(-((midpoint[:, 0] - 0.16)/0.19)**2) * (midpoint[:, 1] > 0)
        x_mid, y_mid = midpoint.T
        downstream = np.maximum(x_mid - 1.0, 0)
        wake_width = 0.06 + 0.28*downstream
        wake = np.exp(-(y_mid/wake_width)**4 - (np.maximum(1.0-x_mid, 0)/0.12)**2)
        return np.maximum(shock, wake)

    def sample_contour(contour, step, stagger=0, patch_only=False):
        intensity = refinement_intensity((contour[1:] + contour[:-1])/2)
        lengths = np.linalg.norm(np.diff(contour, axis=0), axis=1)
        metric = np.r_[0, np.cumsum(lengths * (1 + 1.6*intensity))]
        count = round(metric[-1]/step)
        stations = (np.arange(count) + stagger)*metric[-1]/count
        if patch_only:
            stations = stations[np.interp(stations, metric[1:], intensity) > patch_threshold]
        return np.interp(stations, metric, theta)

    angles = sample_contour(outer, spacing)
    layers = [np.column_stack([np.interp(angles, theta, coordinate) for coordinate in layer.T])
              for layer in layers]
    wall, outer = layers[0], layers[-1]
    rings = [outer]
    distance = 0.0
    step = spacing
    row = 0
    while distance < 1.0:
        height = step*np.sqrt(3)/2
        for fraction in (0.5, 1.0):
            contour = np.column_stack([x, y]) - (0.105 + distance + fraction*height)*normal
            angles = sample_contour(contour, step, (row % 2)*0.5 if fraction == 1 else 0.25,
                                    patch_only=(fraction == 0.5))
            rings.append(np.column_stack([np.interp(angles, theta, col) for col in contour.T]))
        distance += height
        row += 1
        step *= 1.15
    points = np.vstack(rings)
    triangles = Triangulation(*points.T).triangles
    triangles = triangles[~PlotPath(outer).contains_points(points[triangles].mean(axis=1))]
    from matplotlib.collections import PolyCollection
    cells = points[triangles]
    refined = refinement_intensity(cells.mean(axis=1)) > patch_threshold
    ax.add_collection(PolyCollection(cells[refined], facecolors="C1", alpha=0.48,
                                     edgecolors="none"))
    ax.triplot(*points.T, triangles, color=ink, linewidth=0.52)
    for layer in layers[1:]:
        outline(ax, layer, color='C0', linewidth=0.85)
    for a, b in zip(wall, outer):
        ax.plot(*np.array([a, b]).T, color='C0', linewidth=0.65)
    outline(ax, wall, color=ink, linewidth=1.6)
    ax.set(xlim=(-1.44, 1.88), ylim=(-0.54, 0.54))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path, nargs='?', default=Path(__file__).with_name('media'))
    args = parser.parse_args()
    for name, draw in [('control-volumes', control_volumes), ('shapes', shapes),
                       ('arrangements', arrangements), ('hybrid', hybrid_mesh),
                       ('non-orthogonality', lambda: face_geometry(False)),
                       ('skewness', lambda: face_geometry(True))]:
        save_theme_variants(draw, args.output_dir / f'fv-{name}.svg', transparent=False)
