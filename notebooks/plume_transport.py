"""Triangular and polygonal meshes for plume transport."""
import numpy as np
from matplotlib.tri import Triangulation


def square_mesh(kind, resolution=32):
    """Return counterclockwise cells of similar mean area on the unit square."""
    n = round(resolution/np.sqrt(2)) if kind == "Triangles" else resolution
    x, y = np.meshgrid(np.linspace(0, 1, n+1), np.linspace(0, 1, n+1))
    rng = np.random.default_rng(7)
    if kind == "Triangles":
        for coord in (x, y):
            coord[1:-1, 1:-1] += rng.uniform(-0.25, 0.25, (n-1, n-1))/n
        points = np.column_stack((x.ravel(), y.ravel()))
        return points, list(Triangulation(*points.T).triangles)
    if kind == "Cartesian":
        points = np.column_stack((x.ravel(), y.ravel()))
        ids = np.arange(len(points)).reshape(x.shape)
        cells = np.stack((ids[:-1,:-1], ids[:-1,1:], ids[1:,1:], ids[1:,:-1]), axis=-1)
        return points, list(cells.reshape(-1, 4))
    if kind != "Polygons":
        raise ValueError(f"Unknown mesh: {kind}")
    # Clip each site's Voronoi region to the square by perpendicular bisectors.
    sites = np.column_stack((x[:-1,:-1].ravel(), y[:-1,:-1].ravel()))
    sites += (0.5+rng.uniform(-0.32, 0.32, sites.shape))/n
    corners = np.array([[0.,0.], [1.,0.], [1.,1.], [0.,1.]])
    lookup, cells = {}, []
    for site in sites:
        polygon = corners.copy()
        for other in sites[np.argsort(np.linalg.norm(sites-site, axis=1))[1:]]:
            direction = other-site
            if np.linalg.norm(direction) > 2*np.max(np.linalg.norm(polygon-site, axis=1)):
                break
            distances = (polygon-(site+other)/2) @ direction
            clipped = []
            for a, b, da, db in zip(polygon, np.roll(polygon,-1,axis=0),
                                    distances, np.roll(distances,-1)):
                if da <= 0:
                    clipped.append(a)
                if (da < 0 < db) or (db < 0 < da):
                    clipped.append(a+(b-a)*da/(da-db))
            polygon = np.asarray(clipped)
        cells.append(np.array([lookup.setdefault(tuple(np.round(v, 12)), len(lookup))
                               for v in polygon]))
    return np.array(list(lookup)), cells


def geometry(kind, resolution, cell_volume, face_vector):
    points, cells = square_mesh(kind, resolution)
    # Triangle fans let the student's triangle-area routine handle every polygon.
    starts = np.concatenate(cells)
    ends = np.concatenate([np.roll(cell, -1) for cell in cells])
    labels = np.repeat(np.arange(len(cells)), [len(c) for c in cells])
    origins = np.array([points[c].mean(axis=0) for c in cells])
    fans = np.stack((origins[labels], points[starts], points[ends]), axis=1)
    weights = cell_volume(fans)
    if np.any(weights <= 0):
        raise ValueError("Fan triangle volumes must be positive.")
    volume = np.bincount(labels, weights=weights)
    centers = np.column_stack([np.bincount(labels, weights=weights*coord)/volume
                               for coord in fans.mean(axis=1).T])
    edges = np.column_stack((starts, ends))
    _, first, inverse, counts = np.unique(np.sort(edges, axis=1), axis=0,
                                          return_index=True, return_inverse=True,
                                          return_counts=True)
    order = np.argsort(inverse, kind="stable")
    last = order[np.cumsum(counts)-1]
    owner = labels[first]
    interior = counts == 2
    neighbour = labels[last[interior]]
    boundary = ~interior
    a, b = points[edges[first]].transpose(1, 0, 2)
    area_vector = face_vector(a, b)
    area = np.linalg.norm(area_vector, axis=1)
    normal = area_vector / area[:, None]
    face = (a+b)/2
    p = owner[interior]
    d = centers[neighbour]-centers[p]
    weight = np.sum((face[interior]-centers[p])*normal[interior], axis=1)/np.sum(d*normal[interior],axis=1)
    return dict(points=points,cells=cells,centers=centers,volume=volume,fans=fans,labels=labels,
                weights=weights,owner=owner,neighbour=neighbour,p=p,area_vector=area_vector,
                interior=interior,weight=weight,spacing=np.linalg.norm(d,axis=1).mean(),
                boundary_centers=face[boundary])

RESOLUTION = 32
ANGLES = (0, 22.5, 45)
SCHEMES = ("upwind", "blend", "linear")

START = np.array([0.38, 0.38])
SIGMA = 0.065
END = 0.20
DT = 0.001


def plume(points, center):
    return np.exp(-np.sum((points-center)**2, axis=-1)/(2*SIGMA**2))


def cell_averages(mesh, center):
    """Integrate over triangle fans by Gauss quadrature on a mapped square."""
    a, b, c = mesh["fans"].transpose(1, 0, 2)
    x, w = np.polynomial.legendre.leggauss(6)
    x, w = (x+1)/2, w/2
    avg = np.zeros(len(a))
    for r, wr in zip(x, w):
        for s, ws in zip(x, w):
            points = a+r*(b-a)+(1-r)*s*(c-a)
            avg += 2*wr*ws*(1-r)*plume(points, center)
    return np.bincount(mesh["labels"], weights=avg*mesh["weights"])/mesh["volume"]


def advance(field, rhs):
    """Third-order SSP Runge--Kutta with stage-consistent boundary data."""
    low, high = field.min(), field.max()
    for step in range(round(END/DT)):
        t = step*DT
        a = field + DT*rhs(field, t)
        b = .75*field + .25*(a + DT*rhs(a, t+DT))
        field = field/3 + 2/3*(b + DT*rhs(b, t+DT/2))
        low, high = min(low, field.min()), max(high, field.max())
    return field, low, high


def run(mesh, angle, scheme, flux):
    velocity = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    end_center = START + END*velocity
    owner, nbr, interior = mesh["owner"], mesh["neighbour"], mesh["interior"]
    p, w, volume = mesh["p"], mesh["weight"], mesh["volume"]
    flow = mesh["area_vector"] @ velocity
    centers = mesh["centers"]
    boundary = ~interior

    def rhs(field, t):
        outward = np.empty_like(flow)
        outward[interior] = flux(flow[interior], field[p], field[nbr], w, scheme)
        exterior = plume(mesh["boundary_centers"], START+t*velocity)
        outward[boundary] = flow[boundary]*np.where(flow[boundary]<0, exterior, field[owner[boundary]])
        net = np.bincount(owner, weights=outward, minlength=len(field))
        net -= np.bincount(nbr, weights=outward[interior], minlength=len(field))
        return -net/volume

    final, low, high = advance(cell_averages(mesh, START), rhs)
    target = cell_averages(mesh, end_center)
    count, spacing = len(volume), mesh["spacing"]
    normal = np.array([-velocity[1], velocity[0]])
    cross = (centers-end_center) @ normal

    def variance(values):
        mass = volume*values
        mean = np.average(cross, weights=mass)
        return np.average((cross-mean)**2, weights=mass)

    return dict(elements=count, values=len(final), spacing=spacing, h_area=count**-0.5,
                spread=variance(final)-variance(target),
                error=np.sum(volume*abs(final-target))/np.sum(volume*target),
                low=low, high=high, final_min=final.min(), final_max=final.max(),
                field=final, centers=centers, target=target)


def plot_run(result, mesh, angle, scheme):
    """Show the final discrete field and analytic contours in an interactive window."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import TwoSlopeNorm

    fig, ax = plt.subplots(layout="constrained")
    field = result["field"]
    norm = TwoSlopeNorm(vmin=min(-0.35, field.min()), vcenter=0, vmax=max(1.05, field.max()))
    artist = PolyCollection([mesh["points"][c] for c in mesh["cells"]],
                            array=field, cmap="RdBu_r", norm=norm)
    ax.add_collection(artist)
    direction = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
    end = START + END*direction
    radius = SIGMA*np.sqrt(2*np.log(5))
    for center, color, style, label in [(START, "C0", ":", "Exact initial"),
                                         (end, "black", "--", "Exact final")]:
        ax.add_patch(plt.Circle(center, radius, fill=False, edgecolor=color, linestyle=style))
        ax.plot([], [], color=color, linestyle=style, label=label)
    if field.min() < 0.2 < field.max():
        ax.tricontour(*result["centers"].T, field, levels=[0.2], colors=["black"])
        ax.plot([], [], color="black", label="Numerical final")
    normal = np.array([-direction[1], direction[0]])
    ax.annotate("crosswind", xy=end+.18*normal, xytext=end+.31*normal,
                ha="center", arrowprops=dict(arrowstyle="<-"))
    ax.legend(loc="upper right", fontsize="small", title="Contours at φ = 0.20")
    ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xlabel="x/L", ylabel="y/L",
           title=f"{scheme}, {angle:g}°, tU/L = {END:.2f}")
    fig.colorbar(artist, ax=ax, label="φ")
    plt.show()
