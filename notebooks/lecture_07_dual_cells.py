"""Rebuild the shape data: python notebooks/lecture_07_dual_cells.py (OpenFOAM v2606)."""
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def ring(count, phase=0):
    angle = np.arange(count)*2*np.pi/count + phase
    radius = 1 + 0.13*np.cos(3*angle + 0.4)
    return np.column_stack([radius*np.cos(angle), radius*np.sin(angle)])


def triangular_layer():
    rim = ring(7)
    xy = np.vstack([[0, 0], rim])
    points = np.vstack([np.column_stack([xy, np.full(len(xy), z)]) for z in [0, 0.2]])
    wedges = []
    for k in range(len(rim)):
        triangle = np.array([0, k+1, 1+(k+1)%len(rim)])
        wedges.append(np.r_[triangle, triangle+len(xy)])
    return points, wedges, 6


def tetrahedral_star():
    count = 6
    lower = np.column_stack([ring(count), np.full(count, -0.5)])
    upper = np.column_stack([ring(count, 0.46), np.full(count, 0.51)])
    points = np.vstack([[0, 0, 0], lower, upper, [0.09, 0, -1.3], [0, -0.12, 1.25]])
    cells = []
    for k in range(count):
        a, b = 1+k, 1+(k+1)%count
        c, d = a+count, b+count
        for triangle in [[a, b, 13], [a, c, b], [c, d, b], [c, 14, d]]:
            tet = [0, *triangle]
            if np.linalg.det(points[tet[1:]]) < 0:
                tet[2], tet[3] = tet[3], tet[2]
            cells.append(tet)
    return points, cells, 4


def foam_list(path):
    body = path.read_text().split('}', 1)[1]
    return re.search(r'\d+\s*\(\s*(.*?)\s*\)\s*//', body, re.S)[1]


def dual_cell(case, source):
    points, cells, kind = source()
    case.mkdir()
    system = case / 'system'
    system.mkdir()
    header = 'FoamFile { version 2.0; format ascii; class dictionary; object '
    (system/'controlDict').write_text(header+'controlDict; }\napplication polyDualMesh; startFrom startTime; startTime 0; stopAt endTime; endTime 1; deltaT 1; writeControl timeStep; writeInterval 1; writeFormat ascii; writePrecision 12;')
    for name in ['fvSchemes', 'fvSolution']:
        (system/name).write_text(header+name+'; }\n')
    with (system/'fvSchemes').open('a') as schemes:
        schemes.write('divSchemes {} gradSchemes {} laplacianSchemes {}')

    nodes = [f'{k} {x} {y} {z}' for k, (x, y, z) in enumerate(points, 1)]
    elements = [f'{k} {kind} 0 '+ ' '.join(str(v+1) for v in cell)
                for k, cell in enumerate(cells, 1)]
    msh = case/'input.msh'
    msh.write_text('\n'.join(['$MeshFormat','2.2 0 8','$EndMeshFormat','$Nodes',
                              str(len(nodes)),*nodes,'$EndNodes','$Elements',
                              str(len(cells)),*elements,'$EndElements','']))
    for command in [['gmshToFoam', str(msh)], ['polyDualMesh', '30', '-overwrite']]:
        subprocess.run([*command, '-case', str(case)], check=True, stdout=subprocess.DEVNULL)
    mesh = case/'constant/polyMesh'
    coords = np.array([list(map(float,row.split())) for row in re.findall(r'\(([^()]*)\)', foam_list(mesh/'points'))])
    faces = [list(map(int,row.split())) for row in re.findall(r'\(([^()]*)\)', foam_list(mesh/'faces'))]
    owners = np.fromstring(foam_list(mesh/'owner'), sep=' ', dtype=int)
    neighbours = np.fromstring(foam_list(mesh/'neighbour'), sep=' ', dtype=int)
    if kind == 6:
        # The interior face dual to the central extrusion edge joins exactly
        # the incident wedge centers. Their xy projections are triangle centroids.
        centers = points[np.asarray(cells)].mean(axis=1)
        for face in faces[:len(neighbours)]:
            if len(face) == len(centers):
                distances = np.linalg.norm(coords[face, None] - centers, axis=2)
                if np.all(distances.min(axis=0) < 1e-9):
                    return coords[face, :2].tolist()
        raise ValueError('Missing interior dual face through the triangle centroids.')
    # The interior vertex is surrounded by a dual cell with no boundary faces.
    interior, = (set(owners) | set(neighbours)) - set(owners[len(neighbours):])
    shell = [f for f, owner in zip(faces, owners) if owner == interior]
    shell += [f[::-1] for f, neighbour in zip(faces, neighbours) if neighbour == interior]
    ids = sorted({v for f in shell for v in f})
    return dict(vertices=coords[ids].tolist(), faces=[[ids.index(v) for v in f] for f in shell])


if __name__ == '__main__':
    with TemporaryDirectory() as work:
        data = dict(polygon=dual_cell(Path(work)/'tri', triangular_layer),
                    polyhedron=dual_cell(Path(work)/'tet', tetrahedral_star))
    Path(__file__).with_name('media').joinpath('fv-dual-cells.json').write_text(json.dumps(data, indent=1)+'\n')
