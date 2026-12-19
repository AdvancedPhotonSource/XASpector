"""Render a cluster in the figures' style (palette.RENDER_STYLE, element colours by role) with Pretty Crystal, run with
its Python (Pretty Crystal commit f00d21d): the cluster is placed in an empty cubic box, bonds and polyhedra are found on the real
elements, only the absorber's polyhedron is kept, and cation-cation sticks are dropped (P counts as a ligand, so a P2
pair keeps its bond). Each job: id, positions (A, absorber at the origin, turned so the reader looks down +z with +y
up), species, absorber (index), colors (element -> hex; palette.element_colors), optional polyhedra ('all' keeps
every cation's), cages ([[centre index, [vertex indices]], ...]: polyhedra the bond table does not give), shell (indices
bonded to the absorber whatever the cut-off table says), others (a colour for the absorber's element at its other
sites, so the absorber alone carries full indigo) and style overrides.
Writes <id>.png and <id>.json: image size, the affine map from cluster coordinates to pixels fitted on the projected
atom centres, px_per_A and the absorber's pixel position, so a figure can place rings and labels on the render.
Usage: cd <pretty-crystal> && uv run --offline python <this> jobs.json out_dir"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pymatgen.core import Lattice, Structure
from scipy.spatial import ConvexHull
from pretty_crystal.figures import _merge_settings, _renderer
from pretty_crystal.structures.scene_builder import build_scene_response

sys.path.insert(0, str(Path(__file__).resolve().parent))
from palette import RENDER_STYLE  # noqa: E402

LIGANDS = {'H', 'N', 'O', 'F', 'P', 'S', 'Cl', 'Se', 'Br', 'I'}
STAND_IN = 'Og'                                  # an element no structure here holds


def render(job, out):
    box = float(job.get('box', 40.0))
    pos = np.asarray(job['positions'], float)
    s = Structure(Lattice.cubic(box), job['species'], pos + box / 2, coords_are_cartesian=True)
    scene = dict(build_scene_response(s, bond_algorithm=job.get('bond_algorithm', 'cut-off-dict')))
    ab = int(job['absorber'])
    atoms = scene['atoms']
    centre = [i for i, a in enumerate(atoms) if a['siteIndex'] == ab and not a['isPeriodicImage']]
    keep_all = job.get('polyhedra') == 'all'        # 'all' keeps every cation's polyhedron, else the absorber's
    scene['polyhedra'] = [p for p in scene.get('polyhedra', []) if keep_all or p['centerAtomIndex'] in centre]
    home = {a['siteIndex']: i for i, a in enumerate(atoms) if not a['isPeriodicImage']}
    for c, verts in job.get('cages', []):           # a polyhedron the bond table does not give (an off-centre site's
        hull = [home[c]] + [home[v] for v in verts]  # cage): its faces from the convex hull, wound outward
        xyz_ = np.array([atoms[i]['position'] for i in hull[1:]])
        faces = []
        for f in ConvexHull(xyz_).simplices:
            n = np.cross(xyz_[f[1]] - xyz_[f[0]], xyz_[f[2]] - xyz_[f[0]])
            f = f if n @ (xyz_[f].mean(0) - xyz_.mean(0)) > 0 else f[::-1]
            faces.append([int(k) + 1 for k in f])
        scene['polyhedra'] = [p for p in scene['polyhedra'] if p['centerAtomIndex'] != home[c]]
        scene['polyhedra'].append({'centerAtomIndex': home[c], 'hullAtomIndices': hull, 'faces': faces,
                                   'visibilityDependencies': [], 'visibilityDependencyGroups': []})
    cation = [a['element'] not in LIGANDS for a in atoms]
    scene['bonds'] = [b for b in scene.get('bonds', []) if not (cation[b['startAtomIndex']] and cation[b['endAtomIndex']])]
    have = {frozenset((b['startAtomIndex'], b['endAtomIndex'])) for b in scene['bonds']}
    for j in job.get('shell', []):               # the absorber bonded to its whole first shell, whatever the cut-off
        if frozenset((home[ab], home[j])) not in have:  # table says
            scene['bonds'].append({'startAtomIndex': home[ab], 'endAtomIndex': home[j], 'visibilityDependencies': [],
                                   'visibilityDependencyGroups': []})
    style = json.loads(json.dumps(RENDER_STYLE))
    style['style']['elementColors'] = dict(job['colors'])
    if job.get('others'):                        # the absorber's element at other sites, in its own colour: bonds and
        ab_el = atoms[centre[0]]['element']      # polyhedra are already found on the real element, so a stand-in
        for i, a in enumerate(atoms):            # element now changes only the colour (radii are uniform)
            if a['element'] == ab_el and i not in centre:
                a['element'] = STAND_IN
        style['style']['elementColors'][STAND_IN] = job['others']
    for section, values in job.get('style', {}).items():
        style.setdefault(section, {}).update(values)
    style['orientation'] = {'direct': [0, 0, 1], 'primary': 'outward', 'reciprocal': [0, 1, 0], 'secondary': 'upward',
                            'rollDegrees': 0}
    settings = _merge_settings(style, material_preset=None, width=job.get('width', 2000), height=job.get('height', 2000),
                               image_format='png', background='transparent')
    for attempt in range(3):                     # the browser can return an empty frame
        r = _renderer().render_training_sample(scene, file_name=f"{job['id']}.cif", settings=settings, outputs=())
        img = Image.open(io.BytesIO(r.rgb.data))
        if np.asarray(img.convert('RGBA'))[..., 3].any():
            break
    else:
        raise SystemExit(f"{job['id']}: the renderer returned an empty image three times")
    xyz, uv = [], []
    for a in r.annotations['atoms']:
        if a.get('imageOffset') in (None, [0, 0, 0]) and a.get('xy') is not None:
            xyz.append(pos[int(a['siteIndex'])])
            uv.append(a['xy'])
    xyz, uv = np.array(xyz), np.array(uv, float)
    design = np.c_[xyz, np.ones(len(xyz))]
    coef, *_ = np.linalg.lstsq(design, uv, rcond=None)
    al = np.asarray(img.convert('RGBA'))[..., 3]
    ys, xs = np.nonzero(al > 8)
    pad = 30
    x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x1, y1 = min(xs.max() + pad, img.width), min(ys.max() + pad, img.height)
    img.crop((x0, y0, x1, y1)).save(out / f"{job['id']}.png")
    coef[3] -= (x0, y0)
    meta = {'id': job['id'], 'size_px': [int(x1 - x0), int(y1 - y0)], 'affine': coef.T.tolist(),
            'px_per_A': float(np.linalg.norm(coef[:2, 0])), 'fit_max_residual_px': float(np.abs(design @ coef - (uv - (x0, y0))).max()),
            'absorber_px': (np.r_[0.0, 0.0, 0.0, 1.0] @ coef).tolist(), 'n_atoms': len(xyz),
            'n_polyhedra': len(scene['polyhedra']), 'n_bonds': len(scene['bonds'])}
    (out / f"{job['id']}.json").write_text(json.dumps(meta, indent=1))
    return meta


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    warm = out / '_warmup'                       # the browser's first frame can come back empty
    warm.mkdir(exist_ok=True)
    render({**jobs[0], 'id': 'warmup'}, warm)
    for f in warm.iterdir():
        f.unlink()
    warm.rmdir()
    for job in jobs:
        meta = render(job, out)
        print(f"{job['id']}: {meta['n_atoms']} atoms, {meta['n_bonds']} bonds, {meta['n_polyhedra']} polyhedra, "
              f"{meta['px_per_A']:.1f} px/A, fit {meta['fit_max_residual_px']:.2f} px")


if __name__ == '__main__':
    main()
