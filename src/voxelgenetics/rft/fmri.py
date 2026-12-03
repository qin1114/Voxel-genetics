"""Cortical cluster-extent RFT correction for fsLR CIFTI statistical maps."""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm
from .surface import estimate_fwhm_surface, _grf_2d_ec_density


STRUCTURES = {'CIFTI_STRUCTURE_CORTEX_LEFT': 'L',
              'CIFTI_STRUCTURE_CORTEX_RIGHT': 'R'}


def _image(obj):
    return nib.load(str(obj)) if isinstance(obj, (str, Path)) else obj


def _brain_axis(img):
    axis = img.header.get_axis(1)
    if not isinstance(axis, nib.cifti2.BrainModelAxis):
        raise ValueError('Expected a CIFTI BrainModelAxis on axis 1.')
    return axis


def _mapping(axis):
    result = {}
    for name, slc, model in axis.iter_structures():
        if name in STRUCTURES:
            hemi = STRUCTURES[name]
            if hemi in result:
                raise ValueError('Repeated cortical brain model.')
            result[hemi] = (np.arange(len(axis))[slc], np.asarray(model.vertex, int), axis.nvertices[name])
    if set(result) != {'L', 'R'}:
        raise ValueError('Both cortical hemispheres are required.')
    return result


def load_gifti_surface(path):
    """Return coordinates and triangular faces from a GIFTI surface."""
    img = _image(path)
    return (np.asarray(img.get_arrays_from_intent('NIFTI_INTENT_POINTSET')[0].data, float),
            np.asarray(img.get_arrays_from_intent('NIFTI_INTENT_TRIANGLE')[0].data, int))


def build_fmri_mesh(surface_file, vertex_indices):
    """Build a masked surface mesh using CIFTI cortical vertex indices."""
    coords, faces = load_gifti_surface(surface_file)
    n = len(coords)
    mask = np.zeros(n, bool)
    mask[vertex_indices] = True
    e = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges = np.unique(np.sort(e, axis=1), axis=0)
    edges = edges[mask[edges].all(axis=1)]
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    adjacency = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    mf = faces[mask[faces].all(axis=1)]
    tri = coords[mf]
    areas = .5 * np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
    vertex_area = np.zeros(n)
    np.add.at(vertex_area, mf.ravel(), np.repeat(areas/3, 3))
    te = np.vstack((mf[:, [0, 1]], mf[:, [1, 2]], mf[:, [2, 0]]))
    ue, counts = np.unique(np.sort(te, axis=1), axis=0, return_counts=True)
    be = ue[counts == 1]
    return dict(coords=coords, faces=faces, mask=mask, edges=edges,
                edge_length=np.linalg.norm(coords[edges[:, 0]]-coords[edges[:, 1]], axis=1),
                adjacency=adjacency, vertex_area=vertex_area, area_mm2=float(areas.sum()),
                boundary_length_mm=float(np.linalg.norm(coords[be[:, 0]]-coords[be[:, 1]], axis=1).sum()),
                euler_char=len(np.unique(mf))-len(ue)+len(mf), n_vertices=n)


def prepare_fmri_meshes(reference_cifti, lh_surface, rh_surface):
    """Prepare reusable meshes and grayordinate mappings once for all SNPs."""
    axis = _brain_axis(_image(reference_cifti))
    mapping = _mapping(axis)
    meshes = {}
    for hemi, path in [('L', lh_surface), ('R', rh_surface)]:
        gray, vertices, n = mapping[hemi]
        mesh = build_fmri_mesh(path, vertices)
        if mesh['n_vertices'] != n:
            raise ValueError(f'{hemi}: surface and CIFTI vertex counts differ.')
        mesh.update(gray_indices=gray, vertex_indices=vertices)
        meshes[hemi] = mesh
    return meshes


def load_fmri_annot(atlas_file, map_index=0):
    """Load CIFTI atlas labels indexed by full cortical vertex ID."""
    img = _image(atlas_file)
    axis = _brain_axis(img)
    labels = img.header.get_axis(0)
    if not isinstance(labels, nib.cifti2.LabelAxis):
        raise ValueError('Expected a CIFTI label file.')
    names = {int(k): v[0] for k, v in labels.label[map_index].items()}
    names.setdefault(0, 'Unassigned')
    row = np.asarray(img.dataobj[map_index], int)
    result = {}
    for hemi, (gray, vertices, n) in _mapping(axis).items():
        out = np.zeros(n, int)
        out[vertices] = row[gray]
        if not set(np.unique(out)).issubset(names):
            raise ValueError('Undefined atlas label codes.')
        result[hemi] = (out, names)
    return result


def _read_map(data, axis, map_index, meshes):
    if isinstance(data, (str, Path)):
        if str(data).endswith('.npy'):
            data = np.load(data)
        else:
            img = _image(data)
            if _brain_axis(img) != axis:
                raise ValueError('Input CIFTI brain axis differs from reference.')
            data = np.asarray(img.dataobj[map_index])
    row = np.asarray(data, float).squeeze()
    cortical = np.sort(np.concatenate([m['gray_indices'] for m in meshes.values()]))
    if row.ndim != 1:
        raise ValueError('Supply a single 1D statistical map.')
    if len(row) == len(axis):
        return row
    if len(row) >= len(cortical) and np.array_equal(cortical, np.arange(len(cortical))) and len(axis) == len(cortical):
        return row[:len(axis)]  # cortex-only reference with full grayordinate input
    if len(row) == len(cortical):
        out = np.full(len(axis), np.nan)
        out[cortical] = row
        return out
    raise ValueError('Map length does not match reference grayordinates or cortex.')


def _surface_cluster_p(area, cdt_z, geometry, sidedness=2):
    en = sidedness * geometry['area_mm2'] * norm.sf(cdt_z)
    el = sidedness * np.dot(geometry['R'], _grf_2d_ec_density(cdt_z))
    if not np.isfinite(en) or not np.isfinite(el) or en <= 0 or el <= 0:
        raise ValueError('Invalid RFT search geometry.')
    log_unc = -el / en * area
    log_lambda = np.log(el) + log_unc
    p = -np.expm1(-np.exp(log_lambda))
    log_p = log_lambda if log_lambda < -30 else np.log(p)
    return float(p), float(np.exp(log_unc)), float(log_p)


def cluster_correct_fmri(stat_img, reference_cifti, lh_surface=None, rh_surface=None,
                         cdt_z=3.29, fwhm=None, alpha=5e-8, sign='abs',
                         atlas=None, min_voxel_count=30, output_prefix=None,
                         target_img=None, target_p_threshold=0.05,
                         target_type='p', meshes=None, map_index=0,
                         n_multiple_tests=1, return_all=False):
    """Correct cortical CIFTI clusters using combined LH/RH 2D RFT.

    stat_img, target_img: 1D arrays, NPY paths or CIFTI paths.
    reference_cifti: matching CIFTI brain model (prefer full dscalar).
    meshes: optional reusable result of prepare_fmri_meshes.
    atlas: CIFTI dlabel path or result of load_fmri_annot.
    target_type: 'p' (precomputed replication p-values, as in original
        rs-fMRI pipeline) or 'z' (two-sided, direction-concordant Z scores).
    min_voxel_count: minimum region overlap for annotation, not cluster size.
    output_prefix: saves corrected L/R GIFTI, CIFTI dscalar and concatenated
        full-surface clusterID.npy. Noncortical grayordinates are zero.
    return_all: include nonsignificant clusters in returned DataFrame.
    """
    if sign not in ('abs', 'pos', 'neg') or target_type not in ('p', 'z'):
        raise ValueError('Invalid sign or target_type.')
    if not (cdt_z > 0 and 0 < alpha <= 1 and 0 < target_p_threshold < 1 and n_multiple_tests >= 1):
        raise ValueError('Invalid thresholds or number of tests.')
    ref = _image(reference_cifti)
    axis = _brain_axis(ref)
    if meshes is None:
        meshes = prepare_fmri_meshes(ref, lh_surface, rh_surface)
    for hemi, (gray, vertices, n) in _mapping(axis).items():
        m = meshes[hemi]
        if m['n_vertices'] != n or not np.array_equal(gray, m['gray_indices']) or not np.array_equal(vertices, m['vertex_indices']):
            raise ValueError('Cached meshes do not match reference.')
    row = _read_map(stat_img, axis, map_index, meshes)
    target = None if target_img is None else _read_map(target_img, axis, map_index, meshes)
    if isinstance(atlas, (str, Path)):
        atlas = load_fmri_annot(atlas)
    maps = {}
    for hemi, m in meshes.items():
        x = np.full(m['n_vertices'], np.nan)
        x[m['vertex_indices']] = row[m['gray_indices']]
        maps[hemi] = x
    if fwhm is None:
        fwhm = np.nanmean([estimate_fwhm_surface(maps[h], meshes[h]) for h in ('L', 'R')])
    fwhm = float(fwhm)
    if not np.isfinite(fwhm) or fwhm <= 0:
        raise ValueError('FWHM must be finite and positive.')
    area = sum(m['area_mm2'] for m in meshes.values())
    boundary = sum(m['boundary_length_mm'] for m in meshes.values())
    chi = sum(m['euler_char'] for m in meshes.values())
    geometry = dict(R=np.array([chi, boundary/(2*fwhm), area/fwhm**2]), area_mm2=area)
    rows, corrected, ids = [], {}, {}
    cluster_id = 0
    for hemi in ('L', 'R'):
        m, x = meshes[hemi], maps[hemi]
        corrected[hemi] = np.zeros(len(x), np.float32)
        ids[hemi] = np.zeros(len(x), np.int32)
        v2g = np.full(len(x), -1, int)
        v2g[m['vertex_indices']] = m['gray_indices']
        clusters = []
        for s in ([1, -1] if sign == 'abs' else [1 if sign == 'pos' else -1]):
            v = np.flatnonzero(m['mask'] & np.isfinite(x) & (s*x > cdt_z))
            if not len(v):
                continue
            n, lab = connected_components(m['adjacency'][v][:, v], directed=False)
            for i in range(n):
                vv = v[lab == i]
                clusters.append((float(m['vertex_area'][vv].sum()), s, vv))
        clusters.sort(key=lambda c: c[0], reverse=True)
        for local_id, (extent, s, v) in enumerate(clusters, 1):
            cluster_id += 1
            p, unc, log_p = _surface_cluster_p(extent, cdt_z, geometry, 2 if sign == 'abs' else 1)
            log_final = min(0., log_p + np.log(n_multiple_tests))
            significant = log_final < np.log(alpha)
            if not significant and not return_all:
                continue
            peak = int(v[np.argmax(s*x[v])])
            px, py, pz = m['coords'][peak]
            record = dict(hemi=hemi, cluster=local_id, cluster_id=cluster_id, sign=s,
                          cluster_size=len(v), n_vertices=len(v), area_mm2=extent,
                          peak_vertex=peak, peak_stat=float(x[peak]), peak_x=px, peak_y=py, peak_z=pz,
                          cluster_p=p, p_surface_fwe=p, p_cluster_unc=unc, p_final=float(np.exp(log_final)),
                          neg_log10_p_final=-log_final/np.log(10), significant=significant, fwhm=fwhm)
            replicated = None
            if target is not None:
                t = target[v2g[v]]
                if target_type == 'p':
                    if np.any(np.isfinite(t) & ((t < 0) | (t > 1))):
                        raise ValueError('target_type=p requires p-values in [0, 1].')
                    replicated = np.isfinite(t) & (t < target_p_threshold)
                else:
                    replicated = np.isfinite(t) & (s*t > norm.isf(target_p_threshold/2))
                record['target_rate'] = float(replicated.mean())
            if atlas is not None:
                labels, names = atlas[hemi]
                if len(labels) != len(x):
                    raise ValueError('Atlas and surface sizes differ.')
                keys = labels[v]
                regions = {}
                for key, count in zip(*np.unique(keys, return_counts=True)):
                    if count >= min_voxel_count:
                        name = names[int(key)]
                        info = dict(region_name=name, voxel_rate=100*float(count)/len(v))
                        if replicated is not None:
                            info['target_rate'] = float(replicated[keys == key].mean())
                        regions[name] = info
                record['brain_regions'] = regions
            if significant:
                corrected[hemi][v] = x[v]
                ids[hemi][v] = cluster_id
            rows.append(record)
    columns = ['hemi','cluster','cluster_id','sign','cluster_size','n_vertices','area_mm2','peak_vertex','peak_stat','peak_x','peak_y','peak_z','cluster_p','p_surface_fwe','p_cluster_unc','p_final','neg_log10_p_final','significant','fwhm']
    if target is not None: columns.append('target_rate')
    if atlas is not None: columns.append('brain_regions')
    df = pd.DataFrame(rows, columns=columns).sort_values(['neg_log10_p_final','area_mm2'], ascending=False).reset_index(drop=True)
    if output_prefix is not None:
        prefix = str(output_prefix)
        Path(prefix).parent.mkdir(parents=True, exist_ok=True)
        out = np.zeros(len(axis), np.float32)
        for hemi in ('L', 'R'):
            m = meshes[hemi]
            out[m['gray_indices']] = corrected[hemi][m['vertex_indices']]
            arr = nib.gifti.GiftiDataArray(corrected[hemi], intent='NIFTI_INTENT_SHAPE')
            nib.save(nib.gifti.GiftiImage(darrays=[arr]), f'{prefix}_{hemi}.func.gii')
        header = nib.cifti2.Cifti2Header.from_axes((nib.cifti2.ScalarAxis(['corrected']), axis))
        img = nib.Cifti2Image(out[None, :], header=header)
        img.nifti_header.set_intent('ConnDenseScalar')
        nib.save(img, f'{prefix}.dscalar.nii')
        np.save(f'{prefix}_clusterID.npy', np.concatenate([ids['L'], ids['R']]))
    return df
