"""Local orientation constraint for the female controller's thin triangles."""

import numpy as np


def local_guard(fallback):
    def fold_guard(s, base, body, max_iterations=30, max_rings=4):
        # Relaxing a large displacement toward the original surface can leave
        # a bulge when several slimming controls are active. Try moving only
        # the three corners along the gradient of signed projected area.
        faces = s['faces']
        ref = np.cross(base[faces[:, 1]] - base[faces[:, 0]],
                       base[faces[:, 2]] - base[faces[:, 0]])
        rest = np.einsum('ij,ij->i', ref, ref)
        result = body
        for iteration in range(8):
            ab = result[faces[:, 1]] - result[faces[:, 0]]
            ac = result[faces[:, 2]] - result[faces[:, 0]]
            area = np.einsum('ij,ij->i', ref, np.cross(ab, ac))
            bad = np.flatnonzero(area < .02 * rest)
            if iteration == 0:
                report = dict(flipped_faces=int((area <= 0).sum()), moved_vertices=0, max_shift_mm=0.)
            if not len(bad):
                if result is not body:
                    shift = np.linalg.norm(result - body, axis=1)
                    report.update(moved_vertices=int((shift > 1e-7).sum()),
                                  max_shift_mm=float(shift.max() * 1000))
                s['fold_report'] = report
                return result
            if result is body:
                result = body.copy()
            db = np.cross(ac[bad], ref[bad])
            dc = np.cross(ref[bad], ab[bad])
            gradient = np.stack((-db - dc, db, dc), axis=1)
            norm = np.einsum('ijk,ijk->i', gradient, gradient)
            if np.any(norm == 0):
                break
            step = (.05 * rest[bad] - area[bad]) / norm
            np.add.at(result, faces[bad], gradient * step[:, None, None])
        return fallback(s, base, body, max_iterations=max_iterations, max_rings=max_rings)

    return fold_guard
