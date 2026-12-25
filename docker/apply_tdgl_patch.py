"""Explicit, hash-checked local pyTDGL 0.9.0 normalization repair."""
import hashlib
import json
from pathlib import Path
import tdgl

ORIGINAL = {
    "device/device.py": "c0e779a243b70764c33495be182c424de851de406d8664c5a2033395951a206c",
    "solver/solver.py": "2c743995aa8ad5243a153d2add2eb71434a3d9787b65a28229dd22a1723f3053",
    "finite_volume/mesh.py": "645ba8c23b921d610c6031f95a746cc2284c1ca7d279b5a3159ceb8178c51c31",
}
LS = '''        if vector:
            # Edge data are directional projections q_e = n_e dot q_site.
            # Solve each site's two-component least-squares normal equations.
            vertices = xp.concatenate([edges[:, 0], edges[:, 1]])
            nx, ny = normalized_directions.T
            def total(values):
                return xp.bincount(vertices, weights=xp.concatenate([values, values]))
            xx, xy, yy = total(nx * nx), total(nx * ny), total(ny * ny)
            bx, by = total(quantity_on_edge * nx), total(quantity_on_edge * ny)
            determinant = xx * yy - xy * xy
            if xp.any(determinant <= 0):
                raise ValueError("Incident edge directions must span two dimensions")
            return xp.stack([(yy * bx - xy * by) / determinant,
                             (xx * by - xy * bx) / determinant], axis=1)
'''

def patched_text(name, source):
    if name == "device/device.py":
        return source.replace("K0 = 4 * self.coherence_length", "K0 = self.coherence_length").replace("K_0=4", "K_0=")
    if name == "solver/solver.py":
        return source.replace("J_scale = 4 * ((ureg(current_units)", "J_scale = ((ureg(current_units)")
    start = source.index("        if vector:\n            flux_x = quantity_on_edge")
    end = source.index("\n    def smooth", start)
    scalar = '''        vertices = xp.concatenate([edges[:, 0], edges[:, 1]])
        values = xp.concatenate([quantity_on_edge, quantity_on_edge])
        # Retain the legacy scalar path; vorticity is outside this repair.
        return xp.bincount(vertices, weights=values) / xp.bincount(vertices) / 2
'''
    return source[:start] + LS + scalar + source[end:]

def main():
    root = Path(tdgl.__file__).parent
    changes = []
    for name, digest in ORIGINAL.items():
        path = root / name
        original_path = path.with_suffix(".py.original")
        original = original_path.read_bytes() if original_path.exists() else path.read_bytes()
        if hashlib.sha256(original).hexdigest() != digest:
            raise RuntimeError(f"Unsupported upstream source: {name}")
        replacement = patched_text(name, original.decode()).encode()
        if path.read_bytes() not in (original, replacement):
            raise RuntimeError(f"Unexpected local changes: {name}")
        changes.append((path, original_path, original, replacement))
    manifest = {}
    for path, backup, original, replacement in changes:
        if not backup.exists():
            backup.write_bytes(original)
        path.write_bytes(replacement)
        manifest[str(path.relative_to(root))] = dict(before=hashlib.sha256(original).hexdigest(), after=hashlib.sha256(replacement).hexdigest())
    print(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
