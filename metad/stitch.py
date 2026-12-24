"""Join adjacent metadynamics windows using 3D marginals, then zero the retained G6 mean at the far endpoint."""
import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from inputs import KB
#六维自由能拼接

@dataclass
class Window:
    name: str
    config: dict
    options: dict
    results: dict
    offset: float
    legacy: bool
    grid: np.ndarray
    occupied: np.ndarray
    kept: np.ndarray
    axes: list
    fz: np.ndarray
    shift: float = 0.

    @property
    def z(self):
        return self.axes[2]

    @property
    def add6(self):
        # Old direct-Gaussian files saved G3-offset but left G6 raw.
        return self.shift - (self.offset if self.legacy else 0.)


def marginal(grid, kt):
    """Rectangular sum including both ends of x/y. Input columns are x,y,z,G3,..."""
    axes = [np.unique(col) for col in grid[:, :3].T]
    if not np.isfinite(kt) or kt <= 0 or not np.isfinite(grid[:, :3]).all():
        raise ValueError("invalid temperature or xyz")
    if any(len(a) < 2 or not np.allclose(np.diff(a), a[1]-a[0], atol=2e-8, rtol=1e-7)
           for a in axes):
        raise ValueError("expected regular xyz axes within each window")
    shape = tuple(map(len, axes))
    if len(grid) != np.prod(shape) or len(np.unique(grid[:, :3], axis=0)) != len(grid):
        raise ValueError("incomplete or duplicate xyz nodes")
    x, y, z = axes
    area = (x[1]-x[0])*(y[1]-y[0])
    # Sort by z, x, y. No dz in the 2D integral. A +inf energy contributes zero.
    g = grid[np.lexsort(grid[:, [1, 0, 2]].T), 3].reshape(len(z), -1)
    low = g.min(axis=1)
    if not np.isfinite(low).all():
        raise ValueError("invalid G3 or empty z slice")
    f = low - kt*np.log(area*np.exp((low[:, None]-g)/kt).sum(axis=1))
    return axes, f


def load_window(path):
    if not (path/"SUCCESS").is_file():
        raise ValueError(f"{path}: incomplete window")
    cfg = json.loads((path/"input.json").read_text(encoding="utf8"))
    summary = json.loads((path/"summary.json").read_text(encoding="utf8"))
    opt, res = summary["options"], summary["results"]
    if res.get("kde6_method") != "direct_gaussian":
        raise ValueError(f"{path}: expected direct Gaussian KDE")
    with (path/"bandwidth_scan_summary.csv").open(newline="") as fh:
        row = next(csv.DictReader(fh))
    offset = float(row["offset"])
    if (row["rank"] != "1" or not np.isfinite(offset) or
            not np.allclose([float(row["bw_"+c]) for c in "xyz"], res["bandwidth"])):
        raise ValueError(f"{path}: inconsistent bandwidth or offset")
    with (path/"fes6d.dat").open() as fh:
        header = fh.readline().strip()
    legacy = "energy_zero" not in res and "offset_3d" not in res and header.endswith(" gama G6 (occupied nodes)")
    if not legacy and not (res.get("energy_zero") == "shared_3d_offset" and
                           header.endswith(" gama G6_aligned (occupied nodes)") and
                           np.isclose(res["offset_3d"], offset, rtol=0, atol=1e-10)):
        raise ValueError(f"{path}: unknown or inconsistent G6 zero")
    with (path/"fes3d.dat").open() as fh:
        if fh.readline().split()[1:5] != ["d1.x", "d1.y", "d1.z", "G3_aligned"]:
            raise ValueError(f"{path}: expected aligned G3 in column 4")
    grid, full, kept = [np.loadtxt(path/f, ndmin=2)
                        for f in ("fes3d.dat", "fes6d.dat", "endfes6d.dat")]
    if (grid.shape[1] != 5 or full.shape != (res["occupied"], 7) or
            kept.shape != (res["retained"], 7) or not len(kept)
            or not np.isfinite(kept).all() or not np.isfinite(full).all()):
        raise ValueError(f"{path}: incomplete or nonfinite energy table")
    axes, fz = marginal(grid, KB*cfg["temperature"])
    if not np.allclose([[a[0], a[-1], len(a)] for a in axes], cfg["grid"], rtol=0, atol=1e-7):
        raise ValueError(f"{path}: grid differs from input.json")
    if any(not np.isin(np.round(full[:, j], 7), a.round(7)).all() for j, a in enumerate(axes)):
        raise ValueError(f"{path}: G6 coordinates outside G3 grid")
    # endfes6d uses fixed decimals, fes6d uses significant digits. Compare as a subset.
    lookup = {tuple(r[:6]): r[6] for r in full.round(7)}
    if len(lookup) != len(full) or not np.allclose(
            [lookup.get(tuple(r), np.nan) for r in kept[:, :6].round(7)],
            kept[:, 6], atol=1e-7, rtol=1e-9):
        raise ValueError(f"{path}: endfes6d does not match fes6d")
    return Window(path.parent.name, cfg, opt, res, offset, legacy, grid, full, kept, axes, fz)


def align(windows, far_z=None):
    """Adjacent ranges must share a single measured z plane. Never extrapolate."""
    windows.sort(key=lambda w: w.z[0])
    first, last = windows[0], windows[-1]
    ends = [first.z[0], last.z[-1]]
    if far_z is None:
        if np.isclose(abs(ends[0]), abs(ends[1])):
            raise ValueError("ambiguous far endpoint, specify --far-z")
        far_z = max(ends, key=abs)
    if not any(np.isclose(far_z, e, rtol=0, atol=1e-8) for e in ends):
        raise ValueError("--far-z must match an outer endpoint")
    first.shift = 0.
    for a, b in zip(windows, windows[1:]):
        if (any(a.config[k] != b.config[k] for k in ("temperature", "atoms", "protein", "membrane"))
                or any(a.options[k] != b.options[k] for k in ("bins", "measure"))
                or any(not np.array_equal(x, y) for x, y in zip(a.axes[:2], b.axes[:2]))):
            raise ValueError(f"{a.name}, {b.name}: different CVs, temperature or grids")
        if not np.isclose(a.z[-1], b.z[0], atol=1e-8, rtol=0):
            raise ValueError(f"{a.name}, {b.name}: need one shared z plane, found {a.z[-1]}, {b.z[0]}")
        b.shift = a.fz[-1] + a.shift - b.fz[0]
    zero = first.fz[0] if abs(far_z-ends[0]) < 1e-8 else last.fz[-1] + last.shift
    for w in windows:
        w.shift -= zero
    return float(far_z)


def save_csv(path, records):
    with path.open("w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def plot(out, windows, far):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    ax.axhline(0, color=".65", lw=.9, ls="--")
    for i, w in enumerate(windows):
        if i:
            ax.axvline(w.z[0], color=".83", lw=1, ls=":", zorder=0)
        ax.plot(w.z, w.fz+w.shift, ".-", ms=6, lw=1.8, label=w.name)
    ax.scatter([far], [0], facecolors="white", edgecolors=".2", zorder=4, s=35)
    ax.set(xlabel="d1.z (Å)", ylabel="F(z) (kcal/mol)",
           title=f"3D marginal at {windows[0].config['temperature']:g} K     |     F({far:g} Å) = 0")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.savefig(out/"Fz.png", dpi=190)
    plt.close(fig)


def stitch(root, tag, out, far_z=None, no_plot=False):
    if out.exists():
        raise FileExistsError(f"{out} already exists, choose a new --out")
    paths = sorted(d/tag for d in root.iterdir() if d.is_dir() and
                   ((d/tag).is_dir() or (d/"plumed.dat").is_file()))
    if not paths:
        raise ValueError(f"no windows under {root}")
    windows = [load_window(p) for p in paths]
    far = align(windows, far_z)
    # 先在三维基准下拼接保留的六维点。只对最远一层求算术平均，每行等权。
    data = np.vstack([w.kept for w in windows])
    start = 0
    for w in windows:
        data[start:start+len(w.kept), 6] += w.add6
        start += len(w.kept)
    mask = np.isclose(data[:, 2], far, rtol=0, atol=1e-8)
    if not mask.any():
        raise ValueError(f"no retained endfes6d rows at z={far:g} A; cannot zero the 6D mean")
    far_mean = float(data[mask, 6].mean())
    out.mkdir(parents=True)
    np.savetxt(out/"endfes6d_before_centering.dat", data, fmt="%.10f")
    # 所有窗口统一减去一个常数。F(z)、G3 和筛选结果保持原样。
    data[:, 6] -= far_mean
    rows, profiles, junctions = [], [], []
    start = 0
    for i, w in enumerate(windows):
        dest = out/"windows"/w.name
        dest.mkdir(parents=True)
        grid = w.grid.copy()
        grid[:, 3:] += w.shift  # preserve G3 minus reference
        np.savetxt(dest/"fes3d.dat", grid, fmt="%.14g",
                   header="d1.x d1.y d1.z G3_stitched G_reference_shifted")
        full = w.occupied.copy()
        full[:, 6] += w.add6 - far_mean
        kept = data[start:start+len(w.kept)]
        start += len(w.kept)
        np.savetxt(dest/"fes6d.dat", full, fmt="%.14g",
                   header="d1.x d1.y d1.z alpha beta gama G6_stitched")
        np.savetxt(dest/"endfes6d.dat", kept, fmt="%.10f")
        f = w.fz+w.shift
        np.savetxt(dest/"Fz.dat", np.c_[w.z, w.fz, f], fmt="%.14g",
                   header="z_A Fz_input Fz_stitched")
        if i:
            a = windows[i-1]
            jump = float(f[0] - a.fz[-1] - a.shift)
            if abs(jump) > 1e-9:
                raise ValueError("nonzero junction after stitching")
            junctions.append(dict(left=a.name, right=w.name, z_A=w.z[0],
                                  left_F=a.fz[-1]+a.shift, right_F=f[0], residual=jump))
        profiles.append(np.c_[w.z, f][int(i > 0):])
        rows.append(dict(window=w.name, z_min=w.z[0], z_max=w.z[-1],
                         F_min_z=w.fz[0], F_max_z=w.fz[-1],
                         offset_3d=w.offset, input_g6="raw" if w.legacy else "aligned",
                         add_to_G3=w.shift, add_to_input_G6=w.add6-far_mean,
                         G6_before_centering_add=w.add6, G6_global_add=-far_mean,
                         retained=len(kept), bw_x=w.results["bandwidth"][0],
                         bw_y=w.results["bandwidth"][1], bw_z=w.results["bandwidth"][2],
                         rmse_3d_vs_ref=w.results["rmse"]))
    pmf = np.vstack(profiles)
    pmf[np.argmin(abs(pmf[:, 0]-far)), 1] = 0.
    np.savetxt(out/"Fz.dat", pmf, fmt="%.14g", header="z_A Fz_kcal_per_mol")
    save_csv(out/"window_shifts.csv", rows)
    if junctions:
        save_csv(out/"junctions.csv", junctions)
    np.savetxt(out/"endfes6d.dat", data, fmt="%.10f")
    repeat = len(data)-len(np.unique(data[:, :6], axis=0))
    report = dict(root=str(root.resolve()), tag=tag, temperature_K=windows[0].config["temperature"],
                  far_z_A=far, n_z=len(pmf), retained=len(data), duplicate_6d_rows=int(repeat),
                  order=[w.name for w in windows], measure=windows[0].options["measure"],
                  far_G6_count=int(mask.sum()), far_G6_mean_before=far_mean,
                  G6_global_add=-far_mean, far_G6_mean_after=float(data[mask, 6].mean()),
                  energy_units="kcal/mol", angle_units="rad")
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if not no_plot:
        plot(out, windows, far)
    (out/"SUCCESS").touch()
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="parent of the simulation windows")
    p.add_argument("--tag", default="lipid_fef", help="input directory under each window")
    p.add_argument("--out", type=Path, help="new output directory (default ROOT/stitched_fef)")
    p.add_argument("--far-z", type=float, help="zero F(z) and the retained G6 mean here (Å), default greatest |z|")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args(argv)
    if Path(args.tag).name != args.tag or args.tag in ("", ".", ".."):
        p.error("tag must be a single directory name")
    out = args.out or args.root/"stitched_fef"
    try:
        result = stitch(args.root, args.tag, out, args.far_z, args.no_plot)
    except (ValueError, OSError, KeyError) as exc:
        p.error(str(exc))
    print(out, json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
