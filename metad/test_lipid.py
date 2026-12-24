"""Small offline regression tests. No PLUMED, scheduler or trajectory files needed."""
import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import inputs
import lipid
import reweight as rw


def rotation(a, b, g):
    def z(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    c, s = np.cos(b), np.sin(b)
    return z(a) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ z(g)


class NumericalTests(unittest.TestCase):
    def test_roundtrip_zxz(self):
        rng = np.random.default_rng(65)
        abc = rng.uniform([-np.pi, 0, -np.pi], [np.pi]*3, (200, 3))
        abc[:4] = [[0, 0, 1], [2, np.pi, -2], [0, np.pi/2, 0], [-2, 2.5, 1]]
        r = np.array([rotation(*x) for x in abc])
        angles, poles = rw.euler(r[:, :, 0], r[:, :, 1]+r[:, :, 0]*.3)
        self.assertEqual(poles, 2)
        np.testing.assert_allclose([rotation(*x) for x in angles], r, atol=1e-13)
        with self.assertRaises(ValueError):
            rw.euler(r[:, :, 0], r[:, :, 0])

    def test_occupancy(self):
        t = np.pi
        pos = np.array([[0, 0, 0, -t, 0, t], [0, 0, 0, t, 0, -t],
                        [0, 0, 0, t, t, t], [-.01, 0, 0, 0, 0, 0]])
        keys, counts, local, valid = rw.occupancy(pos, np.ones(4), [np.arange(2)]*3, [6]*3)
        np.testing.assert_array_equal(counts, [2, 1])
        np.testing.assert_array_equal(local, counts)
        self.assertEqual(valid.sum(), 3)

    def test_dense_sparse_direct_kde(self):
        rng = np.random.default_rng(18)
        axes = [np.linspace(-1, 1, 4)]*3
        bins = (9, 6, 8)
        pos = rng.uniform([-1]*3+[-np.pi, 0, -np.pi], [1]*3+[np.pi]*3, (500, 6))
        w = np.exp(rng.normal(size=len(pos)))
        bw = [.3, .4, .5]
        h = rw.kde3(pos[:, :3], w, axes, bw)
        xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        brute = sum(wi*np.exp(-.5*np.sum(((xyz-x[:3])/bw)**2, axis=-1)) for x, wi in zip(pos, w))
        np.testing.assert_allclose(h, brute)
        keys = rw.occupancy(pos, w, axes, bins)[0]
        for measure in ("haar", "coordinate"):
            angles, v = rw.angular_grid(bins, measure)
            args = pos, w, axes, bw, angles, .6, keys
            kw = dict(haar_volume=v if measure == "haar" else None)
            light, empty = rw.kde6(*args, False, **kw)
            full, field = rw.kde6(*args, True, **kw)
            sparse_g, _, neff, share, which = rw.kde6(*args, False, return_stats=True, **kw)
            dense_g, _, dn, ds, di = rw.kde6(*args, True, return_stats=True, **kw)
            np.testing.assert_allclose(sparse_g, light)
            np.testing.assert_allclose(dense_g, full)
            np.testing.assert_allclose(dn, neff)
            np.testing.assert_allclose(ds, share)
            np.testing.assert_array_equal(di, which)
            self.assertIsNone(empty)
            np.testing.assert_allclose(light, full, atol=1e-12)
            np.testing.assert_allclose(light, field.ravel()[keys], atol=1e-12)
            # Direct reference including periodic angle differences, with no angular row normalization.
            grid = axes + angles
            for key in np.r_[keys[::17], 0, field.size-1]:
                idx = np.unravel_index(key, field.shape)
                delta = pos - np.array([a[i] for a, i in zip(grid, idx)])
                delta[:, [3, 5]] = (delta[:, [3, 5]]+np.pi) % (2*np.pi)-np.pi
                q = w * np.exp(-.5*np.sum((delta/(bw*2))**2, axis=1))
                p6 = q.sum()
                row = np.searchsorted(keys, key)
                if row < len(keys) and keys[row] == key:
                    self.assertAlmostEqual(neff[row], p6**2 / (q @ q), places=11)
                    self.assertAlmostEqual(share[row], q.max() / p6, places=11)
                    self.assertEqual(which[row], q.argmax())
                if measure == "haar":
                    p6 /= v[idx[4]] * np.prod(bins)
                self.assertAlmostEqual(field[idx], -.6*np.log(p6), places=11)

    def test_spatial_tail_can_dominate_joint_kernel(self):
        # The best spatial match has a very poor orientation match. A fixed
        # spatial cutoff would incorrectly remove the second frame.
        pos = np.array([[0.,0,0,2.,0,0], [1.5,0,0,0,0,0]])
        axis = [np.array([0.])]*3
        g, _, neff, share, which = rw.kde6(
            pos, np.array([.5,.5]), axis, [.1]*3, axis, .6, np.array([0]), False, return_stats=True)
        expected = -.6 * (np.logaddexp(-200., -112.5) - np.log(2))
        self.assertAlmostEqual(g[0], expected, places=11)
        self.assertEqual(which[0], 1)
        self.assertAlmostEqual(neff[0], 1.)
        self.assertAlmostEqual(share[0], 1.)

    def test_narrow_kernels_use_log_sum(self):
        axis = [np.array([0.])]*3
        pos = np.zeros((1200, 6))
        pos[:, 4] = .4
        g, _, neff, share, which = rw.kde6(pos, np.ones(len(pos))/len(pos), axis, [.005]*3,
                                          axis, .6, np.array([0]), False, return_stats=True)
        self.assertAlmostEqual(g[0], .6*.5*(.4/.005)**2, places=9)
        self.assertAlmostEqual(neff[0], len(pos), places=7)
        self.assertAlmostEqual(share[0], 1/len(pos))
        self.assertEqual(which[0], 0)


def simulation(p):
    p.mkdir()
    (p/"plumed.dat").write_text("""RESTART
UNITS LENGTH=A Energy=kcal/mol
# WHOLEMOLECULES ENTITY0=1-5
c1: COM ATOMS=1-5
v1: COM ATOMS=6-12
d1: DISTANCE ATOMS=c1,v1 COMPONENTS
UPPER_WALLS ARG=d1.z AT=-28.5 KAPPA=1000
LOWER_WALLS ARG=d1.z AT=-32.5 KAPPA=1000
METAD ...
 LABEL=metad
 ARG=d1.x,d1.y,d1.z
 PACE=100 HEIGHT=0.5 SIGMA=0.15,0.15,0.15 BIASFACTOR=20
 TEMP=310 FILE=HILLS
...
PRINT ARG=d1.x FILE=cv.txt STRIDE=100
DUMPMASSCHARGE FILE=mcfile
""")
    (p/"plumed_reweight6d.dat").write_text("dv1: DISTANCE ATOMS=3,5 COMPONENTS\ndv2: DISTANCE ATOMS=3,1 COMPONENTS\n")
    (p/"HILLS").write_text("#! FIELDS time d1.x d1.y d1.z sigma_d1.x sigma_d1.y sigma_d1.z height biasf\n"
                            "0.1 8 11 -31 .15 .15 .15 .1 20\n0.2 8 11 -31 .15 .15 .15 .1 20\n")
    block = "#! FIELDS index mass charge\n"+"".join(f"{i} 12 0\n" for i in range(12))
    (p/"mcfile").write_text(block*2)
    with (p/"nvtall.xtc").open("wb") as f:
        for i in range(12):
            f.write(struct.pack(">iiif36xi32xi4x", 1995, 12, i*1000, i, 12, 4))
    # All mock frames sit at the center. Keep the corners representable at 0.03 A.
    axes = [center + np.array([-.6, 0., .6]) for center in (8, 11, -31)]
    xyz = np.stack(np.meshgrid(*axes), -1).reshape(-1, 3)
    np.savetxt(p/"fes.dat", np.column_stack((xyz, np.arange(27)/25, np.zeros((27, 3)))),
               header="! FIELDS d1.x d1.y d1.z file.free der_d1.x der_d1.y der_d1.z", comments="#")


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name)/"2-29-32"
        simulation(self.p)

    def test_simulated_driver_and_reanalysis(self):
        def driver(cmd, cwd, **kwargs):
            self.assertNotIn("--kt", cmd)
            self.assertNotEqual((cwd/"HILLS").resolve(), (self.p/"HILLS").resolve())
            self.assertEqual(len(np.loadtxt(cwd/"mcfile")), 12)
            cfg = (cwd/"plumed_reweight.dat").read_text()
            self.assertIn("TEMP=310", cfg)
            self.assertNotIn("DUMPMASSCHARGE", cfg)
            self.assertNotIn("CALC_RCT", cfg)
            self.assertIn("HEIGHT=0.0", cfg)
            rows = [[i, 8, 11, -31, 1, 0, 0, 0, 0, 1, i*.02] for i in range(12)]
            np.savetxt(cwd/"vectors.dat", rows, comments="#",
                       header="! FIELDS time "+" ".join(inputs.XYZ+inputs.VECTORS+["metad.bias"]))
        with patch("lipid.shutil.which", return_value="plumed"), patch("lipid.subprocess.run", driver):
            lipid.process(self.p, lipid.options(["run", str(self.p), "--no-plot"]))
        self.assertTrue((self.p/"lipid_fef/SUCCESS").exists())
        summary = json.loads((self.p/"lipid_fef/summary.json").read_text())
        self.assertEqual(summary["options"]["angle_bw"], summary["results"]["bandwidth"])
        self.assertEqual(np.loadtxt(self.p/"lipid_fef/endfes6d.dat", ndmin=2).shape, (1, 7))
        with self.assertRaises(FileExistsError):
            lipid.process(self.p, lipid.options(["run", str(self.p)]))
        lipid.process(self.p, lipid.options(["analyze", str(self.p), "--tag", "late",
                                            "--start-ps", "5", "--no-plot", "--degrees"]))
        self.assertEqual(len(np.loadtxt(self.p/"late/COLVER_REWEIGHT")), 7)
        late = self.p/"late"
        diag = np.genfromtxt(late/"diagnostics.dat", names=True, ndmin=1)
        self.assertEqual(diag.dtype.names[-1], "keep")
        self.assertEqual(diag["count"][0], 7)
        self.assertEqual(diag["max_contribution_time_ps"][0], 11)
        q = np.exp(np.arange(5,12)*.02/(inputs.KB*310))
        self.assertAlmostEqual(diag["kernel_ESS"][0], q.sum()**2 / (q @ q))
        self.assertAlmostEqual(diag["max_contribution"][0], q.max() / q.sum())
        self.assertTrue((self.p/"late/endfes6d_deg.dat").exists())

    def test_time_units_and_default_widths(self):
        base = ["analyze", str(self.p)]
        opts = lipid.options(base)
        self.assertEqual((opts.start_ps, opts.stop_ps), (-np.inf, np.inf))
        self.assertEqual(opts.bandwidth, [(h,)*3 for h in
                         (.03,.04,.05,.06,.07,.08,.09,.10,.12,.15,.20,.30)])
        opts = lipid.options(base+["--start-ns", "30", "--stop-ps", "45000"])
        self.assertEqual((opts.start_ps, opts.stop_ps), (30000., 45000.))
        self.assertEqual(lipid.options(base+["--stop-ns", "32.001"]).stop_ps, 32001.)
        for extra in (["--start-ps","5","--start-ns","3"],
                      ["--stop-ns","3","--stop-ps","5"],
                      ["--start-ns","not-a-number"],
                      ["--start-ns","4","--stop-ps","3000"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                lipid.options(base+extra)

    def test_absolute_ns_window(self):
        cfg, _, axes, ref = lipid.inspect(self.p, lipid.options(["check", str(self.p), "--deep"]))
        cfg["trajectory"]["first_ps"] = 29997.
        raw = self.p/"vectors.dat"
        rows = [[i, 8, 11, -31, 1, 0, 0, 0, 0, 1, 100 if i in (2, 9) else 0]
                for i in range(12)]
        np.savetxt(raw, rows, comments="#",
                   header="! FIELDS time "+" ".join(inputs.XYZ+inputs.VECTORS+["metad.bias"]))
        args = lipid.options(["analyze", str(self.p), "--start-ns", "30",
                              "--stop-ns", "30.005", "--no-plot"])
        result = rw.analyze(raw, cfg, axes, ref, self.p, args)
        self.assertEqual(result["time_ps"], [30000., 30005.])
        self.assertEqual(result["selected_frames"], 6)
        self.assertAlmostEqual(result["kish_ess"], 6.)
        self.assertEqual(result["retained"], 1)
        self.assertEqual(result["retained_kernel_ess_ge_2"], 1)
        self.assertEqual(result["retained_max_contribution_gt_90pct"], 0)
        row = np.loadtxt(self.p/"diagnostics.dat")
        np.testing.assert_allclose(row[[7,8,10,11,12,13]], [6,6,6,1/6,30000,1])
        np.testing.assert_array_equal(np.loadtxt(self.p/"COLVER_REWEIGHT")[:,0],
                                      np.arange(30000,30006))

    def test_bandwidth_always_follows_scan(self):
        cfg, _, axes, ref = lipid.inspect(self.p, lipid.options(["check", str(self.p), "--deep"]))
        raw = self.p/"vectors.dat"
        rows = [[i, 8, 11, -31, 1, i/20, 0, 0, 0, 1, i*.02] for i in range(12)]
        np.savetxt(raw, rows, comments="#",
                   header="! FIELDS time "+" ".join(inputs.XYZ+inputs.VECTORS+["metad.bias"]))
        def run(tag, *extra):
            out = self.p/tag
            out.mkdir()
            args = lipid.options(["run", str(self.p), "--no-plot", *extra])
            res = rw.analyze(raw, cfg, axes, ref, out, args)
            self.assertIn("BANDWIDTH="+",".join(map(str, res["bandwidth_6d"]))+"\n",
                          (out/"GRID.dat").read_text())
            return res, np.loadtxt(out/"fes6d.dat", ndmin=2)[:, 6]
        scan = ["--bandwidth", "0.60", "0.30"]
        auto, g = run("auto", *scan)
        self.assertEqual(auto["bandwidth_6d"], [0.6]*6)
        fixed, g2 = run("fixed", *scan, "--angle-bw", "0.6")
        np.testing.assert_allclose(g, g2)
        other, g3 = run("other", *scan, "--angle-bw", "0.42,0.21,0.42")
        self.assertEqual(other["bandwidth_6d"], [0.6]*6)
        self.assertEqual(other["angle_bw_source"], "xyz")
        np.testing.assert_allclose(g, g3)
        mixed, _ = run("mixed", "--bandwidth", "0.60,0.60,0.15")
        self.assertEqual(mixed["bandwidth_6d"], [0.6,0.6,0.15]*2)

    def test_restarts_and_inconsistent_mass(self):
        p = self.p
        with (p/"HILLS").open("a") as f:
            f.write("0.1 8 11 -31 .15 .15 .15 .1 20\n")
        with self.assertRaisesRegex(ValueError, "discontinuities"):
            lipid.inspect(p, lipid.options(["check", str(p), "--strict-history"]))
        mc = p/"mcfile"
        mc.write_text(mc.read_text().replace("0 12 0", "0 13 0", 1))
        with self.assertRaisesRegex(ValueError, "mcfile"):
            inputs.masses(mc, 12)
        with (p/"nvtall.xtc").open("r+b") as f:
            f.seek(96*4+12)
            f.write(struct.pack(">f", 0))
        with self.assertRaisesRegex(ValueError, "reset"):
            inputs.trajectory(p/"nvtall.xtc", True)

    def test_window_isolation(self):
        bad = self.p.parent/"3-32-35"
        bad.mkdir()
        (bad/"plumed.dat").touch()
        with contextlib.redirect_stderr(io.StringIO()):
            code = lipid.main(["check", str(self.p.parent), "--recursive"])
        self.assertEqual(code, 1)
        self.assertFalse((self.p/"lipid_fef").exists())
        self.assertEqual(len(list(lipid.windows([self.p.parent, self.p], True))), 2)


if __name__ == "__main__":
    unittest.main()
