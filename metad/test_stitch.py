"""Zero alignment and window stitching. No PLUMED installation required."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import inputs
import lipid
import reweight
import stitch


class StitchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def window(self, name, start, raw_zero, legacy=False):
        p = self.root/name/"lipid_fef"
        p.mkdir(parents=True)
        axes = [np.array([0., .5]), np.array([0., 1.5]), np.arange(start, start+3.)]
        cfg = dict(temperature=310., atoms=[1, 2, 3], protein="1-3", membrane="4-10",
                   grid=[[a[0], a[-1], len(a)] for a in axes])
        opts = dict(bins=[15]*3, measure="coordinate")
        off = 2.25
        res = dict(kde6_method="direct_gaussian", bandwidth=[.1]*3, occupied=5, retained=4, rmse=0.)
        if not legacy:
            res.update(energy_zero="shared_3d_offset", offset_3d=off)
        (p/"summary.json").write_text(json.dumps(dict(options=opts, results=res)))
        (p/"input.json").write_text(json.dumps(cfg))
        (p/"bandwidth_scan_summary.csv").write_text("rank,bw_x,bw_y,bw_z,offset\n1,.1,.1,.1,2.25\n")
        xyz = np.stack(np.meshgrid(*axes), axis=-1).reshape(-1, 3)
        g = xyz[:, 2] + raw_zero - off
        np.savetxt(p/"fes3d.dat", np.c_[xyz, g, 0*g][::-1],
                   header="d1.x d1.y d1.z G3_aligned G_reference")
        # At the first endpoint keep two distinct energies. Exclude the outlier.
        row = [[x, 0, z, alpha, .1, 0, z+raw_zero+v-(0 if legacy else off)]
               for x, z, alpha, v in [(0, start, 0, 3), (.5, start, 1, 7),
                                      (0, start+1, 0, 5), (0, start+2, 1, 6),
                                      (0, start, 2, 500)]]
        label = "G6" if legacy else "G6_aligned"
        np.savetxt(p/"fes6d.dat", row, header="d1.x d1.y d1.z alpha beta gama "+label+" (occupied nodes)")
        np.savetxt(p/"endfes6d.dat", row[:-1])
        (p/"SUCCESS").touch()
        return p

    def test_shift_and_area_old_and_new(self):
        self.window("b", -6, 2000., True)
        self.window("a", -4, -2000.)
        out = self.root/"joined"
        info = stitch.stitch(self.root, "lipid_fef", out, no_plot=True)
        self.assertEqual(info["order"], ["b", "a"])
        np.testing.assert_allclose(np.loadtxt(out/"Fz.dat"), np.c_[np.arange(-6, -1), np.arange(5)])
        got = np.loadtxt(out/"endfes6d.dat")
        before = np.loadtxt(out/"endfes6d_before_centering.dat")
        np.testing.assert_allclose(before[:, 6], [3, 7, 6, 8, 5, 9, 8, 10]+inputs.KB*310*np.log(3))
        np.testing.assert_array_equal(got[:, :6], before[:, :6])
        np.testing.assert_allclose(got[:, 6], [-2, 2, 1, 3, 0, 4, 3, 5], atol=1e-9)
        self.assertEqual(info["far_G6_count"], 2)
        self.assertAlmostEqual(info["far_G6_mean_after"], 0)
        self.assertEqual(info["retained"], 8)
        for i, name in enumerate(info["order"]):
            folder = out/"windows"/name
            np.testing.assert_array_equal(np.loadtxt(folder/"endfes6d.dat"), got[4*i:4*i+4])
            np.testing.assert_allclose(np.loadtxt(folder/"fes6d.dat")[:-1], got[4*i:4*i+4], atol=1e-9)
        with self.assertRaises(FileExistsError):
            stitch.stitch(self.root, "lipid_fef", out, no_plot=True)
        out = self.root/"other"
        stitch.stitch(self.root, "lipid_fef", out, far_z=-2, no_plot=True)
        np.testing.assert_allclose(np.loadtxt(out/"Fz.dat")[:, 1], np.arange(-4, 1))

        self.assertAlmostEqual(np.loadtxt(out/"endfes6d.dat")[-1, 6], 0.)

    def test_missing_retained_far_layer(self):
        p = self.window("a", -6, 2)
        m = p/"summary.json"
        obj = json.loads(m.read_text())
        obj["results"]["retained"] = 2
        m.write_text(json.dumps(obj))
        np.savetxt(p/"endfes6d.dat", np.loadtxt(p/"endfes6d.dat")[2:])
        out = self.root/"joined"
        with self.assertRaisesRegex(ValueError, "no retained endfes6d"):
            stitch.stitch(self.root, "lipid_fef", out, no_plot=True)
        self.assertFalse(out.exists())

    def test_no_extrapolation_or_unknown_zero(self):
        p = self.window("a", -6, 7)
        self.window("b", -3, 8)
        out = self.root/"joined"
        with self.assertRaisesRegex(ValueError, "shared z"):
            stitch.stitch(self.root, "lipid_fef", out, no_plot=True)
        self.assertFalse(out.exists())
        m = p/"summary.json"
        m.write_text(m.read_text().replace("shared_3d_offset", "unknown"))
        with self.assertRaisesRegex(ValueError, "G6 zero"):
            stitch.load_window(p)

    def test_shift_in_all_exports(self):
        # Fixed frame and odd bins: exactly one occupied XYZ node.
        raw = self.root/"vectors.dat"
        v = [[i, 0, 0, 0, 1, 0, 0, 0, 0, 1, .1*i] for i in range(5)]
        np.savetxt(raw, v, comments="#", header="! FIELDS time "+" ".join(
            inputs.XYZ+inputs.VECTORS+["metad.bias"]))
        cfg = dict(temperature=310., trajectory=dict(frames=5, first_ps=0, dt_ps=1),
                   hills=dict(resets=0, repeats=0))
        axes = [np.arange(-1, 2.)]*3
        args = lipid.options(["analyze", str(self.root), "--dense", "--degrees", "--no-plot",
                              "--bandwidth", ".5", "--bins", "3", "3", "3"])
        values = []
        for i in (0, 1):
            out = self.root/str(i)
            out.mkdir()
            res = reweight.analyze(raw, cfg, axes, np.full((3, 3, 3), i*4.), out, args)
            self.assertEqual(res["energy_zero"], "shared_3d_offset")
            with np.load(out/"fes6d_full.npz") as dense:
                g6 = np.loadtxt(out/"endfes6d.dat")[6]
                for f in ("fes6d.dat", "diagnostics.dat", "endfes6d_deg.dat"):
                    self.assertAlmostEqual(np.loadtxt(out/f)[6], g6)
                self.assertAlmostEqual(dense["G6"].min(), g6)
                values.append((dense["G3"], dense["G6"], g6, res["offset_3d"]))
        for (a, b), expected in zip(zip(*values), [4, 4, 4, -4]):
            np.testing.assert_allclose(b-a, expected)


if __name__ == "__main__":
    unittest.main()
