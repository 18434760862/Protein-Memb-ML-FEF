#!/usr/bin/env python3
"""Process each simulation window independently. Use 'stitch ROOT' to join completed windows."""
import argparse
import json
import shutil
import subprocess
import sys
from decimal import Decimal, DecimalException
from pathlib import Path

import numpy as np

import inputs
from reweight import analyze


def parse_bw(text):
    #输入的bandwidth:如果是一个数，扩展为等同的三个；如果是三个数则保留三个，如果大于三个报错
    try:
        v = tuple(map(float, text.split(",")))
        if len(v) == 1:
            v = v*3
        if len(v) != 3 or not all(np.isfinite(b) and b > 0 for b in v):
            raise ValueError
        return v
    except ValueError:
        raise argparse.ArgumentTypeError("use a positive scalar or sx,sy,sz")


def ns_to_ps(value):
    # 先进行十进制换算，避免 32.001 ns 被截为 32000.999... ps 而漏掉末帧。
    try:
        ps = float(Decimal(value) * 1000)
    except DecimalException as exc:
        raise argparse.ArgumentTypeError("invalid time in ns") from exc
    if not np.isfinite(ps):
        raise argparse.ArgumentTypeError("time in ns must be finite")
    return ps


def options(argv=None):
    #创建参数解析器
    p = argparse.ArgumentParser(description=__doc__)
    #定义输入的参数
    p.add_argument("action", choices=["check", "run", "analyze"])
    p.add_argument("paths", type=Path, nargs="+", help="window(s), or parents with --recursive")
    p.add_argument("--recursive", action="store_true", help="discover folders containing plumed.dat")
    p.add_argument("--deep", action="store_true", help="check all HILLS times and XTC frame headers")
    p.add_argument("--atoms", nargs=3, type=int, metavar=("O", "X", "Y"))
    p.add_argument("--tag", default="lipid_fef", help="new output subdirectory in each window")
    p.add_argument("--from-tag", default="lipid_fef", help="previous run with vectors.dat for analyze")
    p.add_argument("--xtc", default="nvtall.xtc", help="explicit single trajectory filename")
    p.add_argument("--reference", default="fes.dat", help="3D sum_hills file in each window")
    # 起止时间为轨迹的绝对时间，包含两个端点。内部计算和结果文件统一使用 ps。
    for bound, default in (("start", -np.inf), ("stop", np.inf)):
        group = p.add_mutually_exclusive_group()
        group.add_argument(f"--{bound}-ps", type=float, default=default, metavar="PS",
                           help=f"inclusive {bound} time in ps")
        group.add_argument(f"--{bound}-ns", type=ns_to_ps, dest=f"{bound}_ps", metavar="NS",
                           help=f"inclusive {bound} time in ns (1 ns = 1000 ps)")
    p.add_argument("--bandwidth", type=parse_bw, nargs="+", help="xyz candidates in A (scalar or sx,sy,sz)")
    p.add_argument("--angle-bw", type=parse_bw,
                   help="legacy option, ignored. Angular widths always repeat the selected x,y,z values")
    p.add_argument("--bins", type=int, nargs=3, default=[15, 15, 15], help="angular bin counts")
    p.add_argument("--measure", choices=["coordinate", "haar"], default="coordinate")
    p.add_argument("--min-count", type=int, default=3)
    p.add_argument("--min-ess", type=float, default=2.)
    p.add_argument("--delta-g", type=float, help="limit abs(G3_aligned - G_reference), kcal/mol")
    p.add_argument("--max-g", type=float, help="upper bound on window-aligned G6, before stitching")
    p.add_argument("--dense", action="store_true", help="also save full 6D tensor as NPZ")
    p.add_argument("--degrees", action="store_true", help="additional degree-based export")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--strict-history", action="store_true", help="reject repeated or decreasing HILLS times")
    #解析实际输入的参数
    a = p.parse_args(argv)
    for name in (a.tag, a.from_tag, a.xtc, a.reference):
        #文件名和输出目录名称只能是单个路径组成部分
        if not name or Path(name).name != name or name in (".", ".."):
            p.error("tags and filenames must be single path components")
    #数值参数
    if (not a.start_ps <= a.stop_ps or min(a.bins) < 2 or a.min_count < 1 or
            not np.isfinite(a.min_ess) or a.min_ess < 0 or
            (a.max_g is not None and not np.isfinite(a.max_g)) or
            (a.delta_g is not None and (not np.isfinite(a.delta_g) or a.delta_g < 0))):
        p.error("invalid time bounds, bins or filters")
    #设置默认bandwidth
    if a.bandwidth is None:
        a.bandwidth = [parse_bw(t) for t in ("0.03", "0.04", "0.05", "0.06", "0.07", "0.08",
                                              "0.09", "0.10", "0.12", "0.15", "0.20", "0.30")]
    return a


def windows(paths, recursive):
    seen = set()
    for p in paths:
        dirs = sorted(f.parent for f in p.rglob("plumed.dat")) if recursive else [p]
        if not dirs:
            dirs = [p]
        for d in dirs:
            d = d.resolve()
            if d not in seen:
                seen.add(d)
                yield d


def write_json(path, obj):
    #保存读取的信息为json,方便之后重新分析
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False,
                               default=str)+"\n", encoding="utf-8")


def inspect(folder, args):
    #封装inputs.py 获取所有的输入文件信息[cfg:plumed.dat的重要信息；driver：新的plumed_reweight.dat内容；axes: XYZ格点；ref:fes.dat的自由能]
    axes, ref = inputs.reference(folder/args.reference)
    cfg, driver = inputs.settings(folder, axes, args.atoms)
    full = args.action == "run" or args.deep or args.strict_history
    tr = inputs.trajectory(folder/args.xtc, full)
    if cfg["max_atom"] > tr["natoms"]:
        raise ValueError("COM index exceeds trajectory atom count")
    cfg.update(trajectory=tr, xtc=args.xtc, reference=args.reference,
               mc_blocks=inputs.masses(folder/"mcfile", tr["natoms"]),
               hills=inputs.hills(folder/"HILLS", cfg, full),
               grid=[[float(a[0]), float(a[-1]), len(a)] for a in axes])
    hist = cfg["hills"]
    if hist and (hist["resets"] or hist["repeats"]):
        msg = f"HILLS time discontinuities: {hist}. Review simulation restart history."
        if args.strict_history:
            raise ValueError(msg)
        print("WARNING", msg, flush=True)
    return cfg, driver, axes, ref


def replay(folder, out, cfg, driver):
    #shutil：负责文件复制及可执行程序查找
    if not shutil.which("plumed"):
        raise RuntimeError("plumed executable not found: source the PLUMED environment")
    #将driver写入plumed_reweight.dat
    (out/"plumed_reweight.dat").write_text(driver, encoding="ascii")
    #产生新的mcfile
    inputs.masses(folder/"mcfile", cfg["trajectory"]["natoms"], out/"mcfile")
    # PLUMED can open a restarted HILLS for appending. Never link the live file.
    shutil.copyfile(folder/"HILLS", out/"HILLS")
    cmd = ["plumed", "driver", "--mc", "mcfile", "--plumed", "plumed_reweight.dat",
           "--mf_xtc", str(folder/cfg["xtc"]), "--timestep", str(cfg["trajectory"]["dt_ps"])]
    #print(" ".join(cmd))
    with (out/"driver.log").open("w") as log:
        #利用 subprocess.run() 执行外部程序
        subprocess.run(cmd, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    # Only the private copy created just above is removed after a successful replay.
    (out/"HILLS").unlink()
    #执行plumed driver之后返回vectors.dat(包含time,x,y,z,dv1x,dv1y,dv1z,dv2x,dv2y,dv2z,metad.bias)
    return out/"vectors.dat"


def process(folder, args):
    #包含三种类型：check:只执行inspect(); run:执行inspect() replay() analyze(); analyze:只执行analyze()
    out = folder/args.tag  #输出文件夹lipid_fef
    print(f"\n[{args.action}] {folder}", flush=True)
    if args.action != "check" and out.exists():
        raise FileExistsError(f"{out} exists, choose a new --tag")
    # 重新分析已有结果
    if args.action == "analyze":
        source = folder/args.from_tag
        cfg = json.loads((source/"input.json").read_text(encoding="utf-8"))
        raw = source/"vectors.dat"
        axes, ref = inputs.reference(folder/args.reference)
        new, driver = inputs.settings(folder, axes, args.atoms)
        if any(cfg[k] != v for k, v in new.items()) or driver != (source/"plumed_reweight.dat").read_text():
            raise ValueError("source definitions have changed since replay")
        cfg.update(reference=args.reference, grid=[[float(a[0]), float(a[-1]), len(a)] for a in axes])
        if args.strict_history and (cfg["hills"]["resets"] or cfg["hills"]["repeats"]):
            raise ValueError("source HILLS time discontinuities")
    else:
        cfg, driver, axes, ref = inspect(folder, args)
    print(json.dumps(cfg, ensure_ascii=False), flush=True)
    if args.action == "check":
        return
    out.mkdir()
    #输入参数保存
    write_json(out/"input.json", cfg)
    #完整模式运行
    if args.action == "run":
        raw = replay(folder, out, cfg, driver)
    #自由能计算
    result = analyze(raw, cfg, axes, ref, out, args)
    opts = {k: v for k, v in vars(args).items() if k != "paths"}
    # Preserve the effective widths for readers of summary.json without changing shared args.
    opts["angle_bw"] = result["bandwidth_6d"][3:]
    for key in ("start_ps", "stop_ps"):
        if not np.isfinite(opts[key]):
            opts[key] = None
    #保存输出自由能结果
    write_json(out/"summary.json", dict(window=str(folder), options=opts, results=result))
    print(json.dumps(result, ensure_ascii=False), flush=True)
    if not result["retained"]:
        raise ValueError("no retained nodes; see diagnostics.dat")
    (out/"SUCCESS").touch()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "stitch":
        from stitch import main as stitch_main
        return stitch_main(argv[1:])
    args = options(argv)
    failures = []
    total = 0
    for folder in windows(args.paths, args.recursive):
        total += 1
        try:
            process(folder, args)
        except Exception as exc:
            failures.append(str(folder))
            print(f"FAILED {folder}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
    print(f"{total-len(failures)}/{total} windows succeeded. Failed: {failures}")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
