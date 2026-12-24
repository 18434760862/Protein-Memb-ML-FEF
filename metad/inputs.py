"""Read one lipid window. Keep PLUMED's original COM order and PBC convention."""
import math
import re
import struct
import numpy as np
from pathlib import Path

XYZ = ["d1.x", "d1.y", "d1.z"]
VECTORS = ["dv%d.%s" % (i, a) for i in (1, 2) for a in "xyz"]
KB = 0.00198720425864083  # kcal mol^-1 K^-1

def table(path, names):
    header = None
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            #从#! FIELDS之后开始读取，并且跳过前两列
            if line.strip().startswith("#! FIELDS"):
                fields = line.split()[2:]
                if header is not None and header != fields:
                    raise ValueError(f"{path}: FIELDS changed in mid-file")
                header = fields
    if not header or not set(names) <= set(header) or len(set(header)) != len(header):
        raise ValueError(f"{path}: expected fields {names}, found {header}")
    arr = np.loadtxt(path, ndmin=2)
    if not len(arr) or arr.shape[1] != len(header):
        raise ValueError(f"{path}: empty or incompatible with FIELDS")
    return arr[:, [header.index(k) for k in names]]


def reference(path):
    #读取fes.dat的前四列XYZG，返回格点数和自由能
    data = table(path, XYZ + ["file.free"])
    #检查前三列有没有无效格点
    if not np.isfinite(data[:, :3]).all():
        raise ValueError("non-finite reference coordinates")
    #分别对x、y、z坐标进行去重和升序排列，提取三个方向的网格坐标
    axes = [np.unique(col) for col in data[:, :3].T]
    #判断axes是否等间距
    if any(len(a) < 2 or not np.allclose(np.diff(a), a[1]-a[0], atol=2e-8)
           for a in axes):
        raise ValueError("fes.dat must have regular 3D axes")
    #确认shape的形状，即fes.dat的格点[11,11,21]
    shape = tuple(map(len, axes))
    #将格点axes与原数据data的位置对应
    idx = tuple(np.searchsorted(a, col) for a, col in zip(axes, data.T))
    if len(data) != np.prod(shape) or len(np.unique(np.ravel_multi_index(idx, shape))) != len(data):
        raise ValueError("incomplete/duplicate xyz grid in fes.dat")
    fes = np.empty(shape)
    fes[idx] = data[:, 3]
    if np.isfinite(fes).sum() < 2:
        raise ValueError("insufficient finite reference energies")
    return axes, fes


def actions(path):
    block = None
    #读取plumed.dat,将其读为字符串，以换行符拆分为列表
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        #去除注释行#
        line = line.split("#")[0].strip()
        if not line:
            continue
        #采用bool值 将metad...到...中间的部分变为一行，空格分隔
        if block is not None:
            if not line.startswith("..."):
                block += " " + line
                continue
            line, block = block, None
        elif line.endswith("..."):
            block = line[:-3].strip()
            continue
        #以：划分前后数据
        label, _, rest = line.partition(":")
        #对于没有：的行，给name整行，有：的行，赋值rest即：之后的字符串
        name = rest.strip() if rest else line
        #正则表达式：r"(\w+)\s*=\s*([^\s]+)" [\w:字母数字下划线等单词字符；+匹配前面的内容一次或者多次；
        # \s:匹配空格制表符等空白字符；*：匹配前边的内容零次或者多次；=：匹配=；[^\s]+：匹配任意非空白字符
        keys = {k.upper(): v for k, v in re.findall(r"(\w+)\s*=\s*([^\s]+)", name)}
        #最终输出：label,name,keys,line
        yield (label.strip() if rest else keys.get("LABEL")), name.split()[0].upper(), keys, line
    if block is not None:
        raise ValueError(f"{path}: unclosed PLUMED block")


def atom_list(value):
    #将字符串转化为原子编号
    result = []
    #按，划分
    for item in value.split(","):
        #按照-拆分
        pair = list(map(int, item.split("-")))
        #pair输出为[a,b]首尾数组，检查是否正确
        if len(pair) > 2 or pair[0] < 1 or pair[-1] < pair[0]:
            raise ValueError(f"bad atom range: {item}")
        #比如[1,5]输出为1,2,3,4,5
        #append() 将整个对象作为一个新元素加入列表，extend() 将可迭代对象中的元素依次加入列表
        result.extend(range(pair[0], pair[-1]+1))
    if len(set(result)) != len(result):
        raise ValueError("duplicate COM atoms")
    return result


def anchors(folder, override, peptide):
    #从reweight6d.dat里找到多肽链的两个向量dv1和dv2
    choices = set()
    if override:
        choices.add(tuple(override))
    else:
        for name in ("6D_reweight.dat", "plumed_reweight6d.dat", "plumed_reweight3d.dat"):
            path = folder / name
            if not path.exists():
                continue
            vectors = {label: atom_list(k["ATOMS"]) for label, act, k, _ in actions(path)
                       if act == "DISTANCE" and label in ("dv1", "dv2")}
            if not vectors:
                continue
            (o, x), (p, y) = vectors["dv1"], vectors["dv2"]
            if o != p:
                raise ValueError(f"{path}: dv1/dv2 must share an origin")
            choices.add((o, x, y))
    if len(choices) != 1:
        raise ValueError(f"missing or conflicting orientation atoms {choices}, specify --atoms O X Y")
    ids = choices.pop()
    if len(set(ids)) != 3 or not set(ids) <= set(peptide):
        raise ValueError(f"invalid peptide orientation atoms {ids}")
    return ids


def settings(folder, axes, override=None):
    #最终读取先前的plumed.dat和reweight.dat生成新的plumed_reweight.dat
    rows = list(actions(folder / "plumed.dat"))
    def one(kind, label=None):
        found = [r for r in rows if r[1] == kind and (label is None or r[0] == label)]
        if len(found) != 1:
            raise ValueError(f"expected exactly one {label or ''} {kind} in plumed.dat")
        return found[0]

    units = one("UNITS")[2]
    if (units.get("LENGTH", "").upper(), units.get("ENERGY", "").lower(),
            units.get("TIME", "ps").lower()) != ("A", "kcal/mol", "ps"):
        raise ValueError("expected UNITS LENGTH=A ENERGY=kcal/mol TIME=ps")
    meta = one("METAD")[2]
    if meta["ARG"].split(",") != XYZ or meta["FILE"] != "HILLS":
        raise ValueError("expected METAD ARG=d1.x,d1.y,d1.z FILE=HILLS")
    unknown = set(meta) - set("ARG LABEL PACE HEIGHT SIGMA BIASFACTOR TEMP FILE GRID_MIN GRID_MAX GRID_BIN GRID_SPACING RESTART RCT_USTRIDE".split())
    if unknown:
        raise ValueError(f"unsupported METAD parameters: {unknown}")
    temp, factor = float(meta["TEMP"]), float(meta["BIASFACTOR"])
    sigma = list(map(float, meta["SIGMA"].split(",")))
    if len(sigma) != 3 or not all(np.isfinite(x) and x > 0 for x in [temp, factor-1]+sigma):
        raise ValueError("invalid WTMetaD temperature, bias factor or sigma")
    dist = one("DISTANCE", "d1")
    if dist[2]["ATOMS"] != "c1,v1" or "COMPONENTS" not in dist[3].upper().split():
        raise ValueError("check d1 direction, expected DISTANCE ATOMS=c1,v1 COMPONENTS")
    c, v = one("COM", "c1"), one("COM", "v1")
    peptide, lipid = [atom_list(r[2]["ATOMS"]) for r in (c, v)]
    if set(peptide).intersection(lipid):
        raise ValueError("overlap of protein and membrane atoms")
    o, x, y = anchors(folder, override, peptide)
    for _, act, k, _ in rows:
        if act in ("UPPER_WALLS", "LOWER_WALLS") and k["ARG"] in XYZ:
            a = axes[XYZ.index(k["ARG"])]
            at = float(k["AT"])
            if (act == "UPPER_WALLS" and a[-1] > at+1e-6) or (act == "LOWER_WALLS" and a[0] < at-1e-6):
                raise ValueError(f"reference grid beyond {act} {k['ARG']}, check window")
    # Rebuild only the COM definitions and the final static bias. Never DUMP to source files.
    whole = [r[3] for r in rows if r[1] == "WHOLEMOLECULES"]
    lines = ["UNITS LENGTH=A ENERGY=kcal/mol TIME=ps", *whole, c[3], v[3], dist[3],
             f"dv1: DISTANCE ATOMS={o},{x} COMPONENTS",
             f"dv2: DISTANCE ATOMS={o},{y} COMPONENTS",
             "metad: METAD ARG=d1.x,d1.y,d1.z PACE=1000000000 HEIGHT=0.0 "
             f"SIGMA={meta['SIGMA']} BIASFACTOR={factor:g} TEMP={temp:g} FILE=HILLS RESTART=YES",
             "PRINT ARG=" + ",".join(XYZ+VECTORS+["metad.bias"]) +
             " FILE=vectors.dat STRIDE=1 FMT=%20.12f"]
    return dict(temperature=temp, sigma=sigma, biasfactor=factor, atoms=[o, x, y],
                protein=c[2]["ATOMS"], membrane=v[2]["ATOMS"],
                max_atom=max(max(peptide), max(lipid))), "\n".join(lines)+"\n"


def masses(path, natoms, dest=None):
    #读取mcfile，输出新的mcfile
    data = table(path, ["index", "mass", "charge"])
    blocks = data.reshape(-1, natoms, 3)
    if (not np.isfinite(data).all() or not np.array_equal(blocks[0, :, 0], np.arange(natoms))
            or (blocks[0, :, 1] < 0).any() or not np.allclose(blocks, blocks[0], rtol=1e-7, atol=1e-8)):
        raise ValueError("inconsistent mcfile blocks, indices, masses or charges")
    if dest:
        np.savetxt(dest, blocks[0], fmt=["%d", "%.17g", "%.17g"], header="! FIELDS index mass charge", comments="#")
    return len(blocks)


def trajectory(path, full=False):
    """Read XTC headers only. Reject restarts, gaps and changing atom counts."""
    # 获取文件总字节数
    size = path.stat().st_size
    times = []
    #rb 读取nvtall.xtc二进制文件
    with path.open("rb") as f:
        while f.tell() < size:
            # 当前帧的起始字节位置
            pos = f.tell()
            # 读取格式标识、原子数量、模拟步数和时间(字符加起来16)
            magic, n, _, t = struct.unpack(">iiif", f.read(16))  #struct：数值与二进制数据转化
            if magic != 1995 or n <= 9 or (times and n != natoms):
                raise ValueError(f"invalid XTC header at byte {pos}")
            natoms = n
            #记录盒子
            f.seek(pos+52)
            if struct.unpack(">i", f.read(4))[0] != n:
                raise ValueError("XTC coordinate count mismatch")
            f.seek(pos+88)
            payload = struct.unpack(">i", f.read(4))[0]
            if payload <= 0:
                raise ValueError("invalid XTC payload")
            f.seek((payload+3)//4*4, 1)
            if f.tell() > size:
                raise ValueError("truncated XTC")
            times.append(t)
            if not full and len(times) == 2:
                break
    if len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("need at least two finite XTC times")
    dt = times[1]-times[0]
    expected = times[0] + dt*np.arange(len(times))
    if dt <= 0 or np.any(np.diff(times) <= 0) or not np.allclose(times, expected, atol=1e-4, rtol=2e-7):
        raise ValueError("XTC time reset or gap: prepare a continuous trajectory first")
    return dict(natoms=natoms, first_ps=times[0], dt_ps=dt, frames=len(times) if full else None)


def hills(path, config, full):
    #读取HILLS文件,检查格式是否正确
    last = None
    header = False
    resets = ties = n = 0
    with path.open() as f:
        for line in f:
            if line.startswith("#! FIELDS"):
                if line.split()[2:] != ["time", *XYZ, *["sigma_"+x for x in XYZ], "height", "biasf"]:
                    raise ValueError("unsupported HILLS format")
                header = True
                continue
            if not line.strip() or line.startswith("#"):
                continue
            if not header:
                raise ValueError("missing HILLS header")
            values = list(map(float, line.split()))
            if (len(values) != 9 or not all(map(math.isfinite, values))
                    or abs(values[-1]-config["biasfactor"]) > 1e-6
                    or any(abs(a-b) > 1e-6 for a, b in zip(values[4:7], config["sigma"]))):
                raise ValueError(f"inconsistent HILLS record {n+1}")
            t = values[0]
            if last is not None:
                resets += t < last
                ties += t == last
            last = t
            n += 1
            if not full:
                break
    if not n:
        raise ValueError("empty HILLS")
    return dict(records=n, resets=resets, repeats=ties) if full else None
'''
if __name__ == "__main__":
    folder = Path(".")
    # 读取三维参考自由能面
    axes,fes = reference(folder / "fes.dat")
    # 获取模拟参数和重加权输入文件内容
    cfg, driver = settings(folder, axes)
    # 检查XTC轨迹
    tr = trajectory(folder / "nvtall.xtc", full=True)
    # 检查mcfile
    mc_blocks = masses(folder / "mcfile", tr["natoms"])
    # 检查HILLS文件
    hist = hills(folder / "HILLS", cfg, full=True)
    # 输出结果
    print("========== FES ==========")
    print(fes.shape)
    print("========== SETTINGS ==========")
    print(cfg)
    print("========== TRAJECTORY ==========")
    print(tr)
    print("========== MCFILE ==========")
    print(mc_blocks)
    print("========== HILLS ==========")
    print(hist)
    print("========== PLUMED DRIVER ==========")
    print(driver)
'''

