"""Weighted 3D position and direct 6D Gaussian kernel density estimates."""
import csv
import numpy as np
from inputs import KB, XYZ, VECTORS, table


def euler(u, v):
    """ZXZ rotation: x'=u/|u|, z'=normalize(u cross v), node=z cross z'."""
    #u,v为dv1和dv2,即多肽定义的两个向量，normal为法向量
    normal = np.cross(u, v)
    #计算法向量的模长
    norm = np.linalg.norm(normal, axis=1)
    #判断两个向量是否共线，共线则错误
    scale = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
    if np.any(norm <= 1e-10*scale):
        raise ValueError("degenerate orientation atoms: zero or collinear vectors")
    #法向量归一化
    normal /= norm[:, None]
    #交线向量node：np.colunm_stack实际上就是z轴与normal叉乘
    node = np.column_stack((-normal[:, 1], normal[:, 0], np.zeros(len(u))))
    #计算sinβ
    sinb = np.linalg.norm(node, axis=1)
    #处理β的奇异点，即z与z'反平行
    poles = sinb < 1e-10
    # At either pole choose alpha=0 and put the remaining rotation in gamma.
    node[poles] = (1, 0, 0)
    alpha = np.arctan2(node[:, 1], node[:, 0])
    beta = np.arctan2(sinb, normal[:, 2])
    gamma = np.arctan2((np.cross(node, u)*normal).sum(1), (node*u).sum(1))
    return np.column_stack((alpha, beta, gamma)), int(poles.sum())


def read_vectors(path, config, start, stop):
    #读取vectors.dat，计算欧拉角转化为xyzGαβγ
    arr = table(path, ["time"]+XYZ+VECTORS+["metad.bias"])
    if not np.isfinite(arr).all() or np.any(np.diff(arr[:, 0]) <= 0):
        raise ValueError("non-finite vectors/bias or non-increasing times")
    tr = config["trajectory"]
    if tr["frames"] != len(arr) or not np.allclose(arr[:, 0], np.arange(len(arr))*tr["dt_ps"],
                                                   atol=2e-5, rtol=1e-8):
        raise ValueError("driver output does not match XTC timing or frame count")
    arr[:, 0] += tr["first_ps"]
    arr = arr[(arr[:, 0] >= start) & (arr[:, 0] <= stop)]
    if not len(arr):
        raise ValueError("empty time selection")
    angles, poles = euler(arr[:, 4:7], arr[:, 7:10])
    return np.column_stack((arr[:, :4], angles, arr[:, -1])), poles


def ess(w):
    scaled = w/w.max()
    return float(scaled.sum()**2 / np.dot(scaled, scaled))


def log_gaussian(x, axis, width, periodic=False):
    #通过高斯核统计轨迹对格点的贡献：即K(s-si)=exp(-0.5*sum((s-si)/sigma)**2)
    d = x[:, None]-axis
    #处理角度的周期性
    if periodic:
        d = (d+np.pi) % (2*np.pi)-np.pi
    return -0.5*(d/width)**2


def gaussian(x, axis, width, periodic=False):
    return np.exp(log_gaussian(x, axis, width, periodic))


def kde3(xyz, w, axes, widths):
    # Factor the product kernel, keeping temporaries bounded even for long runs.
    nx, ny, nz = map(len, axes)
    hist = np.zeros((nx*ny, nz))
    for i in range(0, len(w), 4096):
        sl = slice(i, i+4096)
        #分别计算三个方向的核函数
        kx, ky, kz = [gaussian(col, a, s) for col, a, s in zip(xyz[sl].T, axes, widths)]
        xy = (kx[:, :, None]*ky[:, None, :]).reshape(len(kx), -1)
        #P=sum(w*KX*KY*KZ)
        hist += xy.T @ (w[sl, None]*kz)
    return hist.reshape(nx, ny, nz)


def scan(xyz, w, axes, ref, candidates, kt, out):
    #测试最佳的bandwidth，最终输出的是最好的bandwidth
    finite = np.isfinite(ref)
    scores = []
    best = None
    #尝试不同指定的bandwidth
    for bw in candidates:
        hist = kde3(xyz, w, axes, bw)
        if np.any(hist[finite] <= 0):
            raise ValueError(f"zero KDE at reference nodes for {bw}, increase bandwidth or sampling")
        with np.errstate(divide="ignore"):
            #根据计算的概率P计算G=-ktlnP
            g = -kt*np.log(hist)
        residual = g[finite]-ref[finite]  #将三维自由能和sum_hills对比，平移
        offset = residual.mean()  #记录偏移量
        rmse = float(np.sqrt(np.mean((residual-offset)**2)))
        scores.append((rmse, *bw, offset, int(finite.sum())))
        if best is None or rmse < best[0]:   #赋值rmse最小情况认为是最佳bw
            best = rmse, bw, g-offset, float(offset)
    with (out/"bandwidth_scan_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "rmse_after_offset", "bw_x", "bw_y", "bw_z", "offset", "common_points"])
        for rank, row in enumerate(sorted(scores, key=lambda row: row[0]), 1):
            writer.writerow([rank, *row])
    return best


def angular_grid(bins, measure):
    #给定欧拉角格点数，获得欧拉角的每个格点坐标
    a, b, c = bins
    axes = [np.arange(a)*2*np.pi/a-np.pi, (np.arange(b)+0.5)*np.pi/b,
            np.arange(c)*2*np.pi/c-np.pi]
    fraction = (np.full(b, 1/b) if measure == "coordinate" else
                -np.diff(np.cos(np.linspace(0, np.pi, b+1)))/2)
    return axes, fraction/(a*c)


def occupancy(pos, w, axes, bins):
    #统计每个格点的帧数
    valid = np.ones(len(pos), dtype=bool)
    indices = []
    #先判断COLVER中的cv是否在统计范围内，然后放到最近的格点中
    for x, a in zip(pos.T, axes):
        valid &= (x >= a[0]) & (x <= a[-1])
        indices.append(np.searchsorted((a[1:]+a[:-1])/2, x, side="right"))
    #确认角度的格点
    for j, n in enumerate(bins):
        x = pos[:, 3+j]
        if j == 1:   #beta角度
            idx = np.minimum(np.floor(x*n/np.pi).astype(int), n-1)
        else:
            idx = np.floor((x+np.pi)*n/(2*np.pi)+0.5).astype(int) % n
        indices.append(idx)
    if not valid.any():
        raise ValueError("no frames inside the reference grid")
    #汇总成六维格点编号
    shape = tuple(map(len, axes))+tuple(bins)
    #统计每个六维格点的帧数
    ids = np.ravel_multi_index(tuple(k[valid] for k in indices), shape)
    keys, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    sw = np.bincount(inverse, weights=w[valid])
    sw2 = np.bincount(inverse, weights=w[valid]**2)
    local = np.divide(sw**2, sw2, out=np.zeros_like(sw), where=sw2 > 0)
    return keys, counts, local, valid


def _joint_log_sum(log_xyz, angular, ids, shape, *, return_stats=False):
    """Sum q_i = w_i K6 in log space, optionally tracking per-node contributions."""
    ia, ib, ic = np.unravel_index(ids, shape)
    # log_xyz 已含 log(w)。先计算空间贡献较大的帧，再按六维总和判断能否忽略余项。
    # 因为每个角核 <= 1，所有省略项之和 <= N * exp(cut)。
    cut = log_xyz.max() - 96.
    margin = np.log(len(log_xyz)) - np.log(np.finfo(float).eps)
    result = np.full(len(ids), -np.inf)
    if return_stats:
        log_sum_sq = np.full(len(ids), -np.inf)
        log_max = np.full(len(ids), -np.inf)
        max_frame = np.full(len(ids), len(log_xyz), dtype=np.intp)
    pending = np.arange(len(ids))
    frames = np.flatnonzero(log_xyz >= cut)
    while len(pending):
        for s in range(0, len(frames), 1024):
            sel = frames[s:s+1024, None]
            for t in range(0, len(pending), 256):
                cols = pending[t:t+256]
                #K=wKXKYKZKAKBKC
                terms = log_xyz[sel] + angular[0][sel, ia[cols]]
                terms += angular[1][sel, ib[cols]]
                terms += angular[2][sel, ic[cols]]
                # 在对数域求和，避免窄核下 exp(-大数) 下溢后产生 log(0)。
                peak = terms.max(axis=0)
                scaled = np.exp(terms - peak)
                batch = peak + np.log(scaled.sum(axis=0))
                result[cols] = np.logaddexp(result[cols], batch)
                if return_stats:
                    # 与 G6 使用同一批 q_i，跨批次累加 sum(q_i^2)，不局限于落格帧。
                    batch_sq = 2*peak + np.log((scaled*scaled).sum(axis=0))
                    log_sum_sq[cols] = np.logaddexp(log_sum_sq[cols], batch_sq)
                    # 分批和补算时保留全段最大值，贡献相等时取最早一帧。
                    frame = sel[terms.argmax(axis=0), 0]
                    better = ((peak > log_max[cols]) |
                              ((peak == log_max[cols]) & (frame < max_frame[cols])))
                    log_max[cols[better]] = peak[better]
                    max_frame[cols[better]] = frame[better]
        pending = pending[result[pending] < cut + margin]
        if not len(pending):
            break
        # 已算部分是总和的下界。第二轮补齐到相对机器精度，避免仅按空间权重截断。
        lower = result[pending].min() - margin - 1.
        frames = np.flatnonzero((log_xyz < cut) & (log_xyz >= lower))
        cut = lower
    if return_stats:
        kernel_ess = np.exp(2*result - log_sum_sq)
        max_contribution = np.exp(log_max - result)
        return result, kernel_ess, max_contribution, max_frame
    return result


def kde6(pos, w, axes, bw, angles, kt, keys, dense, *, haar_volume=None, return_stats=False):
    """Direct 6D KDE. Optional ESS, peak fraction and frame index follow keys order."""
    xyz_shape = tuple(map(len, axes))
    shape = tuple(map(len, angles))
    nangle = int(np.prod(shape))
    # xyz 用 Å，三个角用 rad，沿用 scan 的三个带宽数值。只有 alpha、gamma 是周期角。
    logs = [log_gaussian(pos[:, d], a, bw[d % 3], d in (3, 5))
            for d, a in enumerate([*axes, *angles])]
    lx, ly, lz = logs[:3]
    with np.errstate(divide="ignore"):
        logw = np.log(w)
    if not np.isfinite(logw).any():
        raise ValueError("no positive frame weight")
    energies = np.empty(len(keys))
    if return_stats:
        kernel_ess = np.empty(len(keys))
        max_contribution = np.empty(len(keys))
        max_frame = np.empty(len(keys), dtype=np.intp)
    field = np.empty(xyz_shape + shape) if dense else None
    nodes = keys // nangle
    full_ids = np.arange(nangle) if dense else None
    for flat in (range(int(np.prod(xyz_shape))) if dense else np.unique(nodes)):
        i, j, k = np.unravel_index(flat, xyz_shape)
        lo, hi = np.searchsorted(nodes, [flat, flat+1])
        occupied = keys[lo:hi] % nangle
        ids = full_ids if dense else occupied
        #Kxyz=wKXKYKZ
        log_xyz = logw + lx[:, i] + ly[:, j] + lz[:, k]
        if return_stats and hi > lo:
            log_p6, neff, share, frame = _joint_log_sum(
                log_xyz, logs[3:], ids, shape, return_stats=True)
            pick = occupied if dense else slice(None)
            kernel_ess[lo:hi] = neff[pick]
            max_contribution[lo:hi] = share[pick]
            max_frame[lo:hi] = frame[pick]
        else:
            log_p6 = _joint_log_sum(log_xyz, logs[3:], ids, shape)
        g6 = -kt * log_p6
        if haar_volume is not None:
            # 仅显式指定 haar 时，把等角度坐标密度换算为相对旋转体积的密度。
            ib = (ids // shape[2]) % shape[1]
            g6 += kt * np.log(haar_volume[ib] * nangle)
        if dense:
            field[i, j, k] = g6.reshape(shape)
            energies[lo:hi] = g6[occupied]
        else:
            energies[lo:hi] = g6
    if return_stats:
        return energies, field, kernel_ess, max_contribution, max_frame
    return energies, field


def plot(out, data, xyz, ref, g3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ax[0].scatter(xyz[:, 2], ref.ravel(), s=5, label="sum_hills", alpha=.5)
    ax[0].scatter(xyz[:, 2], g3.ravel(), s=5, label="3D KDE", alpha=.5)
    ax[0].legend()
    ax[0].set_title("3D reference and aligned KDE")
    ax[1].scatter(data[:, 2], data[:, 6], s=5, alpha=.45)
    ax[1].set_title(f"Aligned 6D nodes (n={len(data)})")
    for a in ax:
        a.set(xlabel="d1.z (Å)", ylabel="G (kcal/mol)")
    fig.savefig(out/"zg.png", dpi=180)
    plt.close(fig)


def analyze(raw, config, axes, ref, out, args):
    arr, poles = read_vectors(raw, config, args.start_ps, args.stop_ps)
    np.savetxt(out/"COLVER_REWEIGHT", arr, fmt="%.12g", comments="#",
               header="! FIELDS time d1.x d1.y d1.z alpha beta gama metad.bias")
    kt = KB*config["temperature"]
    pos = arr[:, 1:7]
    logw = arr[:, -1]/kt
    #w = exp(βV)
    w = np.exp(logw-logw.max())
    w /= w.sum()
    #扫描最佳带宽
    rmse, bw, g3, offset = scan(pos[:, :3], w, axes, ref, args.bandwidth, kt, out)
    bandwidth_6d = list(bw) * 2
    xyz = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    #保存reweight计算的3d数据
    np.savetxt(out/"fes3d.dat", np.column_stack((xyz, g3.ravel(), ref.ravel())),
               header="d1.x d1.y d1.z G3_aligned G_reference", fmt="%.10g")
    #建角度格点并统计占据情况
    angles, volume = angular_grid(args.bins, args.measure)
    keys, counts, local, valid = occupancy(pos, w, axes, args.bins)
    #计算六维自由能
    g6, field, kernel_ess, max_contribution, max_frame = kde6(
        pos, w, axes, bw, angles, kt, keys, args.dense,
        haar_volume=volume if args.measure == "haar" else None, return_stats=True)
    # 与 G3 共用同一窗口的零点。角度项和各格点概率均不改变。
    g6 -= offset
    if field is not None:
        field -= offset
    max_contribution_time = arr[max_frame, 0]  # 原轨迹绝对时间，单位 ps
    all_axes = axes+angles
    ind = np.unravel_index(keys, tuple(map(len, all_axes)))
    data = np.column_stack([a[ix] for a, ix in zip(all_axes, ind)]+[g6])
    #对比sum_hills和reweight对3d的处理结果
    delta = (g3-ref)[ind[:3]]
    #加入筛选条件：格点内>3帧，能量差<1kcal/mol
    keep = (counts >= args.min_count) & (local >= args.min_ess) & np.isfinite(g6)
    if args.delta_g is not None:
        keep &= np.isfinite(delta) & (np.abs(delta) <= args.delta_g)
    if args.max_g is not None:
        keep &= g6 <= args.max_g
    np.savetxt(out/"fes6d.dat", data, fmt="%.10g",
               header="d1.x d1.y d1.z alpha beta gama G6_aligned (occupied nodes)")
    # 保持原有筛选条件和末列 keep，新指标仅用于诊断。
    np.savetxt(out/"diagnostics.dat", np.column_stack((
        data, counts, local, delta, kernel_ess, max_contribution, max_contribution_time, keep)),
        fmt="%.10g", header="x y z alpha beta gama G6 count Kish_ESS G3_minus_ref "
                           "kernel_ESS max_contribution max_contribution_time_ps keep")
    np.savetxt(out/"endfes6d.dat", data[keep], fmt="%.10f")
    if args.degrees:
        deg = data[keep].copy()
        deg[:, 3:6] = np.degrees(deg[:, 3:6])
        np.savetxt(out/"endfes6d_deg.dat", deg, fmt="%.10f")
    if args.dense:
        np.savez(out/"fes6d_full.npz", G6=field, G3=g3, volume_per_beta=volume,
                 **dict(zip(["x", "y", "z", "alpha", "beta", "gama"], all_axes)))
    with (out/"GRID.dat").open("w") as f:
        f.write("ARG=d1.x,d1.y,d1.z,alpha,beta,gama\n")
        for name, vals in [("GRID_MIN", [a[0] for a in axes]+[-np.pi, 0, -np.pi]),
                           ("GRID_MAX", [a[-1] for a in axes]+[np.pi]*3),
                           ("GRID_BIN", [len(a)-1 for a in axes]+list(args.bins)),
                           ("BANDWIDTH", bandwidth_6d)]:
            f.write(name+"="+",".join(map(str, vals))+"\n")
        f.write("BETA_POINTS=cell_centers\nPERIODIC=NO,NO,NO,YES,NO,YES\n")
        f.write("MEASURE="+args.measure+"\nKDE6=direct_gaussian\n")
    if not args.no_plot:
        plot(out, data[keep], xyz, ref, g3)
    warnings = []
    if not keep.any():
        warnings.append("No nodes passed the filters. Do not use empty output for training.")
    if np.any(np.array([a[1]-a[0] for a in all_axes]) > bandwidth_6d):
        warnings.append("Grid spacing exceeds kernel width on at least one axis. Test grid sensitivity.")
    if config["hills"]["resets"] or config["hills"]["repeats"]:
        warnings.append("HILLS times restart or repeat. Original dynamics require review.")
    return dict(selected_frames=len(w), time_ps=[float(arr[0, 0]), float(arr[-1, 0])],
                poles=poles, kish_ess=ess(w), max_weight=float(w.max()),
                inside_frames=int(valid.sum()), inside_weight=float(w[valid].sum()),
                inside_ess=ess(w[valid]) if w[valid].max() > 0 else None,
                bandwidth=list(bw), bandwidth_6d=bandwidth_6d,
                angle_bw_source="xyz", energy_zero="shared_3d_offset",
                offset_3d=offset,
                rmse=rmse, occupied=len(keys), retained=int(keep.sum()),
                retained_kernel_ess_ge_2=int(np.count_nonzero(keep & (kernel_ess >= 2))),
                retained_max_contribution_gt_90pct=int(np.count_nonzero(keep & (max_contribution > .9))),
                kde6_method="direct_gaussian", max_mass_error=None, warnings=warnings)
