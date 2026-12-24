# ML-FEF 脂质–蛋白窗口后处理

适合与本次 1-ala/2-fen 相同的固定膜、单条蛋白或多肽、三维 WTMetaD 窗口。先对各窗口独立重加权，完成后用 stitch 命令按照三维边缘自由能拼接。

## 使用

将 metad_lipid 目录放在服务器任一可读位置。在该代码目录中执行下面的命令。Python 3.9+，NumPy，绘图需 Matplotlib，重放需 PLUMED。服务器实测 Python 3.11、NumPy 2.3.1、PLUMED 2.8。无需 SciPy、TensorFlow 或重新运行 GROMACS 动力学。必要时通过 PYTHON 和 PLUMED_ENV 指定解释器和环境脚本。

```bash
root=/share/home/lcry/bq/1-metad/2-drug/ok/1-ala/2-fen

# 快速检查所有窗口，不写入结果，不提交作业
bash run.sh check "$root" --recursive

# 逐帧头和逐条 HILLS 检查，I/O 较大
bash run.sh check "$root/2-29-32" --deep

# 先提交一个窗口，在计算节点运行
bash submit.sh "$root/2-29-32" -- --degrees

# 确认首个结果后提交其他窗口，每个目录一个作业
bash submit.sh "$root"/{3-32-35,4-35-40,6-27.5-29} -- --degrees
```

提交脚本默认分区 computer，可设 PARTITION。运行前检查输出目录是否存在，重复分析请换 --tag。作业日志在各窗口的 lipid-fef-作业号.log。若已分配计算节点，可直接用下列命令，和上面的提交方式任选一种。

```bash
bash run.sh run "$root/2-29-32" --tag first --degrees
bash run.sh run "$root" --recursive --tag batch01 --degrees
```

### 从 30 ns 开始统计

已有 `lipid_fef/vectors.dat` 时，用 `analyze` 复用重放结果。以下示例保留 30 ns 这一帧及之后的所有帧，在新目录保存结果。

```bash
bash run.sh analyze "$root/2-29-32" --from-tag lipid_fef \
  --tag reweight_30ns --start-ns 30 --degrees

# 只分析 30 至 100 ns，并启用原有三维残差筛选
bash run.sh analyze "$root/2-29-32" --from-tag lipid_fef \
  --tag reweight_30_100ns --start-ns 30 --stop-ns 100 --delta-g 1 --degrees
```

`run` 和 `analyze` 都支持指定起止时间。按原轨迹的绝对时间筛选，包含两端。省略某端时一直取到该端的轨迹边界，两个参数都省略则使用整条轨迹。`--start-ns 30` 等价于 `--start-ps 30000`，结束时间可用 `--stop-ns` 或 `--stop-ps`。同一端只能指定一种单位。输出时间一律为 ps。可检查 `summary.json` 中的 `results.time_ps` 和 `results.selected_frames`。

时间范围用于选帧。权重在选中帧内重新归一化，三维带宽扫描、格点占用、六维核求和和诊断都只使用这些帧。仍从完整 HILLS 重放最终静态偏置，参考面仍由 `--reference` 指定。更改时间范围不截断偏置历史，也不自动生成参考面。

### 由三维自由能拼接窗口

各窗口完成后，在代码目录执行下列命令。也可直接调用 `python3 stitch.py`。本例远端为 d1.z = −40 Å。

```bash
bash run.sh stitch "$root" --tag lipid_fef --far-z -40 --out "$root/stitched_fef"
```

只检查 `root` 下的直接子目录。有 plumed.dat 或指定 tag 的子目录均视为待拼窗口。若窗口计算未完成、温度或 CV 定义不同、横向格点不一致、相邻区间有空隙或共用多层 z，程序会停止。按实际 z 从小到大排序，各窗口可以有不同的 Δz。缺省以 |z| 最大的外端点为零，两个外端点等距时必须指定 `--far-z`。已存在的输出目录不会覆盖。可用 `--no-plot` 省略绘图。

1. 从 `fes3d.dat` 第 4 列读取 G3。在每个 z 平面上计算 `F(z) = −RT ln[Δx Δy Σxy exp(−G3/RT)]`。能量单位为 kcal/mol，温度从 input.json 读取，使用 inputs.KB 的摩尔单位数值。按矩形求和包含 x 和 y 的两端，先减去层内最小值以稳定指数运算。此处不乘 Δz。
2. 在相邻窗口的公共层 z* 令 `s_next = s_prev + F_prev(z*) − F_next(z*)`，再从所有 s 中减去远端的拼接后 F。每个窗口所有格点只加同一个 s。这一步设定 F(z) 的零点。
3. 新版输出已同时减去带宽扫描第一名的 offset。拼接时 G3、G6 各加 s。对旧版 direct_gaussian 输出（有 G3_aligned、G6 原始列头，无零点元数据），G3 加 s，原始 G6 加 s−offset。新版会核对表头、summary.json 和带宽扫描记录，防止重复校正。原窗口数据保持不变。
4. 每个窗口的 `endfes6d.dat` 保持原来的顺序和筛选结果。合并时保留所有记录，在 summary.json 记录六维坐标的重复数。F(z) 的公共层只输出一次。交界面相等只约束一维边缘自由能，不能确保每个 x、y 或取向在交界面连续。各窗口角核未按体积归一化，不同带宽可能影响 6D 的跨窗可比性。需要定量解释时宜检查带宽敏感性及边界采样。

5. 拼接后从已筛选的六维表中取 z 等于远端的全部记录（绝对容差 1e-8 Å），对第七列等权求算术平均 μ。对所有窗口的六维数据统一执行 G6 ← G6 − μ，保持 G3 和 F(z) 不变。远端每个取向可有不同能量，只有平均值为零。若该层没有保留点则报错，不会替换为相邻层。summary.json 记录 far_G6_count、far_G6_mean_before、G6_global_add 和 far_G6_mean_after。

| 拼接输出 | 内容 |
|---|---|
| Fz.dat、Fz.png | z (Å) 和以远端为零的 F(z) (kcal/mol)，以及分窗口着色的曲线 |
| window_shifts.csv | 原始 F(z) 两端值、offset_3d、输入零点类型、六维拼接平移 G6_before_centering_add、全局平移 G6_global_add、直接加到各输入文件的总量 add_to_G3 和 add_to_input_G6、格点数、带宽与 3D 拟合 RMSE |
| junctions.csv | 相邻窗口公共 z 层两侧的 F(z) 及残差 |
| endfes6d_before_centering.dat | 已完成窗口拼接、尚未减去 μ 的保留点，使用原三维基准 |
| endfes6d.dat | 远端均值归零后的七列 x y z alpha beta gama G6，单位 Å、rad、kcal/mol |
| windows/窗口名/ | 每窗的原始及拼接 F(z)、已平移的 fes3d.dat、fes6d.dat 与 endfes6d.dat。fes3d.dat 参考列同步加 s，保持残差 |
| summary.json、SUCCESS | 端点、温度、窗口顺序、行数和完成标记 |

## 每个窗口的输入

- plumed.dat 需有 UNITS LENGTH=A ENERGY=kcal/mol、c1 和 v1 的 COM 数字原子列表、d1: DISTANCE ATOMS=c1,v1 COMPONENTS、单个固定 SIGMA 的 WTMetaD 和 HILLS。读取实际 TEMP，不把 310 K 写死。支持注释掉 WHOLEMOLECULES 的样例。定义不同或含特殊偏置时先核对适用性。
- 取向从 6D_reweight.dat、plumed_reweight6d.dat、plumed_reweight3d.dat 读取 dv1、dv2。冲突或缺失时拒绝猜测。可显式指定 --atoms 32 52 1，顺序为共用原点、第一向量终点、第二向量终点。三个编号必须不同并属于 c1。换蛋白后要核对相同物理锚点，尤其要检查复制过来的旧模板。
- nvtall.xtc 必须是时间连续、等间隔的完整体系轨迹。仅在明确是单段完整轨迹时才用 --xtc nvt.xtc。不要把续跑第一段误作完整轨迹。只检查 XTC 头无法发现所有损坏，重放时另核对实际输出帧数。
- mcfile 由 PLUMED DUMPMASSCHARGE 产生，需覆盖全部轨迹原子。可处理多次追加的相同记录块。逐块比较后在输出目录生成单块副本。程序不会为补齐文件启动 MD。
- fes.dat 需为对应窗口已有的三维 sum_hills 参考面，含 d1.x、d1.y、d1.z、file.free，允许后面有导数列。可用 --reference 指定别的文件名。取实际笛卡尔格点，拒绝坐标重复或缺失。需自行确保参考面来源、时间段和单位正确。

在四个已核对窗口中，c1 为 1–63，v1 为 64–7649，取向为 32→52 和 32→1。XY 为 [7,13]、[10,16] Å，位置网格均为 11×11×21。各窗口实际 z 范围如下。

| 窗口 | d1.z (Å) | mcfile 重复块数 |
|---|---|---|
| 2-29-32 | −32 到 −29 | 6 |
| 3-32-35 | −35 到 −32 | 6 |
| 4-35-40 | −40 到 −35 | 7 |
| 6-27.5-29 | −29 到 −27.5 | 15 |

## 计算约定和限制

1. PLUMED 使用原有 COM 和 d1 的方向，即膜质心减蛋白质心，保留原有周期映像处理。仅复制 HILLS 到独立输出目录，用 HEIGHT=0 和 RESTART=YES 重放最终静态偏置。重放成功后删除该临时副本。原轨迹、HILLS、旧 COLVER 和 fes.dat 不改动。生产重放可能耗时较长，建议在计算节点执行。
2. 采用最终偏置近似，w 正比于 exp(metad.bias/kBT)，减去最大对数权重后归一化。仅去除 metad 偏置，保留原有 rg 等墙势对采样分布的影响。没有重建历史瞬时 c(t)。HILLS 回退或重复会告警，--strict-history 可使该窗口直接失败。后处理无法修复已施加过的错误偏置。
3. 设 u=dv1、v=dv2，右手局部坐标 x′ 沿 u，z′ 沿 u×v。使用主动旋转 Rz(alpha) Rx(beta) Rz(gama)。n=z×z′，gama 用 atan2((n×u)·z′, n·u) 定号。极点固定 alpha=0，退化共线向量报错。旧脚本按 (n×u) 的全局 z 分量定号，在 beta>π/2 时可翻转符号。新旧角度文件不可直接混用。这个旋转约定和当前 ML-FEF-lipid/main_OpenMP.f90 的矩阵形式一致，仍需核对下游模型使用的局部坐标和旋转对象。
4. 在相同的三维参考格点上计算加权高斯 KDE。候选带宽都在同一组有限参考点上消去常数偏移，用 RMSE 选取。默认扫描 0.03、0.04、0.05、0.06、0.07、0.08、0.09、0.10、0.12、0.15、0.20、0.30 Å，各候选的三个空间宽度相同。`--bandwidth` 可指定自己的候选列表，也支持不同轴的宽度。短轨迹或采样稀疏时，极窄带宽可能触发 `zero KDE` 并中止扫描，此时可指定较宽的候选。在每个窗口中把选中的 (x,y,z) 带宽数值依次用于 (alpha,beta,gama)。例如三维选中 (0.07,0.07,0.07) Å 时，三个角宽均取 0.07 rad。三维 RMSE 只评价空间带宽，角宽需要另行检验。旧命令中的 --angle-bw 参数仍可传入，但不会覆盖扫描结果。GRID.dat 的 BANDWIDTH 与 summary.json 的 results.bandwidth_6d 记录实际六维带宽。网格间距超过核宽时会给出提示。
5. 六维自由能直接使用联合高斯核。每帧贡献为 w_i Kx Ky Kz Kα Kβ Kγ，w 在整段轨迹上归一化。默认 coordinate 下原始 G6_raw = −kBT ln(Σ_i w_i ∏_d K_d)，每个 K_d = exp[−(Δs_d/σ_d)²/2]。α、γ 使用最短周期差，β 在 [0,π] 的格子中心计算。代码在对数域求和，按六维贡献的误差上界跳过可忽略的项。没有按帧离散归一化角核，求核和时不依赖 G3。显式指定 --measure haar 时，对 G6 另加 kBT ln(Vβ N角)，Vβ 是单格的归一化旋转体积分数，N角 是总角格数。
6. 窗口内取 offset = mean(G3_raw − G_reference)，同时输出 G3 = G3_raw − offset 和 G6 = G6_raw − offset。各类 6D 文件、诊断表、图和稠密数组共用这一约定。summary.json 中 results.energy_zero 为 shared_3d_offset，results.offset_3d 为该 offset。--max-g 作用于已对齐、未拼接的 G6，使用旧阈值时须先减去对应 offset。特别是带宽小于网格间距时，离散角格求和不保证还原 G3。--delta-g 只筛选 |G3−参考|，不比较 G6 和 G3。位置占用只统计网格内的最近格点，网格外帧仍可通过 KDE 影响边界。默认保留至少 3 帧、格内 Kish ESS 至少 2 的有限能量节点。ESS 没有校正自相关。筛选后无数据时返回非零状态，保留诊断文件。
7. 不同窗口的偏移量只对各自参考面有效。用 stitch 命令确定公共自由能基准，跨窗口训练前检验分块稳定性、取向约定和采样覆盖。单次计算成功不代表自由能已收敛。

## 输出

默认在每个窗口下新建 lipid_fef/。已有同名目录不会被清空或覆盖。多窗口运行时单个失败会继续检查其余窗口，最终返回非零状态。

| 文件 | 内容 |
|---|---|
| input.json、plumed_reweight.dat、driver.log、vectors.dat | 输入快照、PLUMED 重放设置、日志和逐帧向量。analyze 复用源目录中的重放结果 |
| COLVER_REWEIGHT | time、d1.x、d1.y、d1.z、alpha、beta、gama、metad.bias |
| bandwidth_scan_summary.csv、fes3d.dat | 候选排名和已对齐三维结果，后者第 4 列是 G3，第 5 列是参考值 |
| GRID.dat、fes6d.dat | 网格配置和有实际占用的 6D 节点，含列头 |
| endfes6d.dat | 无表头七列 x y z alpha beta gama G，单位 Å、rad、kcal/mol |
| endfes6d_deg.dat | 指定 --degrees 时额外输出，只有三个角改为度 |
| diagnostics.dat | 每行一个已占用格点，前 10 列与原版相同，接着是三项核贡献诊断，末列 keep 表示是否通过筛选 |
| fes6d_full.npz | --dense 时保存完整 G6、G3、六条坐标轴和每个取向格的体积分数 |
| zg.png、summary.json、SUCCESS | z–G 散点图、统计和完成标记。--no-plot 关闭绘图。散点图不是一维 PMF |

### 如何读取 diagnostics.dat

令 qᵢ 为选中时间段内第 i 帧对指定格点的贡献，即 wᵢ 乘以六个方向高斯核的乘积。格点附近的帧即使被分配到其他格子也会计入。下列三项新增指标仅供诊断，不改变 `keep` 或 `endfes6d.dat` 的七列格式。

| 列号 | 列名 | 含义 |
|---|---|---|
| 8–10 | count、Kish_ESS、G3_minus_ref | 落入本格的帧数、这些帧的权重 ESS、三维残差 |
| 11 | kernel_ESS | (Σqᵢ)² / Σ(qᵢ²)，衡量六维核贡献的集中程度，未校正时间自相关 |
| 12 | max_contribution | max(qᵢ) / Σqᵢ，范围为 0 到 1 |
| 13 | max_contribution_time_ps | 最大贡献帧在原始轨迹中的绝对时间，单位 ps，并列时取最早的一帧 |
| 14 | keep | 1 为保留，0 为未保留。旧读取脚本请按列名或末列读取 |

`summary.json` 的 `results.retained_kernel_ess_ge_2` 和 `results.retained_max_contribution_gt_90pct` 分别统计已保留格点中核 ESS ≥ 2 的数量及单帧贡献超过 90% 的数量。

本地回归测试运行 `python3 -m unittest -v test_lipid test_stitch`。测试中的完整工作流使用模拟 driver。真实 PLUMED 小样本另做了检查，取 2-29-32 的前 80 帧和前 100 条 HILLS，仅供格式和数值验证，不作为物理结果。

参考 [PLUMED driver 质量和轨迹选项](https://www.plumed.org/doc-v2.9/user-doc/html/driver.html) 和 [PLUMED 2.8 METAD](https://www.plumed.org/doc-v2.8/user-doc/html/_m_e_t_a_d.html)。
