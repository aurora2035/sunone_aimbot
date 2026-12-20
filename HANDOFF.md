# HANDOFF — sunone_aimbot 精度/稳定性优化

更新时间：2026-12-20  
工作目录：`F:\code\sunone_aimbot`  
基线提交：`408990e`（`main`）  
回滚点：分支 `backup/pre-aim-optimization`（标签 `backup-pre-aim-optimization`）指向基线提交。

---

## 1. 问题诊断与本轮完整修复

### 1.1 上一版重写遗留的隐患（已全部定位并修复）

1. **未按瞄准键时 `pending_x/y` 滚雪球 + 人类甩枪污染速度估计（严重）**：
   - 旧实现：`logic/mouse.py` 在未按 `hotkey_targeting` 时仍调用 `controller.process()`，再通过 `rollback_camera()` 把整数移动加回 `pending_x/y`，导致未开瞄时 `pending_x` 无限累积；同时把人类自己甩鼠标的位移算进目标速度。
   - 已修复：`AimController.process(..., active=...)` 在 `active=False` 时清空瞬态残差与速度历史（保留学到的输入延迟），`FrameParser` 与 `MouseThread` 同步传入 `aim_active`。
2. **`AimController` 在延迟链路下的双发/过冲与高帧率抖动**：
   - 旧实现：假设每次发出的移动在下一帧立刻生效，未区分帧采集时间 `cap_time` 与鼠标发送时间 `sent_time`；在 144Hz 或游戏输入延迟 ≥ 1 帧（如 12–18ms）时反复双发并触发极限环震荡；`aim_smoothing` 随帧率变化。
   - 已修复：引入带时间戳的发送账本（Smith Predictor / in-flight 补偿）与大跳跃自校准输入延迟（`aim_input_lag_ms`，默认 8ms，仅在显著阶跃时自适应），将 `frame_age = sent_time - cap_time` 计入预测提前量；加入**速度前馈（velocity feedforward）+ 60Hz 归一化比例增益 + 无风up 亚计数残差**，并用自适应 One-Euro 滤波与噪声门限抑制静态 YOLO 框抖动。
3. **`prediction_max_offset_deg` 错限幅了静止目标角度**：
   - 旧实现：把总角度 `angle + vel * horizon` 截断到 `prediction_max_offset_deg`，导致偏离中心较远的静止目标也被强行截断。
   - 已修复：只对预测提前量 `lead = vel * horizon` 限幅，静止目标保持全量角度误差。
4. **`TargetSelector` 置信度加分符号写反 & 头/身反复跳变**：
   - 旧实现：`score = dist + conf_bonus ...`（求 `min`），把高置信度当成惩罚、低置信度当成奖励；同时同一玩家同时生成 `body` 和 `head` 候选并共享 `track_id`，偶发漏检头部 1 帧时准星猛掉到胸口并产生反向垂直速度尖峰。
   - 已修复：修正为 `- conf_bonus`；有附着头部且开启爆头优先时不再同时放出竞争的 `body` 候选；增加 **180ms 头部相对锚点记忆（`aim_head_hold_ms`）** 扛住 1–3 帧头部漏检；`target_key` 区分 `(track_id, aim_part)`；接入 `mouse_lock_target`、`aim_tracker_required` 与同类重复框抑制（NMS）。
5. **`SimpleTracker` 丢 ID & 未接入配置**：
   - 旧实现：`_predict()` 为空桩；`iou < 0.25` 直接丢跟踪，OW2 快速左右横移与小尺寸头框频繁断 ID；`aim_track_max_gap_ms` 未接入。
   - 已修复：实现常速框预测 + 预测框关联 + 尺寸比门控 + 中心距离回退（对小头框设最小门限 `min_gate_px=28`），接入 `aim_track_max_gap_ms`。
6. **CS2 / OW2 档案与拉伸比例**：
   - 旧实现：`aim_game_profile` 默认 `custom`（对 OW2 慢 3.33 倍），缺少中文窗口标题兜底，UI 下拉框缺失 `auto` 及 CS2/OW2 独立参数，未支持 CS2 4:3 拉伸。
   - 已修复：默认 `aim_game_profile = auto`；`game_profiles.py` 优先匹配进程名（`cs2.exe` / `overwatch.exe`，避免浏览器标签误触发），受限权限下回退中英文窗口标题（含 `守望先锋` / `反恐精英`）；新增 `aim_cs2_aspect`（支持 `auto` / `4:3` / `16:10` / `16:9`）；Helper UI 补齐全部选项。
7. **Windows DPI 缩放、Capture 线程唤醒、Shooting 竞态与调试绘制**：
   - `logic/platform.py` 与 `run.py` 启动即开启 Per-Monitor V2 DPI 感知（实测本机为 2560x1440），避免系统缩放下宽高错配。
   - `logic/capture.py` 用 `threading.Condition` 替代轮询 `sleep(0.0005)`；接入 `bettercam_max_buffer_len` 与 `capture_publish_mode`；`capture_fps_estimate()` 加锁并处理过期时间戳；BetterCam 空帧加 1ms 休眠防空转占满单核；补充 Win32 `GetSystemMetrics` 兜底。
   - `logic/frame_parser.py` 与 `run.py` 统一使用 `shooting.submit(False, False)`，消除异步开火线程被旧消息覆盖的竞态。
   - `logic/mouse.py` 对 `mouse_ghub` 做 `[-127, 127]` 分段发送防止 8-bit 符号溢出反转；`logic/arduino.py` 修复 X/Y 分段不等长时 `zip` 截断。
   - `logic/visual.py` 修复历史轨迹点重复叠加 `screen_x_center` 的偏移 bug。
   - `logic/config_schema.py` 拆出无 I/O 副作用的配置 schema，解决 `helper_api.py` 导入时受工作目录影响读写 `config.ini` 的问题。

### 1.2 本轮实战抗干扰、敌我区分、骨位精度与防误锁强化

1. **漏检宽限 + 前馈步长去重 + 游戏延迟隔离（消除掉帧重连抽搐与移动靶超前）**：
   - 修复 `logic/frame_parser.py` / `logic/mouse.py` 单帧漏检立即调用 `clear_target()` 清空速度与滤波状态的缺陷，新增 `aim_lost_grace_ms`（默认 `80ms`）窄丢帧保活窗口；同时 `logic/aim_engine.py` 保护 `dt_ema` 不受单次掉帧大间隔拉偏，并修正了 `ff_dt` 与 `horizon_s` 对半帧步长的双重叠加（60Hz 有延迟场景下匀速 HIT RMS 从 `0.56°` 降至 `0.17°`，ADAD HIT RMS 从 `0.93°` 降至 `0.46°`）。
   - `MouseThread` 按游戏档案隔离保存/恢复已自校准的 `est_lag_s`（`_lag_by_profile`），切换 CS2 与 OW2 时不再互相污染延迟估计。
2. **多目标锁定与切换状态机（`logic/target_selector.py`）**：
   - 新增 `aim_target_lock_mode`（`sticky` / `hard` / `nearest`）：`sticky` 模式下阻止邻近干扰目标抢锁，仅在玩家主动将准星拉近新目标核心圈时切火；`hard` 锁死当前目标直至超时消失。
   - 新增 `aim_switch_delay_ms`（默认 `120ms`）与 `aim_switch_max_radius`（默认 `0.35`）：原目标击杀/超出宽限消失后强制冷静等待并限制跨全屏暴力自动甩枪（松开热键或主动拉近目标即可重锁）。
3. **纯视觉敌我色过滤与持枪模型抑制（`logic/team_filter.py`）**：
   - 在不改动 `models/sunxds_0.8.0.pt` 权重（仅含 `player`/`head` 类）的前提下，从 `run.py` 传递圆形遮罩前的原始 `raw_image`，利用纯 NumPy HSV 对每个检测框的**头顶血条/名牌带 + 四周描边环**采样（避开胸腹衣服干扰）：
     - `aim_team_filter = auto` 在 OW2 下启用 `ow2_enemy_red`（亦支持紫/黄等色盲配置，过滤天蓝队友连同其附着头部框）；在 CS2 下启用 `cs2_ally_overhead`（过滤头顶带青绿/亮蓝队友三角标的对象，含纯蓝天空背景误判抑制）。
   - 默认开启 `aim_filter_viewmodel = true`，拦截贴近底边角且无附着头部的第一人称持枪模型框。
4. **精细锁头 / 仅打头推断 / 上半身锁定与 `bScope` 对齐**：
   - 新增 `aim_bone_mode`（`head_priority` / `head_only` / `upper_body`）、`aim_head_y_offset`（默认 `0.06`，向下微压入鼻梁眉心避开头盔/头发装饰边缘）与 `aim_head_fallback_y_offset`（默认 `0.38`，在 `head_only` 下远距漏检头框时从身框顶部回推头高）。
   - `_head_anchors` 加入角色宽高参考门控（`ref_bw/ref_bh`），避免抬枪/开臂瞬间框体变宽导致虚拟头点左右横跳。
   - 修复 `logic/mouse.py` 中 `bScope` 判定偏移：使用真实检测框中心 `box_x/box_y` 而非垂向偏移后的 `aim_y` 检查自动开火框。
5. **驱动降级显式告警与行为拟人化（`logic/ghub.py` / `logic/arduino.py` / `logic/aim_engine.py`）**：
   - `ghub_mouse.dll` 初始化失败时不再静默退化为易检测的 `SendInput`，而是输出明确警告；`ArduinoMouse` 移除 `exit()` 并增加低波特率（`< 57600`）卡顿告警。
   - 新增可选 `aim_humanize` / `aim_reaction_delay_ms` / `aim_humanize_jitter`（默认关闭，开启后添加起手反应延迟并在大角度甩枪阶段注入随接近衰减的微弧度扰动）。
6. **MAKCU (ESP32-S3 x2) 硬件驱动与罗技 G502 无线接入支持（`logic/makcu.py`）**：
   - 新增线程安全的 `MakcuMouse` 串口驱动：支持基于 `VID_1A86&PID_55D3`（CH343）的自动端口扫描与 `km.version()` 握手验证（跳过蓝牙串口），自动在 `4,000,000` / `115,200` 波特率间协商并兼容 V4 文本 `km.baud(4000000)` 与 V1–V3 二进制 `0xDE 0xAD 0x05 0x00 0xA5 ...` 升频，支持 16-bit 大位移 `km.move(dx,dy)` / 8-bit 兼容分段、`km.left(1/0)` 硬件点击、RX 缓冲区溢出清理、断线不退回 `SendInput` 并触发视角回滚、按冷启动/断线冷却自动重连，以及 `python -m logic.makcu` 一键联机自检 CLI。
   - 已接通 `logic/config_schema.py`、`logic/config_watcher.py`、`logic/mouse.py`、`logic/shooting.py`、`logic/checks.py`、`helper_api.py`（新增 `GET /api/makcu/ports`）、`helper_ui/src/App.jsx`、`config.ini` 与完整中文指南 [docs/MAKCU_G502_SETUP.md](docs/MAKCU_G502_SETUP.md)。

---

## 2. 验证状态

使用本机 Python 3.12（`C:\Users\aurora\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe`，含 NumPy）：

- `python -m unittest discover -s tests -v` → **28 项自动化测试全部通过**（覆盖上述闭环控制、多目标策略、纯视觉敌我与骨位对齐，以及 MAKCU CH343 端口筛选、V4/旧版固件波特率升频协商、16-bit/8-bit 位移封包、点击状态、热拔插断线不退回 `SendInput` 回滚及 Helper UI Schema 对齐）。
- `python -m compileall -q logic run.py helper_api.py tests` → **通过**。
- **尚未在本机执行**（因当前环境 Python 未安装 torch/ultralytics/cv2/mss/fastapi 等包，且未启动游戏）：`run_ai.bat` / `run_helper.bat` 首次建 `.venv` 并安装 CUDA PyTorch、实机 YOLO 推理与 CS2/OW2 游戏内实测、React UI `npm run build`。

---

## 3. OW2 与 CS2 实机使用/标定指南

`config.ini` 已保留原有全部设置，并补全了 `[Aim]` 与 `[Capture Methods]` 参数。实机启动前重点核对：

1. **按游戏分别填入真实游戏内灵敏度与 FOV**（`0.0` 表示沿用 `[Mouse] mouse_sensitivity = 3.0`）：
   - `aim_game_profile = auto`（按前台窗口自动切换，其它游戏回退 `custom`）
   - CS2：`aim_cs2_sensitivity`（填你 CS2 内的灵敏度）、`aim_cs2_horizontal_fov`（16:9 默认 `106.26`；4:3 拉伸设 `aim_cs2_aspect = 4:3` 自动用 `90.0`）
   - OW2：`aim_ow2_sensitivity`（填你 OW2 内的灵敏度）、`aim_ow2_horizontal_fov`（默认满 FOV 为 `103.0`）
2. **本机硬件性能建议**（检测到本机为 RTX 4090，2560x1440）：
   - 若实机稳帧后想进一步降低采样延迟，可在 `[Capture Methods]` 试着把 `capture_fps` 提到 `120` 或切到 `bettercam_capture = True`（`bettercam_max_buffer_len = 2~4`），并用 `helper_ui` Export 标签页将 `sunxds_0.8.0.pt` 导出为 TensorRT `.engine`。
3. **微调顺序**：
   - 先对靶场静止目标：若稳定滞后或偏短，微调对应游戏的 `counts_scale`；若微抖，微调 `aim_deadzone_deg`（默认 `0.025`°）或降低 `aim_smoothing`（默认 `0.65`）。
   - 再对横移靶：若跟不住，适当提高 `aim_prediction_scale`（默认 `1.0`）或降低 `aim_velocity_smoothing_ms`（默认 `35`）。
4. **多目标与敌我设置**：
   - 正式对局请把 `hideout_targets = False`（训练靶场图标仅练枪时开）。
   - 多人混战推荐 `aim_target_lock_mode = sticky`、`aim_switch_delay_ms = 120`、`aim_switch_max_radius = 0.35`；需要死锁单人可将 `mouse_lock_target = True` 或切换为 `hard`。
   - OW2 若使用色盲紫/黄轮廓，请将 `aim_team_filter` 改为 `ow2_enemy_purple` 或 `ow2_enemy_yellow`。
