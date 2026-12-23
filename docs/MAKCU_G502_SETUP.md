# MAKCU (ESP32-S3 x2) + 罗技 G502 无线版接入与调优指南

本指南针对 **MAKCU 双 ESP32-S3 HID 透传盒子 + 罗技 G502 无线版（Lightspeed / Hero）** 在 `sunone_aimbot` 下的接线、前置设置、串口调优、`config.ini` 参数及排错完整流程。

---

## 1. 硬件三口接线说明

MAKCU 盒体共提供三个物理 USB 接口，切勿插混：

```text
罗技 G502 Lightspeed 2.4G 接收器 ──> [ USB 3 (外设输入口 / Host) ]
                                            │
                                     MAKCU 双 ESP32-S3
                                      ┌─────┴─────┐
游戏主机 USB 口 (HID 鼠标) <── [ USB 1 ]         [ USB 2 (CH343 串口) ] ──> 本机或推理副机 USB 口
```

* **`USB 1`（靠主按钮侧，HID 输出端）**：直接插**游戏主机主板背部 USB 口**（避免接无源扩展坞）。Windows 下只会被识别为标准 USB 鼠标。
* **`USB 2`（CH343 串口通信端）**：
  * **单机运行**：插到同一台电脑的另一个主板 USB 口。
  * **双机运行**：插到负责跑 AI 推理的副机 USB 口（副机用采集卡获取主屏画面，通过 `USB2` 发送移动/开火指令，游戏主机 0 串口/0 脚本运行）。
* **`USB 3`（外设输入端）**：插 **G502 Lightspeed 的 2.4GHz 无线接收器**（可用罗技原盒附带的桌面延长线底座把接收器拉近鼠标本体，底座另一头插进 MAKCU 的 `USB 3`）。

---

## 2. 罗技 G502 无线版前置准备（插盒前必做）

把 2.4G 接收器插到 MAKCU 的 `USB 3` 后，游戏主机直接识别的是 MAKCU 透传出的 HID 端点，**Logitech G HUB 通常不再能直接管理接收器参数**。因此**务必先将接收器直插电脑**完成以下步骤：

1. 打开 Logitech G HUB，进入 G502 无线版设置页面。
2. **锁定轮询率（Report Rate）为 `1000 Hz`**（若使用支持更高回报率的固件/新版无线接收器，请**降回 1000 Hz**；双 ESP32-S3 为 Full-Speed USB，超过 1000 Hz 易出现丢包或卡顿）。
3. **开启「板载内存模式（On-Board Memory Mode）」**，把当前配置文件写入板载槽位：
   * 固定常用的 **DPI**（例如与当前 [config.ini](../config.ini) 中 `mouse_dpi = 1100` 对齐）。
   * 取消/禁用平时不用的误触 DPI 切换档位（如顺手切了 DPI 却没改 `config.ini`，自瞄换算比例会直接错位）。
   * 关闭“提升指针精确度”（Windows 鼠标加速），保证 `1:1` 线性角位移换算。
4. 写入完成后可关闭或卸载常驻冲突脚本，再把 G502 接收器拔下来插进 MAKCU 的 **`USB 3`**，验证手动移动鼠标与侧键/滚轮完全正常。

---

## 3. CH343 串口驱动、COM 编号与 HID 伪装

### 3.1 检查 CH343 串口号（建议调至 COM1–COM9）
1. 插上 `USB 2` 后打开 Windows **设备管理器 -> 端口 (COM 和 LPT)**。
2. 正常会看到类似 `USB-Enhanced-SERIAL CH343 (COMx)`（硬件 ID 通常为 `VID_1A86&PID_55D3`）。若显示黄色感叹号或未知设备，请先安装沁恒官方 `CH343SER` 串口驱动。
3. 如果分配到的端口号大于等于 **`COM10`**（例如 `COM12`）：右键该端口 -> **属性 -> 端口设置 -> 高级 -> COM 端口号**，改到一个空闲的 **`COM1 ~ COM9`** 口，确定后重新拔插生效。
4. 运行 `sunone_aimbot` 期间，**不要**在后台同时打开 MAKCU 上位机助手或其它串口助手（同一串口同时只能被一个进程打开）。

### 3.2 HID 设备信息伪装建议（Spoof）
* 若需要更自然的设备管理器身份，可使用 MAKCU 官方刷机/配置工具为 `USB 1` 设置与桌面上真实鼠标一致的硬件标识（Vendor ID / Product ID / 产品字符串）。
* **实操取真实值方法**：把 G502 无线接收器**直插一次电脑** -> 打开设备管理器 -> **鼠标和其他指针设备 / 人体学输入设备** -> 找到对应的罗技 HID 设备 -> 属性 -> **详细信息 -> 硬件 ID**，抄录上面真实的 `VID_046D&PID_xxxx`（不同批次的 Lightspeed Receiver / G502 PID 可能不同，以自己手上这只实测读出的为准）。
* 注意把鼠标本地硬件伪装和固件升级操作在副机或进游戏前完成，不要在游戏运行中热刷固件。

### 3.3 波特率说明（4,000,000 vs 115,200）
* MAKCU V4 固件默认运行在 **4,000,000 bps (4M)**；V1–V3 旧版固件通电初始可能处于 **115,200 bps**。
* 本项目的 [logic/makcu.py](../logic/makcu.py) 会在开启 `makcu_auto_baud = True` 时自动协商：
  1. 先尝试 `4000000` 发送 `km.version()` 握手；
  2. 若无响应，自动切到 `115200` 探测，并通过 V4 文本命令 `km.baud(4000000)` 或 V1–V3 二进制帧（`DE AD 05 00 A5 00 09 3D 00`）自动升到 `4,000,000` bps；
  3. 若当前固件锁定在 `115200` 不支持软件升频，会安全保留 `115200` 并打印警告提示。
* 手动物理切换模式（备用）：2 秒内连续快速按 4 次按键（或按住 `USB1` 侧按键约 1 秒后观察 LED：**闪烁 4 次 = 4M，闪烁 1 次 = 115200**）。

---

## 4. 本软件一键启动、按键录入与连接验证（不启动游戏先测通道）

安装好依赖并插好 MAKCU 后，可以直接使用根目录的脚本完成通道测试、侧键录入与一键启动：

```powershell
# 1. 一键测试 MAKCU 串口握手 + 10x10 像素闭合方框移动（确认桌面指针回原点）
.\run_makcu.bat --test-move

# 2. 录制鼠标侧键或键盘热键（按一次鼠标任意侧键/宏键，自动识别 VK 并写入 config.ini）
.\record_hotkey.bat

# 3. 硬件 preflight 自检（不启动主循环）
.\run_makcu.bat --check

# 4. 一键切换为 MAKCU 硬件通道并启动主程序
.\run_makcu.bat
```

或使用底层诊断 CLI 指定端口：

```powershell
.\.venv\Scripts\python.exe -m logic.makcu --port COM3 --baudrate 4000000 --test-move
```

正常输出会显示 `OK: Connected port=COMx baud=4000000 version=km.MAKCU`。若桌面指针跟着画了一个极小闭合正方形，说明鼠标硬件通信链已 100% 打通。

> **关于按键触发模式**：默认 `mouse_auto_aim = False`，即关闭持续自动锁（仅显示检测状态），**按住 `hotkey_lock_track`（默认 `X1MouseButton` 后侧键）时单目标强锁不乱跳，松开立刻停止锁定**。不确定鼠标侧键名称时，直接双击 `record_hotkey.bat` 按一下你要用的侧键即可自动写入。

---

## 5. `config.ini` 与 Helper 面板配置说明

在 [config.ini](../config.ini)（或通过 `run_helper.bat` 打开 Helper UI 的 `Config -> Mouse / Shooting / MAKCU / Arduino`）配置如下：

### 5.1 必改开关（互斥检查）
同时**只允许启用一种鼠标移动方式**（开启两个会在启动自检阶段报错停止）：

```ini
[Mouse]
mouse_dpi = 1100
mouse_sensitivity = 3.0
mouse_ghub = False
mouse_rzr = False

[Arduino]
arduino_move = False
arduino_shoot = False

[Makcu]
makcu_move = True
makcu_shoot = True
makcu_port = COM5
makcu_baudrate = 115200
makcu_auto_baud = True
makcu_line_ending = auto
makcu_16_bit_mouse = True
makcu_human_curve = False
makcu_reconnect = True
```

> **重要**：如果你不开自动开火（只自己手动按左键），也可以设 `makcu_shoot = False`；一旦开启 `[Shooting] auto_shoot = True` 或 `triggerbot = True`，务必把 `makcu_shoot = True` 一并打开，避免“移动走硬件、点击走软件 API”。

### 5.2 各字段说明

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `makcu_move` | `False` | 启用后通过 `km.move()` 经硬件盒输出位移；断开连接时不静默退回 `SendInput`（直接暂停移动并回滚控制器视角记录）。 |
| `makcu_shoot` | `False` | 启用后通过 `km.left(1)` / `km.left(0)` 发送硬件左键点击。 |
| `makcu_port` | `auto` | 默认优先按 VID `0x1A86:0x55D3` (`CH343`) 识别并发 `km.version()` 握手验证，自动跳过蓝牙串口；也可填死如 `COM3`。 |
| `makcu_baudrate` | `4000000` | 推荐 `4000000`（单条位移传输约 ~40μs）；旧版固件可改 `115200`。 |
| `makcu_auto_baud` | `True` | 允许驱动在 `4000000` 与 `115200` 间自动试探握手并尝试升级到目标波特率。 |
| `makcu_line_ending` | `auto` | 默认 `\r\n`（V4 标准），极个别定制固件需要 `\r` 或 `\n` 时可改 `cr` / `lf`。 |
| `makcu_16_bit_mouse` | `True` | 开启后单次允许发送 `[-32767, 32767]` 整帧偏移，无需拆包；若遇不兼容的第三方固件可改为 `False` 自动拆成 `[-127, 127]`。 |
| `makcu_human_curve` | `False` | 建议保持 **`False`**。项目自身的 [logic/aim_engine.py](../logic/aim_engine.py) 已经在每帧闭环滤波+预测；再叠盒子内部多步插补反而会让跟枪产生额外相位滞后。 |
| `makcu_reconnect` | `True` | 遇 USB 瞬断或休眠唤醒丢口时自动按节流冷却尝试重连。 |

### 5.3 实战推荐调优参数（CS2 / OW2）
* **正式对局前关掉靶场框与调试窗**：
  * `[Aim] hideout_targets = False`
  * `[overlay] show_overlay = False`
  * `[Debug window] show_window = False`
* **按游戏分别填入游戏内真实灵敏度**（`mouse_dpi` 保持和 G502 板载 DPI 完全一致）：
  * `[Aim] aim_game_profile = auto`
  * `[Aim] aim_cs2_sensitivity = <CS2 内灵敏度>`（4:3 拉伸开 `aim_cs2_aspect = 4:3`）
  * `[Aim] aim_ow2_sensitivity = <OW2 内灵敏度>`
* **降低行为检测风险**：
  * `aim_target_lock_mode = sticky`、`aim_switch_delay_ms = 120.0`、`aim_switch_max_radius = 0.35`
  * 若需要更自然轨迹，可打开 `aim_humanize = true`、`aim_reaction_delay_ms = 35.0`、`aim_humanize_jitter = 0.15`。

---

## 6. 常见故障排错表

| 现象 | 可能原因 | 处理方法 |
| :--- | :--- | :--- |
| 日志报错 `No MAKCU/CH343 serial port detected` | 错插了 `USB 1`/`USB 3`、未装 CH343 驱动、或被 MAKCU 助手占用 | 确认电脑连接的是 **`USB 2`**；在设备管理器检查 `CH343 (COMx)` 是否就绪并改到 `COM1-COM9`；关闭其他占用串口的程序。 |
| 连接成功但鼠标完全不移动 | 插错了 `USB 1`（比如插了两根串口线但游戏机没插 `USB 1`）或 `mouse_ghub/arduino_move` 未关 | 核对 `USB 1` 已插在游戏主机；确认 `config.ini` 中仅 `makcu_move = True`、其余全为 `False`；先跑 `.venv\Scripts\python.exe -m logic.makcu --test-move`。 |
| 甩枪幅度翻倍或特别慢 | G502 在插盒后误触 DPI 按键、或开了 Windows 鼠标加速 | 直插电脑用 G HUB 把板载 DPI 锁定单一档位，并关闭系统指针加速；核对 `[Mouse] mouse_dpi` 与板载 DPI 一致。 |
| G502 无线偶发丢帧/断连 | 接收器设了 >1000Hz 回报率、或插在易受主板 USB 3.0 干扰的口 | G HUB 锁死 **1000 Hz** 并写入板载内存；用罗技延长线将接收器引离机箱并远离 USB 3.0 硬盘口，接入 MAKCU `USB 3`。 |
| 程序日志出现 `Warning: Port COMxx is >= COM10` | 某些系统串口号偏高 | 打开设备管理器把 CH343 端口重映射为 `COM3~COM9`。 |
