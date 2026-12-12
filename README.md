# iPhone Agent V2 —— 让视觉模型操作真机 iPhone

一个本地服务：Mac 通过 **AirPlay（UxPlay）** 拿到 iPhone 实时画面，把截图交给视觉语言模型，模型输出一个动作，Mac 再通过 **ESP32-S3 USB HID 桥**（板子对 iPhone 伪装成鼠标/键盘）把动作执行掉，然后截图验证结果。

和上游 [esp32-iphone-agent](https://github.com/onehumanbeing/esp32-iphone-agent) 的 legacy Python agent 相比，这是重写后的第二代：双模型（planner + actor）、参数化动作协议、显式任务状态机、单步屏幕变化校验。

```
 iPhone ──AirPlay 镜像──▶ Mac (UxPlay) ──JPEG 帧──▶ Agent (FastAPI)
    ▲                                                     │
    │ USB HID（鼠标/键盘）                                 │ 截图 + 任务
    └──────── ESP32-S3 板 ◀──USB 串口，或 Wi-Fi TCP 7300──┘
                                                          │
                                        DeepSeek / 任意 OpenAI 兼容视觉模型
```

## 当前状态（2026-11-18）

| 能力 | 状态 | 依据 / 位置 |
| --- | --- | --- |
| AirPlay 实时取画面 | 可用 | `server/hidagent/screen.py`，UxPlay + GStreamer `fdsink`，进程退出自动重启 |
| DeepSeek 接入 | 可用 | `llm.py` 走 OpenAI 兼容 `/chat/completions`；`agent.py` 规划/执行两个角色可分别配模型 |
| USB HID 鼠标 + 键盘 | 实机可用 | 固件侧，`device.py` 的协议对端；**固件源码不在本仓库** |
| 精确点击 `aim=True` | 实机可用 | `phone.py` 闭环：从角落出发 → 找指针 → 修正，最多 3 轮再点击；iPhone 11 网格实测 15/18 点误差 ≤ 0.01（底部 Dock 行找不到指针） |
| 回主屏 `home` | 实机可用 | 程序定位 AssistiveTouch 悬浮按钮后原地双击（手机设「轻点两下 = 主屏幕」），约 6 秒；`agent.py` 的 `_home` |
| 按名称点击 `tapon` | 实机可用 | 模型只描述目标（`tapon General row`），程序单独定位再点；离线 35/37 命中，模型自报坐标 22/37 |
| 键盘 `press` | 实机可用 | `press 1 2 8 × 3 7 =`：按标签逐键定位后依次点击，没生效的数字键补点；计算器任务实机通过 |
| Spotlight 搜英文 App 名 | 实机可用 | `apps.py` 中英映射表（含本机第三方 App），按任务提示给规划/执行模型；Spotlight 打开即可输入 |
| 连续多步任务 | 实机多次通过 | `tools/regress.py` 跑 `tools/tasks.json`：settings-chain 87–142 秒、calculator 80 秒；另 6 个任务尚无结果，**非可靠性基准** |
| XMC Flash `0x207018` 启动修复 | 单板实验性通过 | 不在本仓库：见 [esp32s3-xmc-flash-fix](https://github.com/liang-zs/esp32s3-xmc-flash-fix)，ESP-IDF v5.5.5 bootloader 补丁，5/5 冷启动 + `0x900000` 回读一致 |

"实机可用"指在本人一台 iPhone 上人工确认过；没有自动化回归，也不代表换设备/换系统版本仍然成立。

## 目录结构

```
server/                 第二代服务端（本仓库主体）
  hidagent/
    app.py              FastAPI：Web UI + /api/* 控制接口 + 设备接入
    agent.py            see-think-act 循环：planner 出计划，actor 每步一个动作；暂停求助
    prompts.py          所有给模型的提示词和单问题（改措辞前先离线回放）
    commands.py         actor 回复格式：DO 行 → 动作，计划拆步，动作的几何
    locate.py           对当前帧的快问：某物在哪、悬浮球在不在、是不是主屏
    home.py             经 AssistiveTouch 回主屏，记住悬浮球位置
    keyboard.py         看着键盘切拼音/英文，按标签按键盘键
    errors.py           循环捕获的异常：GiveUp / BlindError / LandscapeError
    webauth.py          网页控制台口令（WEB_TOKEN）
    phone.py            标定、aim 补偿、tap/swipe/type/key/scroll 等高层手势
    device.py           ESP32 板的 TCP 链路：单命令串行、超时、心跳保活
    screen.py           UxPlay 接收端，维护最新 JPEG 帧
    vision.py           帧间变化检测、指针定位
    llm.py              OpenAI 兼容客户端（环境变量配 base_url/model/key）
    task_state.py       任务状态机：OBSERVE/PLAN/ACT/VERIFY/RECOVER/SUCCESS/FAILED
    static/             Web 控制台（index.html + app.js + i18n）
  tests/                pytest：agent 解析、device 协议、llm、vision
iphone-agent/           给上游 legacy 分支用的补丁安装器（旧代，与本仓库的 server/ 无关）
  apply_agent_improvements.py   AST 级替换 ACTOR_PROMPT / PLANNER_PROMPT，并把 tap 改成 aim=True
  actor_prompt.txt             补丁后的 actor prompt
```

注意 `iphone-agent/` 和 `server/` 是**两代东西**：前者改的是 `~/esp32-iphone-agent/server/hidagent/agent.py`（上游遗留代码），后者是本仓库自己的实现。不要把安装器跑在 `server/` 上。

## 快速开始

前置条件：iPhone 系统语言为英文；已开启 AssistiveTouch，「自定操作」设为**单点 = 打开菜单、轻点两下 = 主屏幕、长按 = 无**（长按别设锁屏：锁屏后 USB 挂起，agent 就动不了）；「全键盘控制」保持**关闭**（开着时空格被它当作「激活」，拼音候选无法用空格确认）；已添加「简体拼音」键盘；Mac 已装 [UxPlay](https://github.com/FDH2/UxPlay)；ESP32-S3 板的原生 USB 口接 iPhone，**另一个口接 Mac 或充电头供电**（iPhone 11 带不动开着 Wi-Fi 的板子：红绿灯一秒一闪、反复上电重启，网页的「开始」一直是灰的）。板子已烧 HID 桥固件，并用下面两种方式之一连到 Mac：

- **USB 串口（推荐，不依赖网络）**：板子的原生 USB 口接 iPhone，另一个 UART 口（USB 转串口芯片那个）接 Mac；`.env` 设 `DEVICE_SERIAL=auto`。需要 `serial-link` 分支或之后的固件。这样只剩 AirPlay 需要手机和 Mac 在同一网络（同一个 Wi-Fi 或同一个热点都行，但开了「客户端隔离」的公共网络不行）。
- **Wi-Fi**：`secrets.h` 的 `WIFI_NETWORKS` 可写多个网络（家里 Wi-Fi、手机热点……，只支持 2.4 GHz），板子加入范围内排在最前的那个。Mac 每秒在局域网广播 `hidagent 7300`（UDP 7301），板子据此找到 Mac，不用写死 IP；换网络不用重烧。广播谁都能发，所以板子连上后会发一个随机数，服务器必须用共享密钥 `LINK_KEY`（`secrets.h` 和 `.env` 里同一个值）算出 HMAC 回答，否则板子挂断并一分钟内不理这个地址。没设 `LINK_KEY` 时不做发现，只连 `SERVER_HOST`。连上某个网络 20 秒还没找到 Mac（或者连不上），板子就换下一个，所以它会跟着 Mac 走。Mac 的 Wi-Fi 要用「使用 DHCP」，不能手动固定 IP（固定成家里的 192.168.0.4 时，连热点就只有 IPv6，板子找不到它）。手机、Mac、板子三者要在同一个网络里，开了「客户端隔离」的公共网络不行。已在 iPhone 热点上验证：板子从家里 Wi-Fi 自动换到热点，通过密钥校验后连上。

```bash
cd server
cp .env.example .env      # 填 LLM_BASE_URL / LLM_MODEL / LLM_API_KEY
uv run --env-file .env python -m hidagent
# 或已有虚拟环境：.venv/bin/python -m hidagent
```

然后打开 <http://127.0.0.1:8890>：

1. iPhone 控制中心 → 屏幕镜像 → 选 `iPhone Agent`（名字由 `AIRPLAY_NAME` 决定），画面应出现在网页里。
2. 点"校准"：服务会让指针经过若干点，你在画面上确认指针实际落点，生成 `calibration.json`。
3. 输入任务（如"打开备忘录，新建一条记录 hello"），点运行。每步的截图、模型思考、动作耗时都会出现在时间线里。

常用环境变量：

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `PORT` | `8890` | Web UI 端口 |
| `DEVICE_PORT` | `7300` | ESP32 板反向连接的端口 |
| `WEB_TOKEN` | — | 网页控制台的访问口令：从别的设备（如手机浏览器）打开要先输口令，之后记住 30 天；本机（127.0.0.1）免口令，脚本可带 `Authorization: Bearer <口令>`；同一地址连错 5 次锁 1 分钟 |
| `LINK_KEY` | — | 与固件 `secrets.h` 相同的随机串：开启 Wi-Fi 自动发现（UDP 7301 广播）并校验板子连的是这台 Mac |
| `DEVICE_SERIAL` | — | 板子走 USB 串口：串口路径（如 `/dev/cu.usbserial-110`），或 `auto` 自动找（CP210x / CH34x / FTDI）；串口在线时板子不再连 Wi-Fi，服务器也拒绝 Wi-Fi 接入 |
| `AIRPLAY_NAME` | `iPhone Agent` | 投屏列表里显示的名字 |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | — | 任意 OpenAI 兼容视觉模型；`ACTOR_*` / `PLANNER_*` 可按角色覆盖 |
| `BOARD_PACE` | — | 板子移动节奏 `<步长> <间隔ms> <直线0/1>`，需要 hid_bridge `pace-line`（0.3.0）或之后的固件；推荐 `10 2 1`。每种节奏单独一个标定文件，用 `tools/fit_span.py --pace "10 2 1"` 标定。不设 = 板子默认节奏 |
| `KEY_OPEN` | — | `1` = 计算器式连续按键第一个之后不再逐个确认，整串按完看一次（每键约 0.3–0.5 s） |
| `FAST_AIM` | — | `1` = 精确点击不找指针直接点（从已知位置或屏幕角出发），点了没变化的下一次才闭环瞄准。会点错的 App（支付、发送、删除）不要开 |
| `X_PURE_GAIN` | — | 只用于旧固件/默认节奏：补偿纯横向移动少走的比例（iPhone 11 iOS 26 实测 0.77） |
| `ACTOR_FAST_BODY` | — | 常规步骤不推理（DeepSeek：`{"thinking": {"type": "disabled"}}`）；删掉即一直推理 |
| `ACTOR_GRID` | — | `1` 时给执行模型的截图画 100 单位坐标网格（trace 里保存原图） |
| `MACROS` | — | `1` 时同一任务成功过就先回放上次的动作（`~/.hidagent/macros.json`），每轮先用本机识别核对画面，对不上即停，交回正常流程；完成与否仍由执行模型看画面判定。需要本机识别可用；跑回归基线时别开 |
| `LOCAL_OCR` | — | `1` 时 `tapon` / `press` 先用本机 Apple Vision 文字识别找目标（约 0.05 秒、不花钱），只在文字恰好出现一次时采用，其余仍问模型；需 macOS 和 `uv sync --extra ocr` |
| `AT_DOUBLE_TAP_HOME` | — | `1` = 手机上「轻点两下 = 主屏幕」已设好，`home` 用双击；不设则走菜单里的 Home |
| `LLM_PRICE` / `LLM_PRICE_IDLE` / `LLM_PEAK_HOURS` | — | 计费（见下文「每次运行有统计」） |
| `HIDAGENT_DEBUG` | `0` | `1` 时把每次运行的 prompt、回复、截图（含每次定位用的画面）落到 `~/.hidagent/traces` |
| `HIDAGENT_DATA` | `~/.hidagent` | 标定文件与 trace 的根目录 |

## 关键设计（都是踩坑换来的）

- **一轮只做一个动作**，做完必须重新截图确认。多动作连发会让失败无法归因。
- **Spotlight 打开即可输入**：录像里 38 次 `type` 全部生效，不管之前有没有点搜索框，所以不再先点一下。旧搜索词用 `clear`（全选、删除、删到行首）一步清掉。
- **`aim=True` 是闭环**：iOS 指针有加速度，移动距离与鼠标单位不成正比，且误差随连续相对移动累积。所以精确点击先回角落再移动（落点可复现、可学习），然后左右轻推指针、用推后两帧找到它，偏差 > 0.008 就修正并重新确认，最多 3 轮。
- **指针识别按形状挑**：iOS 指针静止一会儿就隐藏，所以只用刚移动过的两帧；变化区域里只认指针大小、实心的圆点，排除时钟图标秒针（细线）和 AssistiveTouch 按钮（过大）这类自己会动的东西。屏幕变化检测同理会屏蔽"模型思考期间就在动"的区域。
- **计划进度只进不退**：actor 每轮先答 `DONE: yes/no`（当前步骤在截图上完成了没有），程序推进一步；截图同时证明多步完成时答 `DONE: yes through N`（例如「设置」直接停在「关于本机」）。单独报一个更大的步骤号只算一步，防止无凭据跳步。已完成的步骤标 `[done]` 并在重新规划后保留。截图已显示本任务算出的目标结果就直接 `done`，屏幕上上次留下的结果不算。
- **回主屏 = 一个 `home` 动作**：手机上 AssistiveTouch 设为「轻点两下 = 主屏幕」。先问一句「悬浮按钮还在记住的位置吗」（`~/.hidagent/assistivetouch.json`），是就原地双击；否则把指针停在屏幕中间（按钮总在边缘，答在中间的就是指针），用两种问法并行定位按钮（含「可能叠在键盘上」）。双击后并行问「菜单弹出了吗」「这是主屏幕吗」，确认是主屏幕才算成功——视频画面一直在变，「画面变了」不算数。找不到按钮就报错，不再从底部上滑（键盘开着时会被滑行输入读成「by」）。`cmd+h`、全键盘控制对这块板子都无效（实测）。
- **能叫出名字的就别给坐标**：模型在长上下文里写坐标常偏（Dock 上方的搜索按钮一次次点在 y=790–890，实际 835），单独问一句「X 在哪」却很准。所以 `tapon <描述>`、`press <键标签>`、`home` 都由程序在当前截图（带网格）上快速定位，文字要求完全匹配（Notes 不是 rednote）。离线验证脚本：`tools/replay_actor.py`。
- **第三方 App 从 App 资源库打开**：Spotlight 搜 bilibili 时 Top Hit 是它在「设置」里的权限页（齿轮图标），其余是网页搜索；App 资源库的搜索只列 App。`apps.py` 把第三方 App 标出来，规划直接走 App 资源库（回主屏 → 左滑过最后一页 → 搜索）。
- **App 名必须用英文**：中文名在英文语系下搜不到。`apps.py` 按任务给出「中文 = 手机上的名字」（如 小红书 = rednote），长名优先（语音备忘录不是备忘录），「信息」「文件」这类常用词只在「打开」等动词后才算 App。
- **不盲操作**：AirPlay 断流时 `screen.live` 为假，agent 直接抛 `BlindError`；画面横屏（全屏视频）时抛 `LandscapeError` 结束任务——指针标定和所有坐标都按竖屏，横屏下双击曾点在 bilibili 视频上。回归运行器开跑每个任务前也检查横屏。建议手机打开竖排方向锁定。
- **屏幕变化检测**会屏蔽指针移动区域和状态栏，避免"指针动了"被误判成"界面变了"。
- **无进展即升级**：一步做完屏幕没变化时，状态机按 `RETRY → REPLAN → ABORT` 处理——先让 actor 换个动作，再没变化就带着失败上下文重新规划，连续 3 步无变化直接判失败，而不是空转到步数上限。
- **步骤卡住也会停**：屏幕一直在变、但计划步骤迟迟完成不了（进错页面、来回点同一处）时，无变化检测看不出来。所以同一步骤超过 8 轮就重新规划，第二次再卡住就判失败。整个任务另有 300 秒总时限，超时后先松开按键并回到角落再结束。
- **中文输入走拼音**：板子的键盘只能发 ASCII，直接 `type` 中文会变成乱码，所以 `type` 拒绝非 ASCII，中文用 `pinyin` 动作。它先问一句「现在是哪个键盘」（空格键显示「空格/选定」= 拼音，「space」= 英文），不是拼音才按 Ctrl+空格（每次等 1.2 秒再看，最多 3 次），输入字母、空格选第一个候选，再同样确认切回英文。盲切（等 0.4 秒、默认从英文开始）曾在备忘录里打出「ceshibiji」。前提：已添加「简体拼音」键盘，且**全键盘控制关闭**（它把空格当作「激活」，候选无法确认）。规划提示词要求中文最终必须是汉字，不许用拼音字母充数，也不许为绕开问题去改键盘等设置。
- **推理模型的回复预算**：deepseek-flash 会先「思考」，思考也算在 `max_tokens` 里。原来上限是 600，复杂截图时思考就把额度用完了，返回空内容（日志里的 `actor gave no valid action`）。现在上限是 2000，遇到「用完额度但没有答案」会自动加倍重试一次。
- **执行模型的快速模式**：设置 `ACTOR_FAST_BODY`（DeepSeek：`{"thinking": {"type": "disabled"}}`）后，常规步骤不推理直接回答（每次约 1.2 秒，推理约 3.3 秒）。以下情况仍会推理：上一步画面没变化（`missed`）、回复被拒（`rejected`）或重复了无效动作（`repeated`）、同一计划步骤超过 3 轮（`stuck`）。`runs.jsonl` 每行记录 `fast_calls` 和 `think_<原因>` 的次数与秒数，`GET /api/runs` 的 `think` 字段汇总。删掉这个变量即恢复为一直推理。离线对比：`uv run --env-file .env python tools/replay_actor.py ~/.hidagent/traces/<运行>`。iPhone 11 回归任务 8/8 成功，平均 93 秒（之前 123 秒）。
- **每次运行有统计**：结束时向 `~/.hidagent/runs.jsonl` 写一行（结果、用时、动作数、重规划次数、LLM 调用次数和 tokens、费用，以及时间去向：`llm_s` 思考、`act_s` 执行动作含定位与瞄准、`locate_s` 定位、`settle_s` 等画面稳定），`GET /api/runs` 汇总成功率、平均用时、平均 tokens。最近几次运行里执行动作占 40–60%，思考 16–32%：每次闭环瞄准约 1.3 秒，所以 `press` 只瞄准第一个键。在 `.env` 里设置 `LLM_PRICE`（高峰价）后才计算费用；再设 `LLM_PRICE_IDLE` 就按北京时间区分高峰（工作日 9–12、14–18 点，可用 `LLM_PEAK_HOURS` 改）和空闲时段，按任务开始时间计价。
- **按画面内容判断「稳定」**：AirPlay 在手机静止时也持续以约 8 fps 推流，每帧带少量编码噪声，所以「一段时间没有新帧」永远不成立，每次动作后都要等满 4 秒，每轮找指针要等满 0.8 秒。现在每收到一帧就和上一帧比较（1/4 灰度图，≥8 个像素变化超过 20 才算真变化），`settled()` 看的是内容最后一次真正变化的时间。找指针的晃动太小，不足以算变化，所以那里保留固定的 0.55 秒等待。真机：每轮找指针从 2.0 秒降到 1.27 秒，回归任务从 151 秒降到 95 秒。
- **板子连接双向校验**：设了 `LINK_KEY` 时双方都要证明知道密钥，各自对对方的随机数和自己看到的对方地址做 HMAC（中间转发的人过不了）；没带随机数的连接一律拒绝，冒充板子的设备抢不走连接。需要 `wifi-discovery` 分支 2026-11-20 晚之后的固件。
- **模型接口临时出错自动重试**：408/429/5xx 和连接断开，等 1 秒、3 秒各重试一次，再失败才算错误（高峰期一次 503 曾让「重新规划」直接把任务结束）。
- **画图**：笔画（circle/path）在变化检测里看不出来时不算「屏幕无变化」（细笔画常压在被忽略的指针区域里）；path 只遮挡指针最后停的位置；提示词要求眼睛等用小圆、画布上不点击、默认新建画板。离线回放笑脸任务：画眼睛从点击变成画圆（6/6），规划不再安排在画布上点击。
- **横屏收尾**：任务做着做着画面变横屏（视频全屏）时，不再直接判失败：先用这张横屏截图问一次「目标达成了吗」，达成就算完成（只判断，不再操作）。完整回归里 bilibili-search 就是视频已打开、全屏后被判失败；离线 8/8 判对（4 个达成、4 个没达成，含视频画面配别的任务）。收尾任务碰到横屏仍会跳过。
- **拼音前的键盘判断**：问「现在是哪种键盘」时只看竖屏帧（投屏偶尔插进一帧 1920×1080），回答「没有键盘」要再看一次才信，免得退回盲打把拼音字母原样打进去（bilibili-search 搜索框里留下了 changanguniang）。输入法选择框（English/简体拼音/Emoji 小列表）会自己消失：提示词要求等待、不要点它附近（曾点中一条搜索建议）；离线回放该帧 4/4 选择等待。
- **点击避开悬浮按钮**：坐标点击落在记住的 AssistiveTouch 按钮附近（70 单位内）时退回给执行模型，让它用 tapon 或换位置。
- **本机文字识别先找（`LOCAL_OCR=1`）**：`press` 的按键和 `tapon` 的文字目标先用 Apple Vision 在本机识别（每帧约 0.05 秒），完全一致（区分大小写）且只出现一次才用；按键只认屏幕下部（计算器显示屏上的「3」曾被当成按键）；描述里带位置（under / at / near…）的交给模型（同名的东西有好几个时识别分不清）；App 图标点在名字上方 51 单位处。离线对比历史 797 次定位：按键 176/468 可本机回答、与模型全部一致，`tapon` 46/329、无一点错（7 次同一行的不同位置）。脚本：`tools/ocr_offline.py`。
- **宏（`MACROS=1`）**：任务以 done 结束且没求助过，就记下它的动作（只记输入，不记思考和结果；没让屏幕变化的动作不记）。每轮第一个动作带一个锚点：决定这一轮时屏幕上识别到的文字（最多 12 条，去掉时钟）。再跑同一任务时先回放：每轮先看当前屏幕上有没有至少 60% 的锚点文字，没有、或任何一步出错，就停下来，从当前画面照常规划。回放跑完也不直接算成功，执行模型仍要看最终画面说 done。本机识别不可用时既不录也不放（没有锚点就等于盲点）。`runs.jsonl` 的 `macro_actions` 是这次回放的动作数。
- **找不到不重做计划**：`tapon`/`press` 按名字找不到东西时，不再让规划模型重做整份计划，而是把「没找到」告诉执行模型，下一轮开启推理重新看：换成屏幕上的确切文字、无字图标按坐标点、不在屏上就先滚动或等待；连续两次找不到才重做计划。历史 23 次找不到全都触发了重做计划；离线回放这 22 个场景，执行模型会换说法、滚动、回主屏或直接判完成。也试过「放宽条件再问一次」，能找回几个工具栏图标，但会把不存在的东西指到悬浮球或 Safari 搜索建议上，所以定位器本身保持严格。
- **放弃前先问人**：从网页发起的任务，在要放弃时（连续无变化、卡在某一步、连续出错、USB 不通、步数或时间用完）先暂停，网页弹出面板：「重新规划」（可附一句提示，如「笔是左下角圆圈里的图标」，规划和执行模型之后都会看到）、「继续」或「停止」。5 分钟无人回应按停止处理；每个任务最多问 3 次；用户介入后时间和步数预算重新计算。`tools/regress.py` 发起的任务默认不问，照旧直接判失败，结果仍可与历史比较；`tasks.json` 里带 `help_hint` 的任务（freeform-smiley）例外：它会暂停求助，脚本自动回答「重新规划」并附上这条提示，用来覆盖求助流程。接口：`POST /api/agent` 带 `ask_help: true`，回答用 `POST /api/agent/help {"choice": "replan"|"continue"|"stop", "hint": "..."}`。
- **USB 不通就停**：板子回 `err phone usb asleep` 表示它和 iPhone 之间的 USB 不通（手机锁屏，或板子掉电重启后 iPhone 没再认它）。重试和重新规划都没用，连续第二次就结束任务，提示解锁手机、重插接 iPhone 的线（2026-11-20 一个 bilibili 任务因此一分钟重新规划 9 次、停不下来）。
- **板子连接可查**：`/api/status` 的 `board` 字段给出对方地址、固件问候、已连接时长、上次断线时间和原因，能区分「板子从没连上」和「连上后断了」；`link` 字段说明当前走 `serial` 还是 `wifi`。
- **USB 串口链路**：和 Wi-Fi 同一套行协议，115200 波特率。打开串口可能让板子重启，ROM 启动日志会先到，服务器发 `hello` 直到收到 `hello <重启原因> <运行毫秒>` 才算连上，其余行一律跳过；会话中途收到 `hello` 说明板子重启过，`links` 加一，手势会重新归位。拔掉后每 2 秒重新找一次。串口在线时串口优先：板子停止拨 Wi-Fi，服务器关掉 Wi-Fi 接入。自动查找跳过被别的程序占用的串口（esptool、串口监视器），没有回应的串口 5 分钟内不再探测——探测会往串口写数据，曾把烧录打断。
- **Wi-Fi 自动发现**：板子按 `WIFI_NETWORKS` 的顺序后台扫描、加入范围内的第一个网络（扫不到时轮流试，兼容隐藏网络）；Mac 在没有板子连着时每秒向每个网卡的定向广播地址和 255.255.255.255 发信标（macOS 的 255.255.255.255 只走一个网卡），每 10 秒重读一次网卡列表，切换网络后自动跟上。连上后的第一行必须是 `auth <HMAC-SHA256(LINK_KEY, 随机数)>`。

## 测试

`server/tests/` 有 149 个测试，当前全部通过（放弃前求助（暂停、带提示重新规划、超时、次数上限）、tapon 找不到时交回执行模型、网页口令、agent 回复解析、恢复与计划进度、home/tapon/press、device 协议与超时、串口链路（pty 模拟板子：启动日志、中途重启、拔线、Wi-Fi 让位）、Wi-Fi 发现与密钥校验、llm 的 token 参数与快速模式、vision 差分与指针识别、phone 闭环瞄准与双击、状态机升级、App 名映射、回归判定）。

真机回归（会占用手机几分钟到二十几分钟）：

```bash
cd server
uv run python tools/regress.py                      # tasks.json 里全部任务各一次
uv run python tools/regress.py -n 3 calculator      # 指定任务、多次
```

每个任务先用 agent 自己的 `home` 回主屏再开始；结果连同 git 提交号写入 `~/.hidagent/regress.jsonl`。答对但动作数少于 `min_actions` 的记为 SUSPECT（比如计算器屏幕上还留着上次的答案）。带 `teardown` 的任务结束后再让 agent 收尾（删掉测试备忘录、关掉视频），收尾结果单独记录、不计分。任务顺序上 bilibili 放最后（它会留下正在播放的视频）。freeform-smiley 每跑一次会在无边记里留下一个新白板（不自动删，手机上的白板由你自己清理）。

`server/.venv` 只装了运行时依赖；装上 dev extra 后即可运行：

```bash
cd server
uv sync --extra dev && uv run pytest -q
```

`server/test_task_state.py` 是早期的手工演示脚本，仍在 `tests/` 外面；pytest 版在 `tests/test_task_state.py`。

## 已知限制

- **实机验证极窄**：一台 iPhone、一块板、若干次手动运行；没有连续 N 次成功率，也没有跨设备数据。
- **硬件层不在本仓库**：ESP32-S3 固件与 XMC flash 补丁在另一个仓库；这里的 `device.py` 只描述协议（`move` / `tap` / `type` / `ping` / 带 `hello <reset reason> <uptime ms>` 的握手）。
- **定位用的是最新画面**：`tapon` 在模型做决定之后才定位，这几秒里界面若变了（Spotlight 结果晚到），可能找不到或找错；找不到时这一步报错、模型重看。
- **`aim` 仍是 best-effort**：指针在 Dock 等深色区域或与背景同色时找不到，会退化为不补偿的点击；每次精确点击多花约 1–3 秒。
- **每次定位多一次模型调用**（约 1 秒）：`tapon`、`press`、`home` 都依赖快速模式的定位回答，模型换了要重新验证（`tools/replay_actor.py` 与 trace 里的 locate 记录）。
- **成功判定依赖 actor 自述**：`task_state.py` 已接管"无进展"的检测与升级，但 `done` 仍由模型在回复里声明，没有基于目标的终态校验。

## 仓库与分支

- 工作分支 `iphone11-progress-aim`，推送到 `origin`（[esp32s3-xmc-flash-fix](https://github.com/liang-zs/esp32s3-xmc-flash-fix)）的同名分支；改动前的版本打了 tag `baseline-95s`。`llm-speed`、`progress-done`、`clear-field`、`aim-grid` 是已合并的实验分支。
- `origin/main` 是 XMC 补丁仓库自己的内容，和 agent 代码无关：**不要 `git push origin main`**。
- ESP32-S3 HID 桥固件在私有仓库 `liang-zs/hid-bridge-firmware`（本地 `~/embodied-ai/hid_bridge`）；`link-watchdog` 分支加了 10 秒空闲重连和 Wi-Fi 重连，尚未烧录。

## 归属与许可

本项目基于 [ESP32 iPhone Agent by Henry Yuan](https://github.com/onehumanbeing/esp32-iphone-agent)（MIT）的思路与接口重建，HID 桥固件与原始 Python agent 版权归原作者所有。本仓库的改动以 MIT 发布。

`server/.env`、`secrets.h`、Wi-Fi 密码、API key、标定数据和截图都已在 `.gitignore` 中排除，请勿提交。
