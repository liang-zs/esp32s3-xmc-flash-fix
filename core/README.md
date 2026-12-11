# iPhone Agent V2 core 适配器

按 `../../AGENTS.md` 和 `../../docs/specs/` 开发。本项目只写适配器、配置、任务定义和测试；
通用语义在 embodied-ai-core。

## 现状（2026-12-11）

| 接口 | 状态 | 对应 v2 代码 |
|---|---|---|
| Sensor → `ScreenSensor` | 已接入，契约测试通过 | `hidagent.screen.Screen`（AirPlay 投屏帧） |
| Actuator → `PhoneActuator` | 已接入，契约测试通过 | `hidagent.phone.Phone` + ESP32-S3 HID 板 |
| Perception / Controller / Verifier | 未接入（契约测试跳过 → 发布 BLOCKED） | v2 的 agent 循环与 LLM 判断 |

- 适配器**不 import hidagent**，只按鸭子类型用 Phone / Screen 的方法和字段；v2 原有代码一行没改。
- hidagent 是 asyncio，core 接口是同步的：`PhoneActuator` 把每个手势交给一个事件循环执行（传入服务器的
  `loop`，或自建一个后台线程循环）。在那个循环的线程里调用会被拒绝，而不是死锁。
- 白名单：`tap`、`double_tap`（都是精确瞄准）、`swipe`、`scroll`；坐标单位 `norm`（竖屏比例，原点左上，0–1），
  滚动单位 `line`（整数）。
- `COMPLETED` 只表示板子对每一步都回了 ok，**不是成功证据**；手势被打断（超时、断链、stop）记为 `UNKNOWN`。
- `stop()` 幂等、锁存：取消正在执行的手势、发 `release`；之后的指令全部拒绝，直到 `reset(human_confirmed=True)`。
- 已知缺口：core 的 `Command.params` 只能是数字，所以**打字（type / pinyin / key）现在无法用 Command 表达**；
  要支持需要先改规范 V1.5 的数据契约、再升 core 版本。

## 接入步骤（顺序不能乱：评估先于开发）

1. `config/safety.toml`：按真实硬件写安全状态、限位、TTL、通信超时、重试上限。评估完才把 `reviewed` 改成 `true`。
2. `benchmarks/tasks/`：每个任务写清目标、初始状态、时限、成功证据、失败条件、安全状态、运行次数和阈值。
3. `src/iphone_agent_core/adapters/`：实现 Sensor / Perception / Controller / Actuator / Verifier。
4. 跑测试。`tests/contract/` 里被跳过的测试 = 对应适配器还没接入（发布判定为 BLOCKED）。
5. 故障注入（`tests/fault_injection/`）先在软件里过，再在人工监护下做真机测试（`tests/hardware/`）。

## 安装与测试

```bash
uv venv -p 3.13 .venv && source .venv/bin/activate   # 系统 Python 3.15 没有 pydantic-core 轮子
python -m pip install -e ../../embodied-ai-core
python -m pip install -e ".[dev]"
python -m pytest -q -m "not hardware"
```

真机测试（必须有人在旁边，且 `reviewed = true`）：`python -m pytest -q -m hardware`

## 目录

```
config/safety.toml        安全配置（设备端也要有同样的限位与看门狗）
benchmarks/tasks/*.toml   V1.4 任务定义
src/iphone_agent_core/adapters/     8 个接口中本项目负责的 5 个
src/iphone_agent_core/config.py     安全配置加载与真机门禁
src/iphone_agent_core/tasks.py      任务定义加载 → core 的 Goal / TestCase
tests/unit|contract|fault_injection|hardware
logs/                     JSONL 运行日志（不提交）
```
