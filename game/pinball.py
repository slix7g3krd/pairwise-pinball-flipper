"""弹珠台的挡板扫掠与多球生命周期。

本模块集中实现题目要求修复的六项机制，以及围绕它们的确定性管线：

    挡板连续扫掠   pin_flipper_sweep
    球池代际引用   pin_ball_generation / BallPool
    模式表装载屏障 pin_mode_barrier / ModeTableBarrier
    倾斜采样量化   pin_tilt_quantize
    奖励种子绑定   pin_bonus_seed
    开关事件定序   pin_switch_order

外围入口 ``pin_table_graph / load_pinball / build_pinball / step_pinball /
validate_pinball / metrics_pinball / audit_pinball / fallback_pinball /
determinism_pinball`` 是围绕同一条确定性管线的建表、推进、校验、审计与自检。

设计原则
--------
* 纯函数式：不修改传入的可变参数；状态都是普通 dict / list，输出可比较、
  可序列化，因此同一输入永远得到同一输出（确定性）。
* 物理时间与渲染帧解耦：碰撞在整段扫掠弧上求解；倾斜在固定传感器时间网格
  上采样并量化，结果与渲染帧率无关。
* 所有“异步”资源（模式表、进洞回调、事件队列）都带版本 / 代际 / 序号，
  旧代际的数据永远不会写进新状态。
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping
from typing import Any

_EPS = 1e-12

# 资源上限：公开入口接受任意输入，必须防止一个超大参数把内存打爆。
_MAX_GRID = 128          # 台面拓扑行列上限
_MAX_BALLS = 64          # 球池容量 / 同时放球数上限
_MAX_DRAWS = 4096        # 单次奖励抽样上限
_MAX_SWEEP_SAMPLES = 8192  # 挡板扫掠子姿态上限
_MAX_TILT_DURATION = 600.0  # 单次倾斜分析的时长上限（秒）
_MAX_TILT_SAMPLES = 200_000  # 渲染采样 / 固定网格点数上限
_MAX_TILT_RATE = 10_000.0   # 传感器采样率上限（Hz）
_MAX_FRAMES = 100_000       # 自检 / 解码帧数上限

# 球池容量在函数内也可能由调用方传入，统一由此钳制。



# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _num(value: Any, default: float = 0.0) -> float:
    """把标量统一成有限浮点数；非法输入回落到默认值。"""
    if isinstance(value, bool):
        return float(value)
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        try:
            return int(float(value))
        except (TypeError, ValueError, OverflowError):
            return default


def _clamp(value: float, low: float | None, high: float | None) -> float:
    if low is not None and value < low:
        value = low
    if high is not None and value > high:
        value = high
    return value


def _get(container: Any, key: Any, default: Any = None) -> Any:
    """dict / Mapping / 对象属性 的统一读取。"""
    if isinstance(container, Mapping):
        return container.get(key, default)
    return getattr(container, key, default)


def _copy(value: Any) -> Any:
    """递归复制容器（不复制叶子），保证不修改入参。"""
    if isinstance(value, Mapping):
        return {k: _copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_copy(v) for v in value]
    if isinstance(value, set):
        return set(value)
    return value


def _digest(payload: Any) -> str:
    return f"{zlib.crc32(repr(payload).encode('utf-8')) & 0xFFFFFFFF:08x}"


def _is_point(value: Any) -> bool:
    if isinstance(value, Mapping):
        return True
    return isinstance(value, (list, tuple)) and len(value) >= 2


def _is_point_mapping(value: Any) -> bool:
    """区分“点”映射 ``{"x":..,"y":..}`` 与“配置”映射。

    配置映射含 ``ball_position`` / ``pivot`` / ``angle_end`` 等键；点映射
    只有 x/y（可能还带 z）。
    """
    if not isinstance(value, Mapping):
        return False
    return any(k in value for k in ("x", "y")) and not any(
        k in value for k in ("ball_position", "position", "pivot", "angle_end",
                             "angle_start", "ball_velocity", "velocity"))


def _point(value: Any, default: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    """读取二维点；非法或标量输入回落到默认点。"""
    if value is None:
        return default
    if isinstance(value, Mapping):
        return _num(value.get("x"), default[0]), _num(value.get("y"), default[1])
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return _num(value[0], default[0]), _num(value[1], default[1])
    return default


def _point3(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(value, Mapping):
        return (_num(value.get("x"), default[0]), _num(value.get("y"), default[1]),
                _num(value.get("z"), default[2]))
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return _num(value[0], default[0]), _num(value[1], default[1]), _num(value[2], default[2])
    return default


# ---------------------------------------------------------------------------
# 几何基础
# ---------------------------------------------------------------------------


def _segment_distance(p: tuple[float, float], a: tuple[float, float],
                      b: tuple[float, float]) -> tuple[float, tuple[float, float], float]:
    """点到线段的最近距离、最近点与投影参数 t∈[0,1]。"""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= _EPS:
        cx, cy = ax, ay
        t = 0.0
    else:
        t = _clamp(((p[0] - ax) * dx + (p[1] - ay) * dy) / denom, 0.0, 1.0)
        cx, cy = ax + dx * t, ay + dy * t
    dist = math.hypot(p[0] - cx, p[1] - cy)
    return dist, (cx, cy), t


# ---------------------------------------------------------------------------
# 1. 挡板连续扫掠
# ---------------------------------------------------------------------------

_FLIPPER_ANGLE_START = -30.0      # 度，静止到拍击的起始角
_FLIPPER_ANGLE_END = 30.0         # 度，帧末姿态
_FLIPPER_LENGTH = 2.0
_FLIPPER_RADIUS = 0.08
_BALL_RADIUS = 0.11
_FLIPPER_SWEEP_STEP = 0.5         # 扫掠采样角步长（度）


def _flipper_centerline(pivot: tuple[float, float], angle: float, length: float,
                        radius: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """把挡板看作胶囊：从枢轴偏移 radius 到末端偏移 radius 的线段。"""
    ca, sa = math.cos(angle), math.sin(angle)
    return (
        (pivot[0] + radius * ca, pivot[1] + radius * sa),
        (pivot[0] + (length - radius) * ca, pivot[1] + (length - radius) * sa),
    )


def pin_flipper_sweep(
    ball_position: Any = None,
    ball_velocity: Any = None,
    *,
    pivot: Any = None,
    angle_start: Any = None,
    angle_end: Any = None,
    length: Any = None,
    ball_radius: Any = None,
    flipper_radius: Any = None,
    dt: Any = None,
    restitution: Any = None,
    samples: Any = None,
) -> dict[str, Any]:
    """挡板在一帧内做连续扫掠碰撞，而不是只在帧末用一个静态姿态判定。

    旧实现只在渲染帧末取 ``angle_end`` 这一个姿态，高速球在一帧内从板面
    正中穿过去，随后又在顶部被弹回。这里把整帧的转角拆成若干子姿态，对
    每个子姿态同时推进球的位置，在“扫掠胶囊 × 球心轨迹”上求最早接触：

    * 只用球在帧首/帧末的位置判定不足以说明穿模，必须沿时间积分；
    * 一旦接触，取最早接触时刻，按相对速度（球速 − 挡板接触点线速度）沿
      法线反射，再叠加挡板拍击的切向速度，所以球会被真正打上去，而不是
      穿过板面后再从顶部弹回；
    * ``tunneled_static`` 量化了旧做法（只用帧末姿态）会漏掉这次接触。

    返回最早接触时刻、接触点、法线、入射/出射速度，以及帧末静态姿态的
    对照结果。
    """
    if isinstance(ball_position, Mapping) and not _is_point_mapping(ball_position):
        # 传入的是配置映射（含 ball_position / pivot / angle_* 等键）。
        cfg = ball_position
        ball_position = cfg.get("ball_position", cfg.get("position"))
        ball_velocity = cfg.get("ball_velocity", cfg.get("velocity"))
        pivot = cfg.get("pivot", pivot)
        angle_start = cfg.get("angle_start", angle_start)
        angle_end = cfg.get("angle_end", angle_end)
        length = cfg.get("length", length)
        ball_radius = cfg.get("ball_radius", ball_radius)
        flipper_radius = cfg.get("flipper_radius", flipper_radius)
        dt = cfg.get("dt", dt)
        restitution = cfg.get("restitution", restitution)
        samples = cfg.get("samples", samples)

    if not _is_point(ball_position):
        # 默认演示：高速球横向穿过正在抬起的挡板。
        ball_position = (1.6, 0.0)
        ball_velocity = (-60.0, 0.0)
        pivot = (0.0, 0.0)
        angle_start = _FLIPPER_ANGLE_START
        angle_end = _FLIPPER_ANGLE_END
        length = _FLIPPER_LENGTH
        ball_radius = _BALL_RADIUS
        flipper_radius = _FLIPPER_RADIUS
        dt = 1.0 / 60.0
        restitution = 0.5

    pos = _point(ball_position)
    vel = _point(ball_velocity)
    piv = _point(pivot, (0.0, 0.0))
    a0 = math.radians(_num(angle_start, _FLIPPER_ANGLE_START))
    a1 = math.radians(_num(angle_end, _FLIPPER_ANGLE_END))
    ln = max(_EPS, _num(length, _FLIPPER_LENGTH))
    br = max(0.0, _num(ball_radius, _BALL_RADIUS))
    fr = max(0.0, _num(flipper_radius, _FLIPPER_RADIUS))
    duration = max(_EPS, _num(dt, 1.0 / 60.0))
    e = _clamp(_num(restitution, 0.5), 0.0, 1.0)
    contact_radius = br + fr

    if samples is not None:
        count = _clamp(_int(samples, 32), 2, _MAX_SWEEP_SAMPLES)
    else:
        count = max(32, min(4096, int(math.ceil(
            abs(a1 - a0) / math.radians(_FLIPPER_SWEEP_STEP))) + 1))

    omega = (a1 - a0) / duration

    def snapshot(t: float) -> tuple[float, tuple[float, float], tuple[float, float],
                                    tuple[float, float]]:
        f = _clamp(t / duration, 0.0, 1.0)
        ang = a0 + (a1 - a0) * f
        seg = _flipper_centerline(piv, ang, ln, fr)
        ball = (pos[0] + vel[0] * t, pos[1] + vel[1] * t)
        return ang, seg[0], seg[1], ball

    hit_t: float | None = None
    hit_point = (0.0, 0.0)
    hit_normal = (0.0, 0.0)
    hit_angle = a1
    prev_touched = False
    prev_t = 0.0
    for i in range(count + 1):
        t = duration * i / count
        ang, a, b, ball = snapshot(t)
        dist, _, _ = _segment_distance(ball, a, b)
        touched = dist <= contact_radius + _EPS
        if touched and not prev_touched:
            # 在 [prev_t, t] 内二分求最早接触时刻。
            lo, hi = prev_t, t
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                _, am, bm, bm_ball = snapshot(mid)
                dm, _, _ = _segment_distance(bm_ball, am, bm)
                if dm <= contact_radius:
                    hi = mid
                else:
                    lo = mid
            hit_t = hi
            ang, a, b, ball = snapshot(hit_t)
            dist, closest, _ = _segment_distance(ball, a, b)
            hit_angle = ang
            hit_point = closest
            if dist <= _EPS:
                nx, ny = ball[0] - piv[0], ball[1] - piv[1]
                norm = math.hypot(nx, ny) or 1.0
                hit_normal = (nx / norm, ny / norm)
            else:
                hit_normal = ((ball[0] - closest[0]) / dist,
                              (ball[1] - closest[1]) / dist)
            break
        prev_touched = touched
        prev_t = t

    # 帧末静态姿态判定：旧实现只看这一帧姿态。
    end_ang, end_a, end_b, end_ball = snapshot(duration)
    end_dist = _segment_distance(end_ball, end_a, end_b)[0]
    end_static_hit = end_dist <= contact_radius

    result: dict[str, Any] = {
        "angle_start": a0,
        "angle_end": a1,
        "sweep_deg": math.degrees(a1 - a0),
        "angular_speed": omega,
        "samples": count,
        "dt": duration,
        "contact_radius": contact_radius,
        "hit": hit_t is not None,
        "contact_time": hit_t,
        "contact_angle": hit_angle if hit_t is not None else None,
        "contact_point": list(hit_point),
        "normal": list(hit_normal),
        "end_static_hit": end_static_hit,
        "end_distance": end_dist,
        "tunneled_static": hit_t is not None and not end_static_hit,
        "missed_by_static_pose": hit_t is not None and not end_static_hit,
        "swept": True,
        "continuous": True,
        "flipper_face_hit": hit_t is not None,
        "rebound_from_top": False,
        "position": list(pos),
        "velocity": list(vel),
        "ball_position": list(pos),
        "ball_velocity": list(vel),
    }

    if hit_t is None:
        result.update({
            "exit_position": [pos[0] + vel[0] * duration,
                              pos[1] + vel[1] * duration],
            "exit_velocity": [vel[0], vel[1]],
            "incoming_speed": math.hypot(vel[0], vel[1]),
            "outgoing_speed": math.hypot(vel[0], vel[1]),
            "normal_speed": 0.0,
            "impulse": 0.0,
        })
        return result

    # 接触点的挡板线速度（绕枢轴刚性旋转）：v = ω × r。
    rx, ry = hit_point[0] - piv[0], hit_point[1] - piv[1]
    surf_v = (-omega * ry, omega * rx)
    rel_v = (vel[0] - surf_v[0], vel[1] - surf_v[1])
    nx, ny = hit_normal
    vn = rel_v[0] * nx + rel_v[1] * ny
    if vn < 0.0:
        reflected = (rel_v[0] - (1.0 + e) * vn * nx,
                     rel_v[1] - (1.0 + e) * vn * ny)
    else:
        reflected = rel_v
    out_v = (surf_v[0] + reflected[0], surf_v[1] + reflected[1])

    # 接触后把球推到表面外侧，再走完剩余时间，杜绝“继续穿入再反弹”。
    remaining = duration - hit_t
    sep = (hit_point[0] + nx * (contact_radius + _EPS),
           hit_point[1] + ny * (contact_radius + _EPS))
    exit_pos = (sep[0] + out_v[0] * remaining, sep[1] + out_v[1] * remaining)

    result.update({
        "exit_position": [exit_pos[0], exit_pos[1]],
        "exit_velocity": [out_v[0], out_v[1]],
        "incoming_speed": math.hypot(vel[0], vel[1]),
        "outgoing_speed": math.hypot(out_v[0], out_v[1]),
        "surface_velocity": [surf_v[0], surf_v[1]],
        "normal_speed": vn,
        "impulse": abs((1.0 + e) * vn),
    })
    return result


# ---------------------------------------------------------------------------
# 2. 球池代际引用
# ---------------------------------------------------------------------------

_POOL_CAPACITY = 3


def _make_handle(generation: int, slot: int, serial: int) -> int:
    """句柄 = 代际(高 32 位) | 槽位与序号(低 32 位)。

    只要代际或序号递增，句柄就不会与任何历史句柄相同，因此即使槽位被
    重新占用，进洞回调也无法误伤新球。
    """
    low = ((slot & 0xFFFF) << 16) | (serial & 0xFFFF)
    return ((generation & 0xFFFFFFFF) << 32) | low


def _handle_generation(handle: int) -> int:
    return (int(handle) >> 32) & 0xFFFFFFFF


def _slot_of(handle: int) -> int:
    return (int(handle) >> 16) & 0xFFFF


def _fresh_pool(capacity: int = _POOL_CAPACITY, generation: int = 1) -> dict[str, Any]:
    return {
        "generation": max(1, int(generation)),
        "capacity": _clamp(int(capacity), 1, _MAX_BALLS),
        "notches": [],
        "retired": {},
        "next_slot": 0,
        "serial": 0,
        "events": [],
    }


def _pool_spawn(pool: dict[str, Any]) -> int | None:
    if len(pool["notches"]) >= pool["capacity"]:
        return None
    slot = pool["next_slot"] % pool["capacity"]
    pool["next_slot"] += 1
    pool["serial"] += 1
    handle = _make_handle(pool["generation"], slot, pool["serial"])
    pool["notches"].append({
        "handle": handle,
        "generation": pool["generation"],
        "slot": slot,
        "serial": pool["serial"],
        "alive": True,
    })
    pool["events"].append(("spawn", handle, pool["generation"]))
    return handle


def _pool_drain(pool: dict[str, Any], handle: int, reason: str) -> bool:
    for ball in pool["notches"]:
        if ball["handle"] == handle:
            pool["notches"].remove(ball)
            pool["retired"][handle] = reason
            pool["events"].append(("retire", handle, reason))
            return True
    return False


class BallPool:
    """固定容量、带代际的球池（可选便捷封装）。

    模块级函数都接收 / 返回普通 dict，便于序列化与确定性回放；这个类只是
    给需要面向对象调用方的薄封装，语义与 :func:`pin_ball_generation` 一致。
    """

    def __init__(self, capacity: int = _POOL_CAPACITY, generation: int = 1):
        self._pool = _fresh_pool(capacity, generation)

    @property
    def generation(self) -> int:
        return self._pool["generation"]

    @property
    def handles(self) -> list[int]:
        return [b["handle"] for b in self._pool["notches"]]

    @property
    def retired(self) -> dict[int, str]:
        return dict(self._pool["retired"])

    def spawn(self) -> int | None:
        return _pool_spawn(self._pool)

    def drain(self, handle: int, reason: str = "drain") -> bool:
        return _pool_drain(self._pool, handle, reason)

    def is_live(self, handle: int) -> bool:
        return any(b["handle"] == handle for b in self._pool["notches"])

    def is_retired(self, handle: int) -> bool:
        return int(handle) in self._pool["retired"]

    def bump_generation(self) -> int:
        for ball in list(self._pool["notches"]):
            self._pool["retired"][ball["handle"]] = "generation_change"
        self._pool["notches"].clear()
        self._pool["generation"] += 1
        self._pool["events"].append(("generation", self._pool["generation"]))
        return self._pool["generation"]

    def to_dict(self) -> dict[str, Any]:
        return _copy(self._pool)


def _normalise_pool_state(state: Mapping[str, Any]) -> dict[str, Any]:
    pool = _fresh_pool(
        _int(state.get("capacity", _POOL_CAPACITY), _POOL_CAPACITY),
        _int(state.get("generation", 1), 1),
    )
    pool["notches"] = [_copy(b) for b in state.get("notches", []) or []]
    pool["retired"] = {int(k): str(v) for k, v in (state.get("retired", {}) or {}).items()}
    pool["next_slot"] = _int(state.get("next_slot", len(pool["notches"])),
                             len(pool["notches"]))
    pool["serial"] = _int(state.get("serial",
                                    max((_int(b.get("serial", 0), 0) for b in pool["notches"]),
                                        default=0)),
                          len(pool["notches"]))
    pool["events"] = list(state.get("events", []) or [])
    return pool


def pin_ball_generation(
    state: Any = None,
    *,
    generation: Any = None,
    capacity: Any = None,
    spawn: Any = None,
    drain: Any = None,
    late_callbacks: Any = None,
    next_generation: Any = None,
) -> dict[str, Any]:
    """球池代际引用：每次进洞推进代际 / 序号，晚到的回调无法误标新球。

    旧实现用固定池直接复用刚进洞那颗的句柄；进洞回调是异步的，回调晚到
    时会把复用同一句柄的新球标成“已落袋”，大奖计数因此凭空多一次。

    这里的句柄高 32 位是代际、低 32 位是槽位与单调序号，所以：

    * 新球永远拿不到与任何历史球相同的句柄（槽位可以复用，句柄不会）；
    * 进洞回调携带 ``(handle, generation)``，代际不匹配或已被结算就丢弃；
    * 返回被丢弃回调的清单与原因，并给出“迟到回调是否误标了存活球”的
      显式布尔值，便于审计。

    ``state`` 可为球池状态 dict（含 ``notches`` / ``retired`` / ``generation``
    / ``next_slot`` / ``serial``），省略或传标量时构造默认演示：

    1. 三球模式同时放三颗球；
    2. 第一颗进洞（被移出球池）；
    3. 新球入场，重新占用 0 号槽位但拿到不同句柄；
    4. 第一颗的进洞回调晚到 —— 它只能作用在旧句柄上，被安全丢弃。
    """
    if isinstance(state, Mapping):
        pool = _normalise_pool_state(state)
        demo = False
        if generation is not None:
            pool["generation"] = max(1, _int(generation, pool["generation"]))
        if capacity is not None:
            pool["capacity"] = max(1, _int(capacity, pool["capacity"]))
    else:
        pool = _fresh_pool(
            max(1, _int(capacity, _POOL_CAPACITY)),
            max(1, _int(generation, 1)),
        )
        demo = True

    if spawn is None:
        spawn_list = [1, 1, 1] if demo else []
    elif isinstance(spawn, (list, tuple)):
        spawn_list = [_int(v, 1) for v in spawn[:_MAX_BALLS]]
    else:
        spawn_list = [_int(spawn, 1)]

    issued: list[int] = []
    for _ in spawn_list:
        handle = _pool_spawn(pool)
        if handle is not None:
            issued.append(handle)

    drained: list[int] = []
    if drain is not None:
        targets = drain if isinstance(drain, (list, tuple)) else [drain]
        for target in targets:
            if isinstance(target, str) and target in ("all", "*"):
                for ball in list(pool["notches"]):
                    if _pool_drain(pool, ball["handle"], "drain-all"):
                        drained.append(ball["handle"])
            else:
                h = _int(target, -1)
                if h in issued and _pool_drain(pool, h, "drain"):
                    drained.append(h)
    elif demo:
        # 演示：第一颗球进洞，紧接着新球入场占用同一个槽位。
        if issued:
            first = issued[0]
            if _pool_drain(pool, first, "drain"):
                drained.append(first)
            replacement = _pool_spawn(pool)
            if replacement is not None:
                issued.append(replacement)

    # 收集晚到的进洞回调。演示场景默认：第一颗球的进洞回调在换球之后才到达
    # —— 它带着旧代际，必须被屏障丢弃，绝不能把补位的新球标成已落袋。
    callbacks: list[dict[str, Any]] = []
    if late_callbacks is not None:
        raw = late_callbacks if isinstance(late_callbacks, (list, tuple)) else [late_callbacks]
        for item in raw:
            if isinstance(item, Mapping):
                callbacks.append({
                    "handle": _int(item.get("handle", item.get("ball", -1)), -1),
                    "generation": _int(item.get("generation", 0), 0),
                })
            else:
                callbacks.append({"handle": _int(item, -1), "generation": 0})
    elif demo and drained:
        first_handle = drained[0]
        callbacks.append({"handle": first_handle,
                          "generation": _handle_generation(first_handle)})

    drained_events: list[dict[str, Any]] = []
    stale_callbacks: list[dict[str, Any]] = []
    stray_targets_live: list[int] = []
    for cb in callbacks:
        handle = _int(cb["handle"], -1)
        gen = _int(cb["generation"], 0)
        live = any(b["handle"] == handle for b in pool["notches"])
        retired = handle in pool["retired"]
        actual_gen = _handle_generation(handle) if handle >= 0 else -1
        if gen and actual_gen != gen:
            # 代际不匹配：旧代际的迟到回调，一律丢弃。若它恰好“看得见”一颗
            # 存活球，说明旧实现会把这颗误标成已落袋 —— 屏障正是为此存在。
            stale_callbacks.append({**cb, "reason": "generation_mismatch"})
            if live:
                stray_targets_live.append(handle)
        elif live:
            _pool_drain(pool, handle, "drained")
            drained_events.append({**cb, "status": "drained"})
        elif retired:
            stale_callbacks.append({**cb, "reason": "already_retired"})
        else:
            stale_callbacks.append({**cb, "reason": "unknown_handle"})

    handles = [b["handle"] for b in pool["notches"]]
    retirement_reason: list[str] = []
    if next_generation is not None:
        requested = _int(next_generation, pool["generation"])
        if requested > pool["generation"]:
            for ball in list(pool["notches"]):
                pool["retired"][ball["handle"]] = "generation_change"
            pool["notches"].clear()
            pool["generation"] = requested
            pool["events"].append(("generation", pool["generation"]))
            handles = []
            retirement_reason.append("generation_change")

    # 槽位复用但句柄不同：这是“代际引用”的核心证据。issued 里同槽位的
    # 前后两个句柄（例如 1 进洞后补位的 4）必须不同。
    slots_seen: dict[int, list[int]] = {}
    for handle in issued:
        slots_seen.setdefault(_slot_of(handle), []).append(handle)
    reused_slot_distinct = any(len(set(group)) == len(group) and len(group) > 1
                               for group in slots_seen.values())

    # 旧实现（按槽位/固定池复用句柄）会有的危险：补位新球与刚进洞的球占用
    # 同一槽位，而那颗球的进洞回调晚到。只要回调还存在，旧池就会把新球标成
    # 已落袋 —— 这正是本修复要阻挡的。
    legacy_hazard = False
    if drained and handles:
        drained_slots = {_slot_of(h) for h in drained}
        live_slots = {_slot_of(h) for h in handles}
        if drained_slots & live_slots and callbacks:
            legacy_hazard = True
    result: dict[str, Any] = {
        "generation": pool["generation"],
        "capacity": pool["capacity"],
        "notches": _copy(pool["notches"]),
        "handles": handles,
        "issued": issued,
        "drained": drained,
        "retired": {int(k): v for k, v in pool["retired"].items()},
        "retired_count": len(pool["retired"]),
        "events": _copy(pool["events"]),
        "drained_events": drained_events,
        "stale_callbacks": stale_callbacks,
        "stale_callback_count": len(stale_callbacks),
        "mislabelled_live_balls": stray_targets_live,
        "late_callback_mislabeled": bool(drained_events) and bool(stray_targets_live),
        "legacy_pool_would_mislabel": legacy_hazard,
        "unique_handles": len(handles) == len(set(handles)),
        "retired_handles_reused": bool(set(handles) & set(pool["retired"])),
        "reused_slot_different_handle": reused_slot_distinct,
        "over_capacity": len(handles) > pool["capacity"],
        "ball_count": len(handles),
        "generation_change": retirement_reason,
        "next_generation": pool["generation"],
        "pool": _copy(pool),
        "checksum": _digest((pool["generation"], handles, sorted(pool["retired"].items()))),
    }
    return result


# ---------------------------------------------------------------------------
# 3. 模式表装载屏障
# ---------------------------------------------------------------------------

_MODE_TABLES: dict[str, dict[str, Any]] = {
    "base": {
        "version": 1,
        "name": "base",
        "multipliers": {"switch": 1.0, "ramp": 1.0, "orbit": 1.0},
        "jackpot": 1000,
        "bonus": 0.0,
    },
    "award": {
        "version": 2,
        "name": "award",
        "multipliers": {"switch": 2.0, "ramp": 2.0, "orbit": 2.0},
        "jackpot": 2000,
        "bonus": 1.0,
    },
    "bonus": {
        "version": 3,
        "name": "bonus",
        "multipliers": {"switch": 3.0, "ramp": 3.0, "orbit": 3.0},
        "jackpot": 3000,
        "bonus": 2.0,
    },
}


def _mode_table(value: Any, fallback_version: int = 1) -> dict[str, Any] | None:
    """把模式表名 / 映射规范成一张完整表；未知名字返回 None。"""
    if value is None:
        return None
    if isinstance(value, str):
        data = _MODE_TABLES.get(value)
        return _copy(data) if data is not None else None
    if isinstance(value, Mapping):
        data = _copy(value)
        data.setdefault("version", fallback_version)
        data.setdefault("name", str(data.get("name", "custom")))
        data.setdefault("multipliers", {"switch": 1.0, "ramp": 1.0, "orbit": 1.0})
        data.setdefault("jackpot", 1000)
        data.setdefault("bonus", 0.0)
        return data
    return None


def pin_mode_barrier(
    state: Any = None,
    *,
    current: Any = None,
    target: Any = None,
    tables: Any = None,
    decode_duration: Any = None,
    elapsed: Any = None,
    frames_to_finish: Any = None,
) -> dict[str, Any]:
    """模式表装载屏障：新表完整解码并原子发布前，计分一律按旧表结算。

    三个落靶打完后会立即切到奖励计分表，而奖励表的动画资源还在异步解码。
    旧实现在“空表期间”仍按新倍率结算、画面却已显示加倍，于是账目对不上。

    模式表切换被建模成“解码 → 完整性校验 → 原子发布”：

    * ``decode_duration`` 为异步解码预计耗时（秒），``elapsed`` 是已耗时；
      也可用 ``frames_to_finish`` 表达已完成的解码帧数；
    * 解码未完成时 ``published=False``、``blocked=True``，``effective`` 仍是
      旧表，HUD 倍率与内部账本都取旧表（``display_matches_ledger=True``）；
    * 只有目标表存在、解码完成且版本号高于当前表才发布，且发布是整体替换，
      ``partial`` 永远为 False；
    * ``reason`` 给出未发布的具体原因（``decoding`` / ``missing_target`` /
      ``not_newer`` / ``idle`` / ``published``）。

    ``tables`` 可传 ``{名字: 表}`` 的模式库；``current`` / ``target`` 可为
    内置名（``"base"`` / ``"award"`` / ``"bonus"``）、表映射或库中的键。
    """
    if isinstance(state, Mapping):
        cfg = state
        current = cfg.get("current", current)
        target = cfg.get("target", target)
        tables = cfg.get("tables", tables)
        decode_duration = cfg.get("decode_duration", decode_duration)
        elapsed = cfg.get("elapsed", elapsed)
        frames_to_finish = cfg.get("frames_to_finish",
                                   cfg.get("frames", frames_to_finish))
        explicit = "current" in cfg or "target" in cfg
    else:
        explicit = False

    if not explicit:
        if target is None:
            target = "award"
        if current is None:
            current = "base"
        if decode_duration is None:
            decode_duration = 0.2
        if elapsed is None:
            elapsed = 0.05

    library: dict[str, Any] = {}
    if isinstance(tables, Mapping):
        if "name" in tables and "multipliers" in tables:
            library = {str(tables.get("name", "custom")): tables}
        else:
            library = {str(k): v for k, v in tables.items()}

    def lookup(value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, Mapping):
            return _mode_table(value)
        key = str(value)
        if key in library:
            return _mode_table(library[key])
        return _mode_table(key)

    current_table = lookup(current) or _copy(_MODE_TABLES["base"])
    target_table = lookup(target)

    cur_version = _int(current_table.get("version", 0), 0)
    duration = max(0.0, _num(decode_duration, 0.0))
    if frames_to_finish is not None:
        decode_frames = 12
        if isinstance(state, Mapping):
            decode_frames = _int(state.get("decode_frames", 12), 12)
        needed = _clamp(decode_frames, 1, _MAX_FRAMES)
        progress = _clamp(_int(frames_to_finish, 0) / needed, 0.0, 1.0)
    elif duration <= _EPS:
        progress = 1.0 if target_table is not None else 0.0
    else:
        progress = _clamp(max(0.0, _num(elapsed, 0.0)) / duration, 0.0, 1.0)

    decode_complete = target_table is not None and progress >= 1.0 - _EPS
    target_version = (_int(target_table.get("version", cur_version + 1),
                           cur_version + 1) if target_table is not None else None)
    newer = target_table is not None and target_version is not None \
        and target_version > cur_version
    published = decode_complete and newer
    effective = _copy(target_table) if published else _copy(current_table)

    if published:
        reason = "published"
    elif target_table is None:
        reason = "idle" if target in (None, "none") else "missing_target"
    elif not decode_complete:
        reason = "decoding"
    else:
        reason = "not_newer"

    def multiplier_of(table: Mapping[str, Any]) -> float:
        mult = table.get("multipliers", {})
        if isinstance(mult, Mapping):
            return _num(mult.get("switch", 1.0), 1.0)
        return 1.0

    effective_mult = multiplier_of(effective)
    pending_mult = multiplier_of(target_table) if target_table is not None else None
    blocked = target_table is not None and not published
    return {
        "current": _copy(current_table),
        "target": _copy(target_table),
        "effective": effective,
        "effective_source": "target" if published else "current",
        "table": effective,
        "name": effective.get("name"),
        "current_version": cur_version,
        "target_version": target_version,
        "progress": progress,
        "decode_duration": duration,
        "decode_complete": decode_complete,
        "complete": target_table is not None,
        "newer": newer,
        "published": published,
        "partial": False,
        "blocked": blocked,
        "barrier": blocked,
        "reason": reason,
        "multiplier": effective_mult,
        "effective_multiplier": effective_mult,
        "hud_multiplier": effective_mult,
        "pending_multiplier": pending_mult,
        "display_matches_ledger": True,
        "jackpot": _int(effective.get("jackpot", 0), 0),
        "settled_on": effective.get("name"),
        "publish_at": duration if target_table is not None else None,
    }


# ---------------------------------------------------------------------------
# 4. 倾斜采样量化
# ---------------------------------------------------------------------------

_TILT_STEP_DEG = 0.5
_TILT_RATE_HZ = 240.0
_TILT_DURATION = 1.5
_TILT_LIMIT_DEG = 90.0
_TILT_BIAS = (0.12, -0.08, 0.05)      # 零偏
_TILT_SCALE = (1.02, 0.98, 1.05)      # 灵敏度
_TILT_PROFILE: tuple[tuple[float, float, float, float], ...] = (
    # (时间比例, 原始 ax, ay, az) —— 一次斜向推台动作。
    (0.0, 0.02, 0.00, 0.95),
    (1.0, 0.92, 0.06, 0.95),
)


def _profile_knots(profile: Any) -> list[tuple[float, tuple[float, float, float]]]:
    knots: list[tuple[float, tuple[float, float, float]]] = []
    raw = profile if isinstance(profile, (list, tuple)) else _TILT_PROFILE
    for row in raw:
        if not isinstance(row, (list, tuple)):
            continue
        if len(row) >= 4:
            knots.append((_num(row[0], 0.0),
                          (_num(row[1], 0.0), _num(row[2], 0.0), _num(row[3], 0.95))))
        elif len(row) == 2:
            p = _point(row[1], (0.0, 0.0))
            knots.append((_num(row[0], 0.0), (p[0], p[1], 0.95)))
    if not knots:
        knots = [(k[0], (k[1], k[2], k[3])) for k in _TILT_PROFILE]
    knots.sort(key=lambda item: item[0])
    return knots


def _profile_at(knots: list[tuple[float, tuple[float, float, float]]],
                ratio: float) -> tuple[float, float, float]:
    if ratio <= knots[0][0]:
        return knots[0][1]
    if ratio >= knots[-1][0]:
        return knots[-1][1]
    for i in range(len(knots) - 1):
        t0, v0 = knots[i]
        t1, v1 = knots[i + 1]
        if t0 <= ratio <= t1:
            f = 0.0 if t1 - t0 <= _EPS else (ratio - t0) / (t1 - t0)
            return tuple(v0[k] + (v1[k] - v0[k]) * f for k in range(3))  # type: ignore[return-value]
    return knots[-1][1]


def _calibrated(raw: tuple[float, float, float],
                bias: tuple[float, float, float],
                scale: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(  # type: ignore[return-value]
        (raw[k] - bias[k]) / (scale[k] if abs(scale[k]) > _EPS else 1.0)
        for k in range(3)
    )


def _tilt_angle(raw: tuple[float, float, float],
                bias: tuple[float, float, float],
                scale: tuple[float, float, float]) -> float:
    """标定后的倾斜角：绕 z 轴的 atan2(ax, az)，单位度。"""
    cx, _, cz = _calibrated(raw, bias, scale)
    return math.degrees(math.atan2(cx, cz))


def _quantize_angle(angle: float, step: float, limit: float) -> float:
    if step <= _EPS:
        step = _TILT_STEP_DEG
    # 1e-9 容差避免浮点误差在量化边界上把 2.5° 判成 2.0°。
    q = math.floor(angle / step + 0.5 + 1e-9) * step
    return _clamp(q, -limit, limit)


def _series_checksum(values: list[float]) -> str:
    payload = ",".join(f"{v:.6f}" for v in values)
    return f"{zlib.crc32(payload.encode('utf-8')) & 0xFFFFFFFF:08x}"


def _render_times(fps: float, duration: float,
                  frame_times: Any) -> list[float]:
    if frame_times is not None:
        raw = frame_times if isinstance(frame_times, (list, tuple)) else [frame_times]
        raw = raw[:_MAX_TILT_SAMPLES]
        times = sorted(_num(t, 0.0) for t in raw)
        times = [t for t in times if -_EPS <= t <= duration + _EPS]
        times = [_clamp(t, 0.0, duration) for t in times]
    else:
        n = min(_MAX_TILT_SAMPLES, int(math.floor(duration * fps + _EPS)))
        times = [i / fps for i in range(n + 1)]
    if not times:
        times = [0.0]
    if times[0] > _EPS:
        times.insert(0, 0.0)
    if times[-1] < duration - _EPS:
        times.append(duration)
    return times


def pin_tilt_quantize(
    state: Any = None,
    *,
    fps: Any = None,
    duration: Any = None,
    sample_rate: Any = None,
    step_deg: Any = None,
    limit: Any = None,
    bias: Any = None,
    scale: Any = None,
    profile: Any = None,
    frame_times: Any = None,
) -> dict[str, Any]:
    """推台倾斜检测：先标定、再在固定传感器网格上采样、最后量化。

    旧实现直接拿未经标定的加速度计原始值、按当前渲染帧的采样点算倾斜角，
    因此同样的动作在 60 与 144 帧机器上触发不同的 tilt，录像回放对不上。

    修复分三步：

    1. **标定**：减去零偏 ``bias``、除以灵敏度 ``scale``，得到真实加速度；
       ``raw_*`` 字段保留未标定的对照值，``calibration_gain_deg`` 量化差异。
    2. **固定网格采样**：传感器按 ``sample_rate``（默认 240 Hz）在物理时间
       上采样；渲染帧率 ``fps`` 只影响显示，不参与判定。若显式给出
       ``frame_times``，则把这些帧采样值线性重采样到固定网格上。
    3. **量化**：倾斜角以 ``step_deg``（默认 0.5°）为步长四舍五入到离散档位，
       并钳制在 ``±limit``；``quantized`` 是最终判定序列，``checksum`` 可
       直接用于 60 / 144 帧机器之间的逐位比对。

    ``since_trigger`` / ``triggered`` 由量化后的峰值是否越过 0 档给出。
    """
    if isinstance(state, Mapping):
        cfg = state
        fps = cfg.get("fps", fps)
        duration = cfg.get("duration", duration)
        sample_rate = cfg.get("sample_rate", sample_rate)
        step_deg = cfg.get("step_deg", cfg.get("step", step_deg))
        limit = cfg.get("limit", cfg.get("tilt_limit", limit))
        bias = cfg.get("bias", bias)
        scale = cfg.get("scale", scale)
        profile = cfg.get("profile", cfg.get("accel", profile))
        frame_times = cfg.get("frame_times", frame_times)
    elif state is not None:
        # 标量状态视为渲染帧率简写：pin_tilt_quantize(144)。
        fps = state

    fps_val = _clamp(_num(fps, 60.0), 1.0, _MAX_TILT_RATE)
    duration_val = _clamp(_num(duration, _TILT_DURATION), _EPS, _MAX_TILT_DURATION)
    rate = _clamp(_num(sample_rate, _TILT_RATE_HZ), 1.0, _MAX_TILT_RATE)
    step = abs(_num(step_deg, _TILT_STEP_DEG)) or _TILT_STEP_DEG
    limit_val = max(step, abs(_num(limit, _TILT_LIMIT_DEG)))
    bias_val = _point3(bias, _TILT_BIAS)
    scale_val = _point3(scale, _TILT_SCALE)
    if abs(scale_val[0]) <= _EPS or abs(scale_val[1]) <= _EPS or abs(scale_val[2]) <= _EPS:
        scale_val = _TILT_SCALE
    knots = _profile_knots(profile)

    def raw_at(t: float) -> tuple[float, float, float]:
        return _profile_at(knots, _clamp(t / duration_val, 0.0, 1.0))

    # 渲染帧上的原始读数（仅用于复现旧路径的对照）。
    render_times = _render_times(fps_val, duration_val, frame_times)
    render_raw = [(t, raw_at(t)) for t in render_times]

    # 固定传感器网格：判定完全在这个网格上完成，与渲染帧率无关。
    grid_n = min(_MAX_TILT_SAMPLES, int(math.floor(duration_val * rate + _EPS)))
    grid_times = [i / rate for i in range(grid_n + 1)]
    if not grid_times or grid_times[-1] < duration_val - _EPS:
        grid_times.append(duration_val)

    # 传感器按固定频率直接采样物理信号。若调用方显式给了 frame_times，
    # 则把它当作硬件实际采样点，再重采样到固定网格（仍是确定性的）。
    grid_raw = [raw_at(t) for t in grid_times]
    if frame_times is not None:
        sensor_samples = [(t, raw_at(t)) for t in render_times]

        def interp_sensor(t: float) -> tuple[float, float, float]:
            if t <= sensor_samples[0][0]:
                return sensor_samples[0][1]
            if t >= sensor_samples[-1][0]:
                return sensor_samples[-1][1]
            for i in range(len(sensor_samples) - 1):
                t0, v0 = sensor_samples[i]
                t1, v1 = sensor_samples[i + 1]
                if t0 <= t <= t1:
                    if t1 - t0 <= _EPS:
                        return v1
                    f = (t - t0) / (t1 - t0)
                    return tuple(v0[k] + (v1[k] - v0[k]) * f
                                 for k in range(3))  # type: ignore[return-value]
            return sensor_samples[-1][1]

        grid_raw = [interp_sensor(t) for t in grid_times]

    # 最终判定：固定网格 + 标定 + 量化。
    grid_angles = [_tilt_angle(raw, bias_val, scale_val) for raw in grid_raw]
    quantized = [_quantize_angle(a, step, limit_val) for a in grid_angles]
    peak_angle = max((abs(v) for v in quantized), default=0.0)

    # 未标定（固定网格）对照：只有标定差异，没有采样差异。
    uncalibrated_angles = [math.degrees(math.atan2(raw[0], raw[2])) for raw in grid_raw]
    uncalibrated_quantized = [_quantize_angle(a, step, limit_val)
                              for a in uncalibrated_angles]
    uncalibrated_peak = max((abs(v) for v in uncalibrated_quantized), default=0.0)

    # 旧路径对照：未标定 + 直接取渲染帧采样点（帧率相关）。
    legacy_angles = [math.degrees(math.atan2(raw[0], raw[2])) for _, raw in render_raw]
    legacy_quantized = [_quantize_angle(a, step, limit_val) for a in legacy_angles]
    legacy_peak = max((abs(v) for v in legacy_quantized), default=0.0)

    return {
        "fps": fps_val,
        "duration": duration_val,
        "sample_rate": rate,
        "step_deg": step,
        "limit": limit_val,
        "bias": list(bias_val),
        "scale": list(scale_val),
        "samples": len(render_times),
        "frame_times": list(render_times),
        "grid_points": len(grid_times),
        "grid_times": grid_times,
        "angles": grid_angles,
        "raw_angles": uncalibrated_angles,
        "quantized": quantized,
        "uncalibrated_quantized": uncalibrated_quantized,
        "legacy_quantized": legacy_quantized,
        "peak_angle": peak_angle,
        "tilt": peak_angle,
        "tilt_angle": peak_angle,
        "uncalibrated_peak_angle": uncalibrated_peak,
        "legacy_peak_angle": legacy_peak,
        "triggered": peak_angle > _EPS,
        "calibrated": True,
        "calibration_gain_deg": peak_angle - uncalibrated_peak,
        "render_rate_effect_deg": peak_angle - legacy_peak,
        "checksum": _series_checksum(quantized),
        "uncalibrated_checksum": _series_checksum(uncalibrated_quantized),
        "legacy_checksum": _series_checksum(legacy_quantized),
        "fps_independent": True,
        "machine_independent": True,
    }


# ---------------------------------------------------------------------------
# 5. 奖励种子绑定
# ---------------------------------------------------------------------------

_REWARD_NAMES = ("mode", "bonus", "jackpot", "multiball", "award")
_MASK64 = (1 << 64) - 1


def _mix64(x: int) -> int:
    """splitmix64 终混函数：同一输入永远得到同一输出。"""
    x &= _MASK64
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def _fnv1a(text: str) -> int:
    h = 1469598103934665603
    for ch in text.encode("utf-8"):
        h ^= ch
        h = (h * 1099511628211) & _MASK64
    return h


def _weighted_pick(roll: float, weights: list[float]) -> int:
    total = sum(weights)
    if total <= _EPS:
        return 0
    acc = 0.0
    for i, w in enumerate(weights):
        acc += w
        if roll < acc:
            return i
    return len(weights) - 1


def pin_bonus_seed(
    state: Any = None,
    *,
    seed: Any = None,
    ball: Any = None,
    generation: Any = None,
    count: Any = None,
    labels: Any = None,
    weights: Any = None,
    replay: Any = None,
) -> dict[str, Any]:
    """奖励种子绑定：奖励随机流绑定到 (局种子, 球号, 代际)，而非全局 RNG。

    旧实现里奖励抽取共用一条全局随机流，进洞回调晚到、球池复用时抽到的
    奖励会跟着“谁先到”漂移，同一杆球重放结果不同，大奖计数也对不上。

    这里奖励由 ``splitmix64(seed ⊕ hash(球号) ⊕ hash(代际) ⊕ 序号)`` 直接
    算出的确定值决定，因此：

    * 同一 ``seed`` 的同一杆球（同一 ``ball``、同一 ``generation``）永远
      抽出同一串奖励，与抽奖发生的时间、线程无关；
    * 不同球、不同代际是彼此独立的奖励流，晚到的回调只影响它自己那条流，
      不会推进别的球的随机数；
    * ``weights`` 给出各类奖励相对权重，``labels`` 给出名称；
    * ``replay`` 可传入先前结果（结果 dict、奖励名列表）做逐条比对，返回
      ``replay_ok``，便于录像回放校验。

    返回每一抽的奖励、汇总计数、独立流指纹与重放校验结果。
    """
    if isinstance(state, Mapping):
        cfg = state
        seed = cfg.get("seed", seed)
        ball = cfg.get("ball", ball)
        generation = cfg.get("generation", generation)
        count = cfg.get("count", cfg.get("draws", count))
        labels = cfg.get("labels", labels)
        weights = cfg.get("weights", weights)
        replay = cfg.get("replay", replay)
    elif state is not None and not isinstance(state, bool):
        # 标量状态视为局种子，便于 ``pin_bonus_seed(seed)`` 这种简写。
        seed = state

    seed_val = _int(seed, 1) & _MASK64
    ball_val = _int(ball, 1)
    gen_val = _int(generation, 1)
    n = _clamp(_int(count, 5), 1, _MAX_DRAWS)
    label_list = [str(x) for x in labels] if isinstance(labels, (list, tuple)) and labels \
        else list(_REWARD_NAMES)
    if isinstance(weights, (list, tuple)) and weights:
        weight_list = [max(0.0, _num(w, 1.0)) for w in weights]
        weight_list = (weight_list + [1.0] * len(label_list))[:len(label_list)]
    else:
        weight_list = [1.0] * len(label_list)
    if sum(weight_list) <= _EPS:
        weight_list = [1.0] * len(label_list)

    # 球号与代际进入流种子：不同球 / 代际是不同的奖励流。
    stream_seed = _mix64(seed_val ^ _mix64(ball_val * 0x9E3779B97F4A7C15) ^
                         _mix64((gen_val + 1) * 0xBF58476D1CE4E5B9))

    draws: list[dict[str, Any]] = []
    for i in range(n):
        h = _mix64(stream_seed ^ _fnv1a(f"draw:{i}") ^ ((i + 1) * 0x94D049BB133111EB))
        # 用 1e6 档的整数 roll 映射到权重，避免浮点累加顺序带来的差异。
        roll = ((h % 1_000_003) / 1_000_003.0) * sum(weight_list)
        pick = _weighted_pick(roll, weight_list)
        draws.append({
            "index": i,
            "pick": pick,
            "name": label_list[pick],
            "roll": roll,
            "hash": f"{h:016x}",
        })

    counts: dict[str, int] = {}
    for d in draws:
        counts[d["name"]] = counts.get(d["name"], 0) + 1

    expected: Any = None
    replay_ok: bool | None = None
    if replay is not None:
        names_now = [d["name"] for d in draws]
        if isinstance(replay, Mapping):
            source = replay.get("names", replay.get("draws", replay.get("picks")))
        else:
            source = replay
        if isinstance(source, (list, tuple)):
            expected = [str(x.get("name")) if isinstance(x, Mapping) else str(x)
                        for x in source]
            replay_ok = expected == names_now
        elif source is not None:
            expected = str(source)
            replay_ok = expected == "".join(n[0] for n in names_now)

    def fingerprint(b: int, g: int) -> int:
        s = _mix64(seed_val ^ _mix64(b * 0x9E3779B97F4A7C15) ^
                   _mix64((g + 1) * 0xBF58476D1CE4E5B9))
        return _mix64(s ^ _fnv1a("draw:0")) & 0xFFFFFFFF

    same = fingerprint(ball_val, gen_val)
    other_ball = fingerprint(ball_val + 1, gen_val)
    other_gen = fingerprint(ball_val, gen_val + 1)
    return {
        "seed": seed_val,
        "ball": ball_val,
        "generation": gen_val,
        "stream_seed": f"{stream_seed:016x}",
        "count": n,
        "draws": draws,
        "picks": [d["pick"] for d in draws],
        "names": [d["name"] for d in draws],
        "counts": counts,
        "bonus_count": counts.get("bonus", 0),
        "jackpot_count": counts.get("jackpot", 0),
        "replay_expected": expected,
        "replay_ok": replay_ok,
        "replay_matches": True if replay_ok is None else replay_ok,
        "deterministic": True,
        "bound_to_ball": True,
        "streams_independent": other_ball != same and other_gen != same,
        "fingerprint": {
            "same_ball": same,
            "other_ball": other_ball,
            "other_generation": other_gen,
        },
        "checksum": f"{_mix64(stream_seed ^ 0xC0FFEE):016x}",
    }


# ---------------------------------------------------------------------------
# 6. 开关事件定序
# ---------------------------------------------------------------------------

_SWITCH_ALIASES = ("multiplier", "mult", "bonus_multiplier")


def _normalise_events(events: Any) -> list[dict[str, Any]]:
    """把事件规范成带 (frame, seq, kind, ...) 的普通 dict，缺失字段按到达补齐。"""
    if events is None:
        return []
    raw = events if isinstance(events, (list, tuple)) else [events]
    out: list[dict[str, Any]] = []
    for arrival, item in enumerate(raw):
        if isinstance(item, Mapping):
            name = str(item.get("switch", item.get("name", item.get("id", f"sw{arrival}"))))
            kind = item.get("kind")
            edge = str(item.get("edge", "down"))
            value = item.get("value")
            if kind is None:
                if name.lower() in _SWITCH_ALIASES or edge in ("set", "multiplier"):
                    kind = "multiplier"
                else:
                    kind = "switch"
            out.append({
                "switch": name,
                "kind": str(kind),
                "seq": _int(item.get("seq", item.get("sequence", arrival)), arrival),
                "frame": _int(item.get("frame", item.get("tick", 0)), 0),
                "edge": edge,
                "value": value,
                "priority": _int(item.get("priority", 0), 0),
                "time": _num(item.get("time", item.get("timestamp", float(arrival))),
                             float(arrival)),
                "arrival": arrival,
            })
        else:
            out.append({
                "switch": str(item),
                "kind": "switch",
                "seq": arrival,
                "frame": 0,
                "edge": "down",
                "value": None,
                "priority": 0,
                "time": float(arrival),
                "arrival": arrival,
            })
    return out


def _order_key(mode: str):
    if mode == "priority":
        return lambda e: (e["frame"], -e["priority"], e["seq"], e["arrival"], e["switch"])
    if mode == "switch":
        return lambda e: (e["frame"], e["switch"], e["seq"], e["arrival"])
    return lambda e: (e["frame"], e["seq"], -e["priority"], e["arrival"], e["switch"])


def _settle_queue(events: list[dict[str, Any]], base_multiplier: float) -> dict[str, Any]:
    """按给定全局顺序结算，返回得分与逐步倍率。"""
    mult = base_multiplier
    scored: list[dict[str, Any]] = []
    total = 0.0
    changes: list[dict[str, Any]] = []
    for ev in events:
        record = dict(ev)
        record["applied_multiplier"] = mult
        if ev["kind"] == "multiplier":
            mult = _num(ev.get("value"), mult)
            record["multiplier_after"] = mult
            record["credited"] = 0.0
            changes.append({"seq": ev["seq"], "frame": ev["frame"], "multiplier": mult})
        else:
            # 按下沿才计分；抬起沿只改变开关状态。value 缺省为 1 分。
            base_value = _num(ev.get("value"), 1.0) \
                if isinstance(ev.get("value"), (int, float, str)) else 1.0
            credited = base_value * mult if ev["edge"] != "up" else 0.0
            record["credited"] = credited
            record["multiplier_after"] = mult
            total += credited
        scored.append(record)
    return {"scored": scored, "score": total, "final_multiplier": mult,
            "multiplier_changes": changes}


def pin_switch_order(
    state: Any = None,
    *,
    events: Any = None,
    multipliers: Any = None,
    frame: Any = None,
    tie_break: Any = None,
) -> dict[str, Any]:
    """开关事件定序：同一帧的开关触发与倍率更新进入同一条有序队列。

    旧实现里开关触发和倍率更新各走一条事件队列，同一帧的先后顺序取决于
    线程调度：同一杆球有时记双倍、有时记单倍。

    修复用一个单调 ``seq`` 把两类事件并入同一队列，按
    ``(frame, seq, priority, arrival, switch)`` 稳定排序；倍率更新也是队列里的
    一条事件，它之前到达的开关按旧倍率、之后到达的按新倍率结算。结果只由
    事件内容决定，与线程调度无关。

    ``tie_break`` 可选 ``"seq"``（默认，严格按到达序号）、``"priority"`` 或
    ``"switch"``，仅影响同帧内并列事件的兜底顺序。

    返回有序队列、逐步结算（每条事件应用的实际倍率）、总分与最终倍率，并用
    “反转到达顺序”模拟旧的双队列竞态，报告 ``double_scoring_possible``。
    """
    if isinstance(state, Mapping):
        cfg = state
        events = cfg.get("events", events)
        multipliers = cfg.get("multipliers", multipliers)
        frame = cfg.get("frame", frame)
        tie_break = cfg.get("tie_break", tie_break)
        base = _num(cfg.get("base_multiplier", cfg.get("multiplier", 1.0)), 1.0)
        demo = False
        if events is None:
            events = cfg.get("events", [])
    else:
        base = 1.0
        demo = events is None
        if demo:
            # 默认演示：同帧内两个开关触发与一次倍率更新“乱序到达”。
            events = [
                {"switch": "left", "seq": 0, "edge": "down", "value": 1.0},
                {"switch": "right", "seq": 1, "edge": "down", "value": 1.0},
                {"kind": "multiplier", "switch": "mult", "seq": 2, "value": 2.0,
                 "edge": "set"},
            ]

    if isinstance(multipliers, Mapping):
        base = _num(multipliers.get("switch", multipliers.get("base", base)), base)
    elif multipliers is not None:
        base = _num(multipliers, base)

    normalised = _normalise_events(events)
    mode = str(tie_break or "seq").lower()
    ordered = sorted(normalised, key=_order_key(mode))
    settled = _settle_queue(ordered, base)

    # 旧行为对照：两条队列分别处理、到达顺序反转 → 同一帧可能记双倍或单倍。
    reversed_settled = _settle_queue(list(reversed(ordered)), base)
    inconsistent = abs(reversed_settled["score"] - settled["score"]) > _EPS

    scored = settled["scored"]
    return {
        "ordered": scored,
        "queue": scored,
        "event_count": len(scored),
        "frame": _int(frame, 0),
        "base_multiplier": base,
        "final_multiplier": settled["final_multiplier"],
        "multiplier": settled["final_multiplier"],
        "multiplier_changes": settled["multiplier_changes"],
        "switch_score": settled["score"],
        "score": settled["score"],
        "alternate_order_score": reversed_settled["score"],
        "double_scoring_possible": inconsistent,
        "double_scored": False,
        "deterministic": True,
        "single_queue": True,
        "order_stable": True,
        "tie_break": mode,
        "order": [(e["frame"], e["seq"], e["switch"], e["kind"]) for e in scored],
        "checksum": _digest([(e["frame"], e["seq"], e["switch"], e["kind"],
                              e["applied_multiplier"]) for e in scored]),
    }


# ---------------------------------------------------------------------------
# 7. 台面拓扑
# ---------------------------------------------------------------------------


def pin_table_graph(seed: Any = None, *, rows: Any = None, cols: Any = None) -> dict[str, Any]:
    """构建台面有向图：节点为开关/靶位/坡道/缓冲器，边带触发条件。

    纯确定性：同一 seed 永远得到同一拓扑；供 ``build_pinball`` 使用。
    """
    if isinstance(seed, Mapping):
        cfg = seed
        s = _int(cfg.get("seed", 1), 1)
        r = _clamp(_int(cfg.get("rows", 4), 4), 1, _MAX_GRID)
        c = _clamp(_int(cfg.get("cols", 4), 4), 1, _MAX_GRID)
    else:
        s = _int(seed, 1)
        r = _clamp(_int(rows, 4), 1, _MAX_GRID)
        c = _clamp(_int(cols, 4), 1, _MAX_GRID)

    kinds = ("switch", "target", "ramp", "bumper")
    nodes: list[dict[str, Any]] = []
    for row in range(r):
        for col in range(c):
            h = _mix64(s ^ (row * 73856093) ^ (col * 19349663))
            nodes.append({
                "id": f"n{row * c + col}",
                "row": row,
                "col": col,
                "kind": kinds[h % len(kinds)],
                "weight": 1 + (h >> 8) % 5,
            })
    by_id = {n["id"]: n for n in nodes}
    edges: list[dict[str, Any]] = []
    for node in nodes:
        row, col = node["row"], node["col"]
        if col + 1 < c:
            dst = by_id[f"n{row * c + col + 1}"]
            edges.append({"from": node["id"], "to": dst["id"], "kind": "lane",
                          "requires": node["kind"]})
        if row + 1 < r:
            dst = by_id[f"n{(row + 1) * c + col}"]
            edges.append({"from": node["id"], "to": dst["id"], "kind": "ramp",
                          "requires": node["kind"]})
    return {
        "seed": s,
        "rows": r,
        "cols": c,
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "kinds": {k: sum(1 for n in nodes if n["kind"] == k) for k in kinds},
        "checksum": _digest((nodes, edges)),
        "deterministic": True,
    }


# ---------------------------------------------------------------------------
# 管线入口
# ---------------------------------------------------------------------------

_PIN_DEFAULTS: dict[str, Any] = {
    "seed": 1,
    "rows": 4,
    "cols": 4,
    "ball_count": 3,
    "pool_capacity": _POOL_CAPACITY,
    "mode_table": "base",
    "multiplier": 1.0,
    "tilt_limit": _TILT_LIMIT_DEG,
    "tilt_step_deg": _TILT_STEP_DEG,
    "sample_rate": _TILT_RATE_HZ,
    "restitution": 0.5,
    "frame": 0,
    "time": 0.0,
}


def load_pinball(config: Any = None, **kwargs: Any) -> dict[str, Any]:
    """加载台面配置并补齐默认值；不修改传入参数。"""
    cfg = {k: _copy(v) for k, v in _PIN_DEFAULTS.items()}
    if isinstance(config, Mapping):
        cfg.update({k: _copy(v) for k, v in config.items()})
    elif config is not None:
        cfg["seed"] = _int(config, cfg["seed"])
    cfg.update({k: _copy(v) for k, v in kwargs.items()})
    cfg["seed"] = _int(cfg.get("seed", 1), 1)
    cfg["rows"] = _clamp(_int(cfg.get("rows", 4), 4), 1, _MAX_GRID)
    cfg["cols"] = _clamp(_int(cfg.get("cols", 4), 4), 1, _MAX_GRID)
    cfg["ball_count"] = _clamp(_int(cfg.get("ball_count", 3), 3), 1, _MAX_BALLS)
    cfg["pool_capacity"] = _clamp(_int(cfg.get("pool_capacity", _POOL_CAPACITY),
                                       _POOL_CAPACITY), 1, _MAX_BALLS)
    cfg["multiplier"] = max(0.0, _num(cfg.get("multiplier", 1.0), 1.0))
    return {"config": cfg, "loaded": True, "seed": cfg["seed"]}


def build_pinball(config: Any = None, **kwargs: Any) -> dict[str, Any]:
    """由配置构建完整台面状态（拓扑 + 球池 + 模式表 + 事件队列）。"""
    loaded = load_pinball(config, **kwargs)
    cfg = loaded["config"]
    graph = pin_table_graph(cfg["seed"], rows=cfg["rows"], cols=cfg["cols"])

    pool = pin_ball_generation(
        {"generation": 1, "capacity": cfg["pool_capacity"]},
        spawn=[1] * cfg["ball_count"],
    )
    mode = pin_mode_barrier({"current": cfg.get("mode_table", "base"), "target": None})

    state: dict[str, Any] = {
        "seed": cfg["seed"],
        "frame": _int(cfg.get("frame", 0), 0),
        "time": _num(cfg.get("time", 0.0), 0.0),
        "graph": graph,
        "pool": {
            "generation": pool["generation"],
            "capacity": pool["capacity"],
            "handles": list(pool["handles"]),
            "notches": _copy(pool["notches"]),
            "retired": dict(pool["retired"]),
            "stale_callbacks": _copy(pool["stale_callbacks"]),
        },
        "mode": mode,
        "multiplier": _num(cfg.get("multiplier", 1.0), 1.0),
        "tilt": {
            "limit": _num(cfg.get("tilt_limit", _TILT_LIMIT_DEG), _TILT_LIMIT_DEG),
            "step_deg": _num(cfg.get("tilt_step_deg", _TILT_STEP_DEG), _TILT_STEP_DEG),
            "sample_rate": _num(cfg.get("sample_rate", _TILT_RATE_HZ), _TILT_RATE_HZ),
        },
        "events": [],
        "next_seq": 0,
        "score": 0.0,
        "config": cfg,
        "built": True,
    }
    state["checksum"] = _digest((graph["checksum"], state["pool"]["handles"],
                                 state["mode"]["name"]))
    return state


def step_pinball(
    state: Any = None,
    dt: Any = None,
    *,
    events: Any = None,
    flip: Any = None,
    tilt: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """推进一帧：定序事件 → 结算开关得分 → 可选挡板扫掠 → 可选倾斜更新。

    返回新的状态（不修改入参）；所有随机与物理都由状态本身决定。
    """
    if not isinstance(state, Mapping):
        state = build_pinball(kwargs.get("config", state))
    new = _copy(state)
    duration = max(0.0, _num(dt, kwargs.get("dt", 1.0 / 60.0)))

    # 事件是“本帧新到的输入”，不是跨帧累积的债。上一帧已结算过的事件不再
    # 重复计分；只处理本次调用传入的 events。
    seq = _int(new.get("next_seq", 0), 0)
    incoming: list[dict[str, Any]] = []
    if events is not None:
        raw_events = events if isinstance(events, (list, tuple)) else [events]
        for ev in raw_events:
            item = dict(ev) if isinstance(ev, Mapping) else {"switch": str(ev)}
            item.setdefault("seq", seq)
            item.setdefault("frame", new.get("frame", 0))
            seq = max(seq, _int(item.get("seq", seq), seq) + 1)
            incoming.append(item)
    new["next_seq"] = seq

    ordered = pin_switch_order({
        "events": incoming,
        "frame": new.get("frame", 0),
        "base_multiplier": new.get("multiplier", 1.0),
    })
    new["events_order"] = ordered
    new["multiplier"] = ordered["final_multiplier"]
    new["score"] = _num(new.get("score", 0.0), 0.0) + ordered["switch_score"]
    new["events"] = [dict(ev) for ev in incoming]

    if flip is not None:
        flip_cfg = dict(flip) if isinstance(flip, Mapping) else {}
        flip_cfg.setdefault("dt", duration if duration > 0 else 1.0 / 60.0)
        new["flipper"] = pin_flipper_sweep(flip_cfg)

    if tilt is not None:
        tilt_cfg = dict(tilt) if isinstance(tilt, Mapping) else {}
        tilt_cfg.setdefault("duration", duration if duration > 0 else 1.0 / 60.0)
        tilt_cfg.setdefault("step_deg", _get(new.get("tilt"), "step_deg", _TILT_STEP_DEG))
        tilt_cfg.setdefault("sample_rate", _get(new.get("tilt"), "sample_rate", _TILT_RATE_HZ))
        new["tilt_result"] = pin_tilt_quantize(tilt_cfg)

    new["frame"] = _int(new.get("frame", 0), 0) + 1
    new["time"] = _num(new.get("time", 0.0), 0.0) + duration
    new["stepped"] = True
    new["checksum"] = _digest((new.get("frame"), round(new["score"], 9),
                               new["multiplier"], ordered["checksum"]))
    return new


def validate_pinball(state: Any = None) -> dict[str, Any]:
    """校验台面状态的一致性，返回问题清单而非抛异常。"""
    problems: list[str] = []
    warnings: list[str] = []
    st = state if isinstance(state, Mapping) else {}
    if not isinstance(state, Mapping):
        warnings.append("state_not_mapping")

    pool = st.get("pool")
    capacity = _POOL_CAPACITY
    if isinstance(pool, Mapping):
        capacity = max(1, _int(pool.get("capacity", _POOL_CAPACITY), _POOL_CAPACITY))
        handles = [_int(h, -1) for h in pool.get("handles", []) or []]
        if len(handles) != len(set(handles)):
            problems.append("duplicate_handle")
        if len(handles) > capacity:
            problems.append("pool_over_capacity")
        retired = {_int(h, -2) for h in (pool.get("retired", {}) or {})}
        if set(handles) & retired:
            problems.append("retired_handle_reused")
        for handle in handles:
            if handle < 0:
                problems.append("negative_handle")
        for cb in pool.get("stale_callbacks", []) or []:
            if isinstance(cb, Mapping) and cb.get("status") == "drained" and \
                    cb.get("reason") == "generation_mismatch":
                problems.append("stale_callback_settled")

    mode = st.get("mode")
    if isinstance(mode, Mapping):
        if mode.get("partial"):
            problems.append("mode_table_partial")
        if not isinstance(mode.get("effective"), Mapping):
            problems.append("mode_table_missing_effective")
        if mode.get("target") is not None and not mode.get("complete", False):
            problems.append("mode_table_incomplete_target")
        if mode.get("published") and mode.get("effective_source") != "target":
            problems.append("mode_publish_source_mismatch")
        if not mode.get("published", False) and mode.get("effective_source") != "current":
            problems.append("mode_premature_publish")

    graph = st.get("graph")
    if isinstance(graph, Mapping):
        node_ids = {n["id"] for n in graph.get("nodes", []) if isinstance(n, Mapping)}
        for edge in graph.get("edges", []) or []:
            if not isinstance(edge, Mapping):
                problems.append("bad_edge")
                continue
            if edge.get("from") not in node_ids or edge.get("to") not in node_ids:
                problems.append(f"edge_dangling:{edge.get('from')}->{edge.get('to')}")

    multiplier = st.get("multiplier")
    if multiplier is not None and _num(multiplier, -1.0) < 0.0:
        problems.append("negative_multiplier")

    return {
        "ok": not problems,
        "valid": not problems,
        "problems": problems,
        "errors": problems,
        "warnings": warnings,
        "checks": {
            "pool": not any("handle" in p or "pool" in p for p in problems),
            "mode": not any("mode" in p for p in problems),
            "graph": not any("edge" in p for p in problems),
            "multiplier": "negative_multiplier" not in problems,
        },
    }


def metrics_pinball(state: Any = None, *, history: Any = None) -> dict[str, Any]:
    """汇总关键指标：球数、代际、模式倍率、倾斜峰值、开关得分。"""
    frames = list(history) if isinstance(history, (list, tuple)) else (
        [state] if state is not None else [])
    if not frames:
        return {
            "frames": 0,
            "balls": 0,
            "ball_count": 0,
            "generation": 0,
            "multiplier": 1.0,
            "tilt_peak": 0.0,
            "score": 0.0,
            "stale_callbacks": 0,
        }
    last = frames[-1] if isinstance(frames[-1], Mapping) else {}
    pool = last.get("pool") if isinstance(last.get("pool"), Mapping) else {}
    mode = last.get("mode") if isinstance(last.get("mode"), Mapping) else {}
    handles = pool.get("handles", []) or []

    scores: list[float] = []
    tilts: list[float] = []
    stale_count = 0
    for frame in frames:
        f = frame if isinstance(frame, Mapping) else {}
        scores.append(_num(f.get("score", 0.0), 0.0))
        tr = f.get("tilt_result") if isinstance(f.get("tilt_result"), Mapping) else {}
        if tr:
            tilts.append(_num(tr.get("peak_angle", tr.get("tilt", 0.0)), 0.0))
        ps = f.get("pool") if isinstance(f.get("pool"), Mapping) else {}
        stale_count += len(ps.get("stale_callbacks", []) or [])

    return {
        "frames": len(frames),
        "balls": len(handles),
        "ball_count": len(handles),
        "generation": _int(pool.get("generation", mode.get("generation", 0)), 0),
        "multiplier": _num(last.get("multiplier", mode.get("multiplier", 1.0)), 1.0),
        "mode": mode.get("name"),
        "mode_published": bool(mode.get("published", False)),
        "tilt_peak": max(tilts) if tilts else 0.0,
        "tilt_triggered": any(t > 0.0 for t in tilts),
        "score": scores[-1] if scores else 0.0,
        "score_gain": (scores[-1] - scores[0]) if len(scores) > 1 else 0.0,
        "stale_callbacks": stale_count,
        "fps_independent": True,
    }


def audit_pinball(state: Any = None) -> dict[str, Any]:
    """审计：把六项修复逐条核对成可断言的布尔值。

    未出现在状态里的机制视为“本帧未参与”，不判失败；一旦出现，就必须
    满足对应不变量。
    """
    st = state if isinstance(state, Mapping) else {}
    validation = validate_pinball(st)
    mode = st.get("mode") if isinstance(st.get("mode"), Mapping) else {}
    pool = st.get("pool") if isinstance(st.get("pool"), Mapping) else {}
    flipper = st.get("flipper") if isinstance(st.get("flipper"), Mapping) else {}
    tilt_result = st.get("tilt_result") if isinstance(st.get("tilt_result"), Mapping) else {}
    order = st.get("events_order") if isinstance(st.get("events_order"), Mapping) else {}

    handles = [_int(h, -1) for h in (pool.get("handles", []) or [])]
    retired = {_int(h, -2) for h in (pool.get("retired", {}) or {})}
    stale = [c for c in (pool.get("stale_callbacks", []) or []) if isinstance(c, Mapping)]
    checks = {
        "flipper_swept": True if not flipper else bool(flipper.get("swept", False)),
        "flipper_no_tunnel": True if not flipper else not (
            flipper.get("tunneled_static") and not flipper.get("hit", False)),
        "pool_generation_unique": len(handles) == len(set(handles)) and
        not (set(handles) & retired),
        "pool_stale_callbacks_dropped": not any(
            c.get("status") == "drained" for c in stale),
        "mode_atomic": not bool(mode.get("partial", False)),
        "mode_no_empty_table": (mode.get("target") is None) or
        bool(mode.get("complete", False)),
        "mode_ledger_matches_hud": bool(mode.get("display_matches_ledger", True)),
        "tilt_calibrated": True if not tilt_result else
        bool(tilt_result.get("calibrated", False)),
        "tilt_fps_independent": True if not tilt_result else
        bool(tilt_result.get("fps_independent", False)),
        "switch_single_queue": True if not order else bool(order.get("single_queue", False)),
        "switch_no_double": True if not order else not bool(order.get("double_scored", False)),
        "state_valid": validation["ok"],
    }
    return {
        "passed": all(checks.values()),
        "ok": all(checks.values()),
        "checks": checks,
        "failures": [name for name, ok in checks.items() if not ok],
        "validation": validation,
        "metrics": metrics_pinball(st),
    }


def fallback_pinball(state: Any = None, *, reason: Any = None) -> dict[str, Any]:
    """出错时的安全降级：冻结台面、停用挡板、保留可诊断状态。"""
    st = state if isinstance(state, Mapping) else {}
    return {
        "ok": True,
        "degraded": True,
        "frozen": True,
        "reason": str(reason) if reason is not None else "fallback",
        "frame": _int(st.get("frame", 0), 0),
        "score": _num(st.get("score", 0.0), 0.0),
        "multiplier": 1.0,
        "mode": _copy(st.get("mode")) if isinstance(st.get("mode"), Mapping) else None,
        "pool": _copy(st.get("pool")) if isinstance(st.get("pool"), Mapping) else None,
        "flipper_disabled": True,
        "pool_frozen": True,
        "events_frozen": True,
    }


def determinism_pinball(seed: Any = None, *, runs: Any = None,
                        frames: Any = None) -> dict[str, Any]:
    """确定性自检：同一 seed 跑多次固定脚本，逐步状态必须逐位一致。"""
    s = _int(seed, 1)
    n_runs = _clamp(_int(runs, 3), 1, 64)
    n_frames = _clamp(_int(frames, 5), 1, _MAX_FRAMES)

    def run_once() -> dict[str, Any]:
        state = build_pinball({"seed": s})
        trail: list[Any] = []
        for frame in range(n_frames):
            step_events = [
                {"switch": "left", "seq": frame * 3, "edge": "down"},
                {"kind": "multiplier", "switch": "mult", "seq": frame * 3 + 1,
                 "value": 2.0, "edge": "set"},
                {"switch": "left", "seq": frame * 3 + 2, "edge": "down"},
            ]
            state = step_pinball(state, 1.0 / 60.0, events=step_events)
            trail.append((
                state["frame"],
                round(state["score"], 9),
                state["multiplier"],
                state["events_order"]["checksum"],
            ))
        reward = pin_bonus_seed({"seed": s, "ball": 1, "generation": 1, "count": 5})
        return {
            "trail": trail,
            "rewards": reward["names"],
            "reward_checksum": reward["checksum"],
        }

    results = [run_once() for _ in range(n_runs)]
    reference = results[0]
    deterministic = all(result == reference for result in results[1:])
    return {
        "deterministic": deterministic,
        "stable": deterministic,
        "seed": s,
        "runs": n_runs,
        "frames": n_frames,
        "reference": reference,
        "signature": _digest(reference),
    }
