"""Console UI localisation (English source strings, Simplified Chinese table).

The console code keeps writing English; translation happens where text is *rendered*
(:func:`skydive.mac.console_ui._classes` ``attr()``, placeholders, tooltips, alerts, menus, the
overlay markers). :func:`tr` tries, in order:

1. an exact entry of :data:`ZH`;
2. a regex rule of :data:`ZH_RULES` (sentences with numbers / names inside);
3. splitting on `` · `` / `` — `` and translating each segment (kept only if a segment matched);
4. the text unchanged -- model output (``say`` / ``think`` / ``click(980,410)``) and anything
   unknown passes through untouched.

``--lang auto`` (default) follows the macOS preferred language (``zh*`` -> Chinese).
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Callable, Dict, List, Optional, Pattern, Tuple, Union

LANGS = ("auto", "zh", "en")

_lang = "en"
_cache: Dict[str, str] = {}
_listeners: List[Callable[[str], None]] = []


def system_lang() -> str:
    """``zh`` when the first macOS preferred language (or ``LANG``) is Chinese, else ``en``."""
    first = ""
    try:
        from Foundation import NSLocale  # type: ignore[import-not-found]

        langs = NSLocale.preferredLanguages()
        if langs is not None and len(langs):
            first = str(langs[0])
    except Exception:
        try:
            out = subprocess.run(["defaults", "read", "-g", "AppleLanguages"], capture_output=True, text=True, timeout=2)
            m = re.search(r'"?([A-Za-z]{2}[-_A-Za-z]*)"?', out.stdout or "")
            first = m.group(1) if m else ""
        except Exception:
            first = ""
    if not first:
        first = os.environ.get("LC_ALL") or os.environ.get("LANG") or ""
    return "zh" if first.lower().startswith("zh") else "en"


def resolve_lang(value: Optional[str]) -> str:
    v = (value or "auto").strip().lower()
    if v.startswith("zh"):
        return "zh"
    if v.startswith("en"):
        return "en"
    return system_lang()


def set_lang(value: Optional[str]) -> str:
    """Set the UI language (``auto`` / ``zh`` / ``en``); returns the resolved ``zh`` / ``en``."""
    global _lang
    lang = resolve_lang(value)
    if lang != _lang:
        _lang = lang
        _cache.clear()
        for fn in list(_listeners):
            try:
                fn(lang)
            except Exception:
                pass
    return _lang


def get_lang() -> str:
    return _lang


def on_change(fn: Callable[[str], None]) -> None:
    _listeners.append(fn)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

ZH: Dict[str, str] = {
    # orb / status
    "Thinking": "思考中",
    "Acting": "执行中",
    "Watching": "观察中",
    "Paused": "已暂停",
    "Held": "暂缓",
    "You have the mouse": "你在用鼠标",
    "Stopping": "正在停止",
    "Stopping…": "正在停止…",
    "Error": "出错",
    "Loading": "加载中",
    "Ready": "就绪",
    "Running": "运行中",
    "Idle": "空闲",
    "Done": "完成",
    "Stopped": "已停止",
    "Starting…": "启动中…",
    "Closing…": "正在关闭…",
    "Checking capture…": "正在检查截屏…",
    "Loading model…": "正在加载模型…",
    "Loading the model…": "正在加载模型…",
    "Checking that the model can't see this bar…": "正在确认模型看不到这个输入条…",
    # pill segments
    "mouse": "鼠标",
    "draft": "有草稿",
    "composing": "正在输入",
    "console focus": "控制台占着焦点",
    "typing in the console": "在控制台打字",
    "draft in the console": "控制台有草稿",
    "mouse in use": "鼠标在用",
    "console has keyboard focus": "控制台占着键盘焦点",
    "Paused from the console": "已从控制台暂停",
    # hold reasons
    "you were typing": "你在打字",
    "input box focused": "输入框有焦点",
    "draft in the box": "输入框有草稿",
    "paused": "已暂停",
    "new message": "有新消息",
    "console had focus": "控制台占着焦点",
    "under the console": "在控制台下面",
    "under the input bar": "在输入条下面",
    "target under the console window": "目标在控制台窗口下面",
    "target under the console bar": "目标在输入条下面",
    # outcome badges / marker tags
    "Executed": "已执行",
    "Dry-run": "演练",
    "Execute": "执行",
    "● Execute": "● 执行",
    "Declined": "已拒绝",
    "Failed": "失败",
    "Skipped": "已跳过",
    "Not executed": "未执行",
    "Not executed · incomplete or invalid action": "未执行 · 动作不完整或无效",
    "screen changed": "屏幕已变化",
    "Blocked": "已拦截",
    "executed": "已执行",
    "dry-run": "演练",
    "blocked": "已拦截",
    "declined": "已拒绝",
    "dispatch error": "发送出错",
    "terminate": "结束",
    "refused": "已拒答",
    "zoom": "放大",
    "Refused": "已拒答",
    "Zoom": "放大",
    "Zoom skipped": "放大已跳过",
    "depth limit": "已达放大层数上限",
    "invalid region": "区域无效",
    "after zoom": "放大后点击",
    "viewed": "已看放大图",
    "Task refused": "任务已拒答",
    "zoom_ready": "已放大",
    "zoom_depth_limit": "已达放大层数上限",
    "invalid_zoom_bbox": "放大区域无效",
    "zoomed view (click to open)": "放大视图（点击查看）",
    "Confirm?": "确认？",
    "DRY": "演练",
    "EXEC": "执行",
    "REC": "录制",
    "TASK": "任务",
    # timeline / toasts
    "Context compacted": "上下文已压缩",
    "open replay ›": "打开回放 ›",
    "New task": "新任务",
    "Sent": "已发送",
    "waiting for the next tick": "等待下一步",
    "Delivered to the model": "已送达模型",
    "recording": "录制中",
    "No task yet": "还没有任务",
    "No task yet — type one below": "还没有任务——在下方输入一个",
    "Waited briefly": "稍等了一下",
    "Type a goal and press Enter to start": "输入目标后回车开始",
    "Dry-run by default": "默认演练模式",
    "While a task runs, typing pauses the agent": "任务运行时，打字会暂停模型",
    "Enter sends": "回车发送",
    "Esc resumes": "Esc 继续",
    "Esc Esc stops": "连按两次 Esc 停止",
    "Enter starts a new task": "回车开始新任务",
    "Enter sends to the model": "回车发给模型",
    "Enter starts the task": "回车开始任务",
    "Gave keyboard focus back to the page so the agent can type.": "已把键盘焦点还给页面，模型可以继续打字。",
    "Execute is disabled for this console.": "此控制台禁止执行模式。",
    "Click Execute again to send real clicks and typing to this screen. Esc Esc stops.":
        "再点一次「执行」会向这块屏幕发送真实的点击和输入。连按两次 Esc 停止。",
    "Not ready yet (model still loading, or the console is in an error state).": "还没准备好（模型还在加载，或控制台出错了）。",
    "The console moved onto the agent's display: switched to Dry-run.": "控制台被移到了模型操作的屏幕上：已切回演练模式。",
    "The console overlaps the agent's display; actions aimed under it are blocked.": "控制台和模型操作的屏幕重叠：目标在它下面的动作会被拦截。",
    "Mode → Dry-run (nothing is sent to the OS)": "模式 → 演练（不会向系统发送任何操作）",
    "Mode → Execute (real clicks and typing)": "模式 → 执行（真实点击和输入）",
    "Typing held: the console still had keyboard focus. Click the app the agent works in, or press Esc.":
        "打字已暂缓：控制台还占着键盘焦点。点一下模型正在用的应用，或按 Esc。",
    "Typing held: the console has keyboard focus. Click the app the agent works in, or press Esc.":
        "打字已暂缓：控制台占着键盘焦点。点一下模型正在用的应用，或按 Esc。",
    "Paused by you. Click ▶ (Resume) or type /go to continue.": "已被你暂停。点 ▶（继续）或输入 /go 继续。",
    "Held: you moved the mouse on the agent's screen. Resumes as soon as the mouse is still.":
        "已暂缓：你在模型操作的屏幕上动了鼠标。鼠标停下后自动继续。",
    "Paused: unsent text in the box. Enter sends it": "已暂停：输入框里有未发送的文字。回车发送",
    "Esc resumes now": "Esc 立即继续",
    "Paused while the input box is focused. Type a hint and press Enter": "输入框有焦点，已暂停。输入提示后回车",
    "Paused while you type. Enter sends it to the model": "你在打字，已暂停。回车发给模型",
    "Esc resumes without sending.": "Esc 不发送直接继续。",
    "Timeline cleared": "已清空历史",
    "Timeline cleared — type the new task": "已清空历史——输入新任务",
    # placeholders
    "Describe a task for the agent…": "描述一个任务…",
    "Message the agent…": "给模型发消息…",
    "Message the agent": "给模型发消息",
    "typing pauses it": "打字时会暂停它",
    "Ask SkyDuplex to do something on this screen…": "让 SkyDuplex 在这块屏幕上做点什么…",
    "New task goal… (Enter starts it)": "新任务目标…（回车开始）",
    # tooltips
    "Send (Enter)": "发送（回车）",
    "Pause the agent (/pause)": "暂停（/pause）",
    "Resume (Esc, /go)": "继续（Esc，/go）",
    "Stop the task (Esc Esc, /stop)": "停止任务（连按两次 Esc，/stop）",
    "Show the timeline": "展开明细",
    "Hide the timeline": "收起明细",
    "Open the replay of the current / last task": "打开当前／上一个任务的回放",
    "New task: type a goal and press Enter": "新任务：输入目标后回车",
    "Clear the history and start a new task": "清空历史并开始新任务",
    # alerts
    "Execute is disabled": "执行模式已禁用",
    "The console has to share the agent's display (only one display). Model clicks could land on the console. Relaunch with --allow-console-on-target to override.":
        "控制台只能和模型共用同一块屏幕，模型的点击可能落在控制台上。如需强制开启，请加 --allow-console-on-target 重新启动。",
    "Switch to Execute?": "切换到执行模式？",
    "Cancel": "取消",
    "Replay opened": "已打开回放",
    # task end reasons
    "finished": "已完成",
    "stopped by you": "被你停止",
    "stopped (Esc Esc)": "已停止（连按两次 Esc）",
    "replaced by a new task": "被新任务替换",
    "console closed": "控制台已关闭",
    # menus
    "Quit SkyDuplex Console": "退出 SkyDuplex 控制台",
    "Edit": "编辑",
    "Undo": "撤销",
    "Cut": "剪切",
    "Copy": "拷贝",
    "Paste": "粘贴",
    "Select All": "全选",
    "Pause": "暂停",
    "Resume": "继续",
    "Stop task": "停止任务",
    "Clear & new task": "清空并新建任务",
    "Show timeline": "展开明细",
    "Hide timeline": "收起明细",
    "Open replay": "打开回放",
    "Settings…": "设置…",
    "Language": "语言",
    "Auto (system)": "自动（跟随系统）",
    "Quit": "退出",
    "Show console": "显示控制台",
    # settings window
    "SkyDuplex Console Settings": "SkyDuplex 控制台设置",
    "Settings": "设置",
    "Layout": "界面",
    "Auto": "自动",
    "Two windows (split)": "双窗口",
    "Single screen (overlay)": "单屏悬浮",
    "Backend": "推理后端",
    "llama.cpp in-process (native, matches training; recommended)": "llama.cpp 进程内原生（与训练一致，推荐）",
    "llama-server — compat mode (input differs from training; not recommended)": "llama-server 兼容模式（与训练输入不一致，不推荐）",
    "PyTorch (local)": "PyTorch（本地）",
    "WebSocket server": "WebSocket 推理服务",
    "Uses the server address supplied by the app launcher or --ws-url.": "使用应用启动器或 --ws-url 指定的推理服务地址。",
    "GGUF model": "GGUF 模型",
    "mmproj": "mmproj 视觉投影",
    "llama-server URL": "llama-server 地址",
    "PyTorch model dir": "PyTorch 模型目录",
    "Choose…": "选择…",
    "Start in": "启动模式",
    "Allow Execute": "允许执行模式",
    "Max ticks (0 = no limit)": "最大步数（0 = 不限）",
    "Record each task": "录制每个任务",
    "Runs dir": "录制目录",
    "Console display": "控制台所在显示器",
    "Dock icon": "Dock 图标",
    "Show a Dock icon while running": "运行时在 Dock 显示图标",
    "Launch": "启动",
    "Save": "保存",
    "Restart now": "立即重启",
    "Saved.": "已保存。",
    "Saved. Some changes apply after a restart.": "已保存。部分改动重启后生效。",
    "Command-line flags override these settings.": "命令行参数优先于这里的设置。",
    "Not set": "未设置",
    "Display": "显示器",
    "File not found": "文件不存在",
    # sensitive-action confirmation
    "presses Enter": "会按回车",
    "high-risk keys or text": "高风险按键或文字",
    "every action": "每步确认",
    "Esc or click cancels": "Esc 或点击取消",
    "Enter allows": "回车允许",
    "Enter: go now": "回车立即执行",
    "Esc cancels": "Esc 取消",
    "cancelled by you": "被你取消",
    "Allow ⏎": "允许 ⏎",
    "Go now ⏎": "立即执行 ⏎",
    "Allow": "允许",
    "Sensitive actions": "敏感动作确认",
    "Off": "关闭",
    "Countdown": "倒计时",
    "Confirm every action": "每步确认",
    "Countdown seconds": "倒计时秒数",
    "Focus input hotkey": "唤出输入条快捷键",
    "Action pace": "动作速度",
    "Target-change check": "目标变化检查",
    "Before clicking": "点击前检查",
    "Only if the target's pixels changed": "仅目标像素变化时拦截",
    "Strict (model features)": "严格（模型特征）",
    "Pixels changed": "像素变化",
    "Strict": "严格",
    "Clicks even if the target changed while the model was deciding. Fastest.": "模型思考期间目标变了也照样点击，最快。",
    "Holds a click only when the pixels around its target really changed.": "只有点击目标周围的像素真的变了才拦下。",
    "The model's own check; can hold clicks over changes elsewhere on the page.": "模型自带的检查；页面别处有变化也可能把点击拦下。",
    "Normal": "正常",
    "Slow (pause before each action)": "慢速（每个动作前稍停，便于看清）",
    "Pause / resume hotkey": "暂停／继续快捷键",
    "Notify when a task ends": "任务结束时通知",
    "Play a sound when a task ends": "任务结束时播放提示音",
    "e.g. alt+space, ctrl+alt+k; empty = off": "例如 alt+space、ctrl+alt+k；留空表示关闭",
    "empty = off": "留空表示关闭",
    "Execute only. Countdown: Enter / send / delete-like actions wait a few seconds (Esc or a click cancels; keyword heuristic).":
        "仅执行模式生效。倒计时：回车、发送、删除这类动作先等几秒（Esc 或点击可取消；基于关键词的启发式判断）。",
    "Environment check": "环境体检",
    "Re-check": "重新检查",
    "Granted": "已授权",
    "Not granted": "未授权",
    "Unknown": "未知",
    "OK": "正常",
    "Open System Settings": "打开系统设置",
    "Fix the red items before launching.": "启动前请先处理红色项目。",
    "Screen Recording": "屏幕录制",
    "Accessibility": "辅助功能",
    "Enable SkyDuplex. If already enabled, remove it with −, add the installed SkyDuplex.app again, then quit and reopen it.": "请开启 SkyDuplex。若已开启仍无效，点减号移除旧条目，重新添加当前的 SkyDuplex.app，再退出并重新打开应用。",
    "Input Monitoring": "输入监控",
    "Not readable": "无法读取",
    "Not found": "未找到",
    "main": "主屏",
    "Grant it in System Settings, then restart the app that launched SkyDuplex": "请在系统设置中授权，然后重启启动 SkyDuplex 的应用",
    # settings window: sections, groups, notes
    "General": "常用",
    "Model": "模型",
    "Safety": "安全",
    "Shortcuts & Alerts": "快捷键与通知",
    "Recording": "录制",
    "Permissions & Setup": "权限与环境",
    "Console": "控制台",
    "When launching": "启动时",
    "Inference backend": "推理后端",
    "Model location": "模型位置",
    "Confirmation": "确认方式",
    "Pace & limits": "速度与上限",
    "Keyboard shortcuts": "键盘快捷键",
    "Notifications": "通知",
    "App icon": "应用图标",
    "Task recordings": "任务录制",
    "Permissions": "权限",
    "Model files": "模型文件",
    "Applies in Execute mode only; risky actions are spotted by keywords.": "仅在执行模式下生效；高风险动作按关键词识别。",
    "Two windows": "双窗口",
    "Single screen": "单屏",
    "Every action": "每步确认",
    "Slow": "慢速",
    "Two windows when a second display is connected, otherwise single screen.": "接了第二块显示器时用双窗口，否则用单屏。",
    "A console window with the full timeline, on another display.": "在另一块显示器上打开带完整时间线的控制台窗口。",
    "One screen: actions drawn on the page, a floating input bar and status capsule.": "只用一块屏幕：动作直接画在页面上，配悬浮输入条和状态胶囊。",
    "Actions run without asking.": "动作直接执行，不再询问。",
    "Enter / send / delete-like actions wait a few seconds; Esc or a click cancels.": "回车、发送、删除这类动作先等几秒；Esc 或点击可取消。",
    "Every action waits for your OK.": "每个动作都等你确认后再执行。",
    "Actions run as soon as the model decides.": "模型决定后立即执行。",
    "Pauses briefly before each action so you can follow along.": "每个动作前稍停一下，便于看清。",
    "llama.cpp (native)": "llama.cpp 原生",
    "Recommended": "推荐",
    "Runs in-process with the same input as training. Needs the GGUF model and mmproj.": "在进程内运行，输入与训练一致。需要 GGUF 模型和 mmproj。",
    "llama-server (HTTP)": "llama-server（HTTP）",
    "Compat mode, differs from training": "兼容模式，与训练不一致",
    "Talks to llama-server over HTTP. Its input differs from training, so results can be worse.": "通过 HTTP 调用 llama-server。输入与训练不一致，效果可能变差。",
    "Loads a PyTorch checkpoint (folder or Hugging Face repo id). Slow on a Mac; mainly for development.":
        "加载 PyTorch 权重（本地目录或 Hugging Face 仓库 ID）。Mac 上较慢，主要用于开发。",
    "Language model weights (.gguf)": "语言模型权重（.gguf）",
    "Vision projector (.gguf)": "视觉投影权重（.gguf）",
    "Address of a running llama-server; empty = use the GGUF files.": "已在运行的 llama-server 地址；留空则改用 GGUF 文件。",
    "Local folder or Hugging Face repo id": "本地目录或 Hugging Face 仓库 ID",
    "Dry-run shows what the agent would do without clicking or typing.": "演练只展示模型打算做什么，不会真的点击或输入。",
    "Off keeps the console in Dry-run: nothing is sent to your Mac.": "关闭后控制台只能演练，不会向这台 Mac 发送任何操作。",
    "A task stops after this many steps.": "任务达到这个步数后停止。",
    "Saves screenshots and actions of every task for replay.": "保存每个任务的截图和动作，便于回放。",
    "Where the console window goes in the two-window layout.": "双窗口模式下控制台所在的屏幕。",
    "Brings up the input bar from any app. Empty = off.": "在任何应用里唤出输入条。留空表示关闭。",
    "Pauses or resumes the running task. Empty = off.": "暂停或继续正在运行的任务。留空表示关闭。",
    "Ready to go": "一切就绪",
    "All set": "一切就绪",
    "The model files and permissions are all set.": "模型文件和权限都已就绪。",
    "1 item needs attention": "1 项需要处理",
    "Fix…": "去处理",
    "Show the environment check": "查看环境体检",
    "Go to the first item that needs attention": "跳到第一项需要处理的设置",
    "Show": "查看",
    "Open folder": "打开目录",
    "Applies after restart": "重启后生效",
    "Not set — choose a file": "未设置——请选择文件",
    "Not set — choose a folder": "未设置——请选择文件夹",
    "Created on first recording": "首次录制时创建",
    "Recent tasks": "最近任务",
    "Open runs folder": "打开录制目录",
    "No recordings yet": "还没有录制",
    "Copy timeline as Markdown": "复制时间线（Markdown）",
    "Export timeline…": "导出时间线…",
    "Timeline copied as Markdown": "时间线已复制为 Markdown",
    "Allow the pending action": "允许待确认的动作",
    "Pause / Resume": "暂停／继续",
    "Some checks failed": "部分检查未通过",
    "Task finished": "任务完成",
    "Task stopped": "任务已停止",
    "Task error": "任务出错",
    "Replay: menu bar → Recent tasks": "回放：菜单栏 → 最近任务",
    # settings: task hint
    "Model instructions": "给模型的提示",
    "Task hint": "任务提示",
    "Added after every new task you type, so the model knows to open apps with Spotlight (cmd+space, type the name, Enter). Applies from the next task. Empty = off.":
        "附在你输入的每个新任务后面，让模型知道用聚焦搜索打开应用（cmd+space，输入应用名，回车）。从下一个任务起生效。留空表示关闭。",
    "app-launch hint on": "已附打开应用提示",
    # live status panel ("Skipped" / "Thinking" / "Acting" are shared with the entries above)
    "KV cache": "KV 缓存",
    "Compactions": "压缩次数",
    "Vision": "视觉输入",
    "Keyframe": "关键帧",
    "Sparse": "稀疏",
    "Last tick": "上一步耗时",
    "Capture": "截屏",
    "Vision + prefill": "视觉编码+预填充",
    "Decode": "解码",
    "Guard": "校验",
    "Dispatch": "派发",
    "Ack encode": "确认帧编码",
    "Recent ticks": "最近步",
    "Last action": "上一个动作",
    "Thinking…": "思考中…",
    "Thought": "思考",
    "Replying…": "回复中…",
    "Acting…": "执行中…",
    "Reply": "回复",
    "Action": "动作",
    "Last thought": "上一段思考",
    "Peak": "峰值",
    "Sleeping": "休眠中",
    "Task complete — sleeping at 0 FPS. Type a follow-up task to wake, or click Stop.": "任务完成，已休眠（不截屏、不调用模型）。输入新任务即可唤醒，或点停止。",
    "Soft": "软阈值",
    "Hard": "硬阈值",
    "Act": "动作",
    "Say": "说话",
    "Wait": "等待",
    "Guard passed": "校验通过",
    "Screen changed": "屏幕已变化",
    "User input": "用户输入",
    "Invalid zoom": "放大区域无效",
    "Zoom limit": "放大层数上限",
    "Status panel": "状态面板",
    # voice input
    "Voice input": "语音输入",
    "Voice input hotkey": "语音输入快捷键",
    "e.g. ctrl+alt+space; empty = off": "例如 ctrl+alt+space；留空 = 关闭",
    "Hold to speak, release to send what you said. The agent pauses while you speak.": "按住说话，松开就把说的话发出去。说话期间模型暂停。",
    "Voice hotkey behaviour": "语音快捷键方式",
    "Hold to talk": "按住说话",
    "Press to start, press again to send": "按一下开始，再按一下发送",
    "Press twice": "按两下",
    "Speak while holding the key; releasing it sends the text.": "按住快捷键说话，松开即发送。",
    "Press once to start speaking, press again to send.": "按一下开始说话，再按一下发送。",
    "Speech service": "语音识别服务",
    "Fallback speech service": "备用语音识别服务",
    "Alibaba Cloud Model Studio (DashScope)": "阿里云百炼（DashScope）",
    "Google Gemini Live": "谷歌 Gemini Live",
    "Alibaba Cloud": "阿里云百炼",
    "Google Gemini": "谷歌 Gemini",
    "None": "无",
    "Needs DASHSCOPE_API_KEY and DASHSCOPE_WORKSPACE, or GEMINI_API_KEY, in the environment.":
        "需要在环境变量里设置 DASHSCOPE_API_KEY 和 DASHSCOPE_WORKSPACE，或 GEMINI_API_KEY。",
    "Gets the same recording if the first service fails.": "第一个服务失败时，把同一段录音交给它识别。",
    "If the speech service fails, nothing is sent.": "语音识别失败时不发送任何内容。",
    "DashScope model": "百炼模型",
    "Gemini model": "Gemini 模型",
    "qwen-audio-3.1-asr-flash, fun-asr-realtime, …": "qwen-audio-3.1-asr-flash、fun-asr-realtime 等",
    "Hot words": "热词",
    "names, apps, terms; comma-separated": "人名、应用名、术语，用逗号分隔",
    "Names and terms the Alibaba Cloud service should spell exactly like this.": "让阿里云识别时按这里的写法输出的人名和术语。",
    "Listening": "正在听",
    "Recognizing…": "正在识别…",
    "Speak now": "请说话",
    "Esc cancels": "Esc 取消",
    "Recognizing what you said": "正在识别你说的话",
    "Voice input failed": "语音输入失败",
    "Voice input: no speech service configured — set DASHSCOPE_API_KEY (and DASHSCOPE_WORKSPACE) or GEMINI_API_KEY.":
        "语音输入：未配置语音识别服务——请设置 DASHSCOPE_API_KEY（及 DASHSCOPE_WORKSPACE）或 GEMINI_API_KEY。",
    "Voice input: no audio recorded (key released too soon?).": "语音输入：没有录到声音（快捷键松得太快？）。",
    "Voice input: no speech recognized.": "语音输入：没有识别出文字。",
    "Microphone permission requested — allow it in the macOS prompt, then try again.": "已请求麦克风权限——请在 macOS 弹窗里允许，然后再试一次。",
    "Microphone access is off — System Settings › Privacy & Security › Microphone.": "麦克风权限已关闭——系统设置 › 隐私与安全性 › 麦克风。",
    "Voice input needs AVFoundation: pip install -e '.[mac,voice]'": "语音输入需要 AVFoundation：pip install -e '.[mac,voice]'",
    "No microphone input available.": "没有可用的麦克风输入。",
    "DashScope voice input needs the SDK: pip install -e '.[mac,voice]'": "百炼语音输入需要安装 SDK：pip install -e '.[mac,voice]'",
    "Gemini voice input needs the SDK: pip install -e '.[mac,voice]'": "Gemini 语音输入需要安装 SDK：pip install -e '.[mac,voice]'",
}

Rule = Tuple[Pattern[str], Union[str, Callable[["re.Match[str]"], str]]]

ZH_RULES: List[Rule] = [
    (re.compile(r"^Waiting for the screen to change… (\S+) s$"), r"等待屏幕变化… \1 秒"),
    (re.compile(r"^(\d+) checks$"), r"已检查 \1 次"),
    (re.compile(r"^Waited (\S+) s$"), r"等了 \1 秒"),
    (re.compile(r"^Task (\d+) started$"), r"任务 \1 已开始"),
    (re.compile(r"^(\d+) ticks$"), r"\1 步"),
    (re.compile(r"^auto-resumes in (\d+) s\.$"), r"\1 秒后自动继续。"),
    (re.compile(r"^resumes in (\d+) s if you don't type\.$"), r"不打字的话 \1 秒后继续。"),
    (re.compile(r"^Context compacted → (\d+) tokens$"), r"上下文已压缩 → \1 tokens"),
    (re.compile(r"^Gave keyboard focus back to (.+) so the agent can type\.$"),
     lambda m: f"已把键盘焦点还给{_tr_name(m.group(1))}，模型可以继续打字。"),
    (re.compile(r"^Not available: (.*)$", re.S), r"不可用：\1"),
    (re.compile(r"^Could not build the replay: (.*)$", re.S), r"无法生成回放：\1"),
    (re.compile(r"^The model's clicks and typing will be sent to the display (.+) pt\. Typing in the console pauses it; Esc Esc stops the task\.$"),
     r"模型的点击和输入将发送到 \1 pt 的屏幕。在控制台打字会暂停它；连按两次 Esc 停止任务。"),
    (re.compile(r"^Held · (.+)$"), lambda m: "暂缓 · " + tr(m.group(1))),
    (re.compile(r"^Blocked · (.+)$"), lambda m: "已拦截 · " + tr(m.group(1))),
    (re.compile(r"^Task (\d+) (finished|refused|stopped by you|stopped \(Esc Esc\)|replaced by a new task|console closed|stopped: .+|max_ticks \(\d+\)|error)$"),
     lambda m: f"任务 {m.group(1)} " + _tr_reason(m.group(2))),
    (re.compile(r"^Display (\d+)$"), r"显示器 \1"),
    (re.compile(r"^Refused: (.*)$", re.S), r"已拒答：\1"),
    (re.compile(r"^(\d+) items need attention$"), r"\1 项需要处理"),
    (re.compile(r"^intent “(.+)”$"), r"意图「\1」"),
    (re.compile(r"^Waiting (\d+) s$"), r"已等待 \1 秒"),
    (re.compile(r"^next check in (\d+) s$"), r"\1 秒后再看"),
    (re.compile(r"^Grant it to “(.+)” \(the app that launched SkyDuplex\), then restart it$"), r"请授权给「\1」（启动 SkyDuplex 的应用），然后重启它"),
    (re.compile(r"^Voice input: no answer from the speech service within (\d+) s\.$"), r"语音输入：语音识别服务 \1 秒内没有返回结果。"),
    (re.compile(r"^Microphone error: (.*)$", re.S), r"麦克风出错：\1"),
    (re.compile(r"^Could not start the microphone: (.*)$", re.S), r"无法启动麦克风：\1"),
]


def _tr_name(name: str) -> str:
    return "模型正在用的应用" if name == "the agent's app" else name


def _tr_reason(reason: str) -> str:
    if reason in ZH:
        return ZH[reason]
    m = re.match(r"^max_ticks \((\d+)\)$", reason)
    if m:
        return f"已达步数上限（{m.group(1)}）"
    if reason == "error":
        return "出错"
    return reason


_SEP = re.compile(r"( · | — )")


def _tr_zh(text: str) -> str:
    hit = ZH.get(text)
    if hit is not None:
        return hit
    stripped = text.strip()
    if stripped != text and stripped in ZH:
        return text.replace(stripped, ZH[stripped])
    for pat, rep in ZH_RULES:
        m = pat.match(text)
        if m:
            return rep(m) if callable(rep) else m.expand(rep)
    parts = _SEP.split(text)
    if len(parts) > 1:
        out, changed = [], False
        for i, seg in enumerate(parts):
            if i % 2 == 1:
                out.append(seg)
                continue
            t = _tr_zh(seg) if seg else seg
            changed = changed or (t != seg)
            out.append(t)
        if changed:
            return "".join(out)
    # "<sentence>. <sentence>" banners formatted at runtime ("…Enter sends it · Esc resumes · auto-resumes in 7 s.")
    return text


def tr(text: Optional[str]) -> str:
    """Translate a UI string for the current language (identity in English / for unknown text)."""
    if text is None:
        return ""
    if _lang != "zh" or not isinstance(text, str) or not text:
        return text if isinstance(text, str) else str(text)
    hit = _cache.get(text)
    if hit is not None:
        return hit
    out = _tr_zh(text)
    if len(_cache) > 4000:
        _cache.clear()
    _cache[text] = out
    return out


def translated(text: str, lang: str = "zh") -> bool:
    """True when ``text`` has a translation in ``lang`` (used by tests)."""
    global _lang
    prev = _lang
    _lang = lang
    try:
        _cache.clear()
        return tr(text) != text
    finally:
        _lang = prev
        _cache.clear()


__all__ = ["LANGS", "ZH", "ZH_RULES", "get_lang", "on_change", "resolve_lang", "set_lang", "system_lang", "tr", "translated"]
