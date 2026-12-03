# -*- coding: utf-8 -*-
"""托盘后台运行(《实现_P1深度学习与托盘后台.md》Part B, 2026-10-07).

现场运维形态升级: 控制台窗口 → 托盘图标常驻。选型 ctypes 直调
Shell_NotifyIconW(零新依赖: spec 排除清单含 PIL/pywin32, ctypes=stdlib,
排除清单一字不动, 包体积 +<100KB)。

行为规格(B3/B4):
  - 图标: 随包 steam_pred.ico(LoadImage 从文件加载, 缺失回退系统图标);
    颜色态 = 绿(正常)/黄(STATE.stale 数据停滞)/红(引擎线程死);
  - tooltip 30s 刷新: "1号机预测 · 运行中 | 18:32 | 模型1007代";
  - 左键双击 = 开浏览器; 右键菜单七项(打开界面/复制地址/查看状态/
    打开日志文件夹/显示控制台/模型代际/退出);
  - 崩溃: sys.excepthook → 气泡(NIF_INFO) + 日志落盘;
  - 退出: NIM_DELETE + DestroyWindow → 落盘状态 → 进程结束;
  - 消息泵在独立 daemon 线程(与 engine/retrain 并列的第4个线程),
    HTTP/engine 原路径一行不动;
  - 关窗幸存(2026-10-24, install_close_guard): 菜单"显示控制台"重新亮出
    的窗口被X时, CTRL_CLOSE_EVENT处理器FreeConsole摘除本进程 —— 窗口
    照关, 服务活着(Ctrl+C/注销/关机不拦); 之后再"显示控制台"由
    AllocConsole新开一屏并重绑tee屏显端。
"""
import ctypes
import ctypes.wintypes as wt
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent

# ------------------------------------------------------------------ Win32 常量
WM_DESTROY = 0x0002
WM_TIMER = 0x0113
WM_NULL = 0x0000
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONUP = 0x0205
WM_APP = 0x8000
TRAY_MSG = WM_APP + 1                    # 托盘回调消息
TRAY_QUIT = WM_APP + 2                   # 菜单退出/外部stop: 泵线程收尾后进程结束
NIM_ADD, NIM_MODIFY, NIM_DELETE = 0, 1, 2
NIF_MESSAGE, NIF_ICON, NIF_TIP, NIF_INFO = 0x01, 0x02, 0x04, 0x10
NIIF_INFO = 0x01
HWND_MESSAGE = wt.HWND(-3)
SW_HIDE, SW_SHOW = 0, 5
LR_LOADFROMFILE = 0x0010
IMAGE_ICON = 1
TPM_RETURNCMD = 0x0100
CTRL_C_EVENT, CTRL_BREAK_EVENT, CTRL_CLOSE_EVENT = 0, 1, 2
CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT = 5, 6
CS_VREDRAW, CS_HREDRAW = 0x0001, 0x0002
COLOR_WINDOW = 5
IDI_APPLICATION = 32512
GWLP_HINSTANCE = -6

class WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", wt.UINT), ("lpfnWndProc", ctypes.c_void_p),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", wt.HINSTANCE), ("hIcon", wt.HICON),
                ("hCursor", wt.HANDLE), ("hbrBackground", wt.HBRUSH),
                ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR)]


class GUID(ctypes.Structure):
    _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD),
                ("Data4", wt.BYTE * 8)]


class NOTIFYICONDATAW(ctypes.Structure):
    # guidItem 必须是16字节GUID结构(对抗审查R1 P2-3): 之前用8字节c_ulonglong
    # 在x64上靠"hBalloonIcon恰好排在其后"的数字巧合才正确, 32位/未来用
    # NIF_GUID时必错; 结构对齐后 x64/x86 都与SDK一致
    _fields_ = [("cbSize", wt.DWORD), ("hWnd", wt.HWND), ("uID", wt.UINT),
                ("uFlags", wt.UINT), ("uCallbackMessage", wt.UINT),
                ("hIcon", wt.HICON), ("szTip", wt.WCHAR * 128),
                ("dwState", wt.DWORD), ("dwStateMask", wt.DWORD),
                ("szInfo", wt.WCHAR * 256), ("uVersion", wt.UINT),
                ("szInfoTitle", wt.WCHAR * 64), ("dwInfoFlags", wt.DWORD),
                ("guidItem", GUID), ("hBalloonIcon", wt.HICON)]


def _windll():
    return ctypes.WinDLL("user32", use_last_error=True), \
        ctypes.WinDLL("kernel32", use_last_error=True), \
        ctypes.WinDLL("shell32", use_last_error=True), \
        ctypes.WinDLL("gdi32", use_last_error=True)


_U32 = None


def u32():
    """带签名约定的 user32(进程级单例). 不设 argtypes 时 ctypes 把参数按
    32位 int 转换 —— DefWindowProcW 的 lParam 是指针量级的 LPARAM, 冒烟
    实测每条非托盘消息 OverflowError(回调被"Exception ignored"吞掉);
    restype 也必须按 8 字节 LRESULT, 否则返回值被截断."""
    global _U32
    if _U32 is None:
        u = ctypes.WinDLL("user32", use_last_error=True)
        u.DefWindowProcW.restype = ctypes.c_longlong
        u.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
        _U32 = u
    return _U32


# ------------------------------------------------------------------ 可单测的纯逻辑
def model_gen_text(cfg):
    """读 models/meta.json -> "模型1007代(09-10)"; 缺失/坏档回退占位文本.

    只读展示(热加载watcher是另一项工作); gen=len(feature_cols) 与
    scan_pkg_gens 的"代"口径一致(混代检测靠它)。
    """
    try:
        mdir = ROOT / (cfg.get("paths") or {}).get("models_dir", "models")
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
        gen = len(meta.get("feature_cols") or [])
        tr = (meta.get("train_range") or [None, None])[1]
        return f"模型{gen}代({str(tr)[5:10]})" if gen else "模型:未训练"
    except Exception:
        return "模型:meta未就位"


def tooltip_text(state_getter, cfg):
    """state_getter() -> {"status","last_ts","stale","rounds"} | None."""
    unit = str((cfg or {}).get("unit") or "预测")
    st = state_getter() if state_getter else None
    if not st:
        return f"{unit} · 启动中…"
    status = {"running": "运行中", "starting": "启动中", "finished": "回放结束",
              "error": "引擎异常"}.get(st.get("status"), str(st.get("status")))
    if st.get("stale"):
        status += "(数据停滞)"
    ts = st.get("last_ts")
    try:
        when = time.strftime("%H:%M", time.localtime(ts * 60)) if ts else "--:--"
    except (OSError, OverflowError, ValueError):
        when = "--:--"                        # 坏时间戳不该炸消息泵
    return f"{unit} · {status} | {when} | {model_gen_text(cfg)}"


MENU_OPEN, MENU_COPY, MENU_STATUS, MENU_LOGDIR, MENU_CONSOLE, MENU_MODEL, \
    MENU_EXIT = range(7001, 7008)


def menu_items(model_text):
    """菜单规格: [(id, 文本, 是否可点)]; MENU_MODEL 只读展示(disabled).
    状态页用 /api/state(实测路由; 计划文档里的 /api/status 是笔误)."""
    return [(MENU_OPEN, "打开界面", True),
            (MENU_COPY, "复制本机访问地址", True),
            (MENU_STATUS, "查看状态(/api/state)", True),
            (MENU_LOGDIR, "打开日志文件夹(output/)", True),
            (MENU_CONSOLE, "显示控制台(调试)", True),
            (MENU_MODEL, model_text, False),
            (MENU_EXIT, "退出", True)]


class TeeStream:
    """stdout/stderr tee 到 output/ui.log(现场排障靠这个文件, 托盘形态下
    控制台默认不可见); 原流是管道/已关闭时只写文件不炸。
    超5MB轮转成 ui.log.1(保留一份), 数月连续运行不至于无限增长。"""

    MAX_BYTES = 5 * 1024 * 1024

    def __init__(self, orig, log_path, lock):
        self._orig, self._path, self._lock = orig, log_path, lock
        self._fh = None

    def _emit(self, s):
        with self._lock:
            try:
                if self._fh is None:
                    self._path.parent.mkdir(parents=True, exist_ok=True)
                    self._fh = open(self._path, "a", encoding="utf-8",
                                    errors="replace", buffering=1)
                elif self._fh.tell() > self.MAX_BYTES:
                    # 运行期轮转(R2 P3-1): 只在启动首写检查的话, 进程不重启
                    # 就永远不再轮转, 数月运行 ui.log 无限增长
                    self._fh.close()
                    self._path.replace(self._path.with_suffix(".log.1"))
                    self._fh = open(self._path, "a", encoding="utf-8",
                                    errors="replace", buffering=1)
                self._fh.write(s)
            except Exception:
                pass
            try:
                self._orig.write(s)
                self._orig.flush()
            except Exception:
                pass

    def write(self, s):
        self._emit(s)

    def flush(self):
        try:
            self._orig.flush()
        except Exception:
            pass

    def close(self):
        try:
            if self._fh:
                self._fh.close()
        except Exception:
            pass


TEE_OUT, TEE_ERR = None, None   # setup_tee登记; 关窗幸存后AllocConsole重绑用


def setup_tee():
    """--tray 时接管 stdout/stderr; 返回 (TeeStream, TeeStream)."""
    global TEE_OUT, TEE_ERR
    lock = threading.Lock()
    p = ROOT / "output" / "ui.log"
    sys.stdout = TeeStream(sys.stdout, p, lock)
    sys.stderr = TeeStream(sys.stderr, p, lock)
    TEE_OUT, TEE_ERR = sys.stdout, sys.stderr
    return TEE_OUT, TEE_ERR


def _open_conout():
    return open("CONOUT$", "w", encoding="utf-8", errors="replace",
                buffering=1)


def reattach_console_output():
    """AllocConsole后把tee的屏显端换到新console(TeeStream._orig原指向的
    旧console句柄已随关窗作废, 文件侧不受影响); dev形态(stdout未接管)跳过.
    返回是否重绑成功 —— 失败时只是屏显缺失, 排障仍看output/ui.log。"""
    rebind = [t for t in (TEE_OUT, TEE_ERR) if isinstance(t, TeeStream)]
    if not rebind:
        return False
    try:
        for t in rebind:
            t._orig = _open_conout()
    except OSError as e:
        print(f"[tray] CONOUT$重开失败({e}); 屏显缺失, 文件日志照常")
        return False
    return True


# ------------------------------------------------------------------ 图标
def _color_icon(user32, gdi32, rgb):
    """32x32 纯色圆盘图标(CreateIconIndirect, 无PIL依赖). rgb=(r,g,b)."""
    w = h = 32
    # 彩色位(XOR面): 32bpp bottom-up, 圆内=颜色, 圆外=黑(被AND面掩掉)
    cx, cy = w // 2 - 0.5, h // 2 - 0.5
    r2 = (min(w, h) // 2 - 2) ** 2
    px = bytearray()
    for y in range(h):
        for x in range(w):
            inside = (x - cx) ** 2 + (y - cy) ** 2 <= r2
            b, g, r_ = (rgb[2], rgb[1], rgb[0]) if inside else (0, 0, 0)
            px += bytes((b, g, r_, 0xFF if inside else 0x00))
    hdc = user32.GetDC(0)
    mem = gdi32.CreateCompatibleDC(hdc)
    hbmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mem, hbmp)
    gdi32.SelectObject(mem, old)   # MSDN: SetDIBits时位图不得处于选中状态(P3-3)
    class BMIH(ctypes.Structure):
        _fields_ = [("biSize", wt.DWORD), ("biWidth", wt.LONG),
                    ("biHeight", wt.LONG), ("biPlanes", wt.WORD),
                    ("biBitCount", wt.WORD), ("biCompression", wt.DWORD),
                    ("biSizeImage", wt.DWORD), ("biXPelsPerMeter", wt.LONG),
                    ("biYPelsPerMeter", wt.LONG), ("biClrUsed", wt.DWORD),
                    ("biClrImportant", wt.DWORD)]
    bmi = BMIH(ctypes.sizeof(BMIH), w, h, 1, 32, 0, len(px), 0, 0, 0, 0)
    gdi32.SetDIBits(mem, hbmp, 0, h, bytes(px),
                    ctypes.byref(bmi), 0)     # DIB_RGB_COLORS
    # AND面(1bpp): 全0=不透明由XOR alpha决定; 保留全0
    and_bytes = bytearray((w * h) // 8)

    class ICONINFO(ctypes.Structure):
        _fields_ = [("fIcon", wt.BOOL), ("xHotspot", wt.DWORD),
                    ("yHotspot", wt.DWORD), ("hbmMask", wt.HBITMAP),
                    ("hbmColor", wt.HBITMAP)]
    hmask = gdi32.CreateBitmap(w, h, 1, 1, bytes(and_bytes))
    ii = ICONINFO(True, 0, 0, hmask, hbmp)
    user32.CreateIconIndirect.restype = wt.HICON   # 64位HICON防截断
    user32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
    hicon = user32.CreateIconIndirect(ctypes.byref(ii))
    gdi32.DeleteObject(hbmp)
    gdi32.DeleteObject(hmask)
    gdi32.DeleteDC(mem)
    user32.ReleaseDC(0, hdc)
    return hicon or None


ICON_GREEN, ICON_YELLOW, ICON_RED = (46, 160, 67), (230, 180, 30), (214, 60, 60)


# ------------------------------------------------------------------ 托盘主体
class TrayApp:
    """消息泵线程 + 托盘图标/菜单/气泡。GUI 线程安全: 除 start() 外的公开
    方法(NIM_MODIFY/balloon/refresh)可从任意线程调用(Shell_NotifyIconW 线程
    安全, 只要 hWnd 归属线程还活着 —— MSDN: 消息发到创建线程, 无跨线程销毁)。
    """

    def __init__(self, cfg, url, state_getter, on_exit, console_hwnd=None,
                 log_dir=None):
        self.cfg, self.url = cfg, url
        self.state_getter = state_getter      # -> {"status","last_ts","stale"}
        self.on_exit = on_exit                # 退出回调(落盘状态等), 同步调用
        self.console_hwnd = console_hwnd
        self.log_dir = Path(log_dir) if log_dir else ROOT / "output"
        self.hwnd = None
        self._nid = None
        self._icons = {}                      # rgb -> hicon 缓存
        self._file_icon = None                # 随包ico句柄(_run里加载一次)
        self._added = False                   # NIM_ADD是否成功(失败30s重试)
        self._dead = threading.Event()
        self._exit_requested = False          # 菜单退出: 收尾后 os._exit
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="tray")
        # 保持 WNDPROC 引用防GC(回调被回收=崩溃, ctypes经典坑)
        self._wndproc = ctypes.WINFUNCTYPE(
            ctypes.c_longlong, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM,
        )(self._proc)

    # ---- 生命周期
    def start(self):
        self._thread.start()

    def stop(self):
        """请求退出(幂等): 发退出消息并等泵线程干净收尾(NIM_DELETE+销毁窗).

        等待是必要的(对抗审查R1 P2-4): 主线程发完消息就结束进程的话,
        daemon泵线程可能还没跑到NIM_DELETE就被回收 -> 托盘留幽灵图标。"""
        if self._dead.is_set() or not self.hwnd:
            return
        ctypes.WinDLL("user32").PostMessageW(self.hwnd, TRAY_QUIT, 0, 0)
        self._dead.wait(timeout=2.0)

    # ---- 对外动作(任意线程)
    def balloon(self, title, text, timeout_ms=10000):
        """气泡通知(NIF_INFO); hwnd 未就位时静默跳过(启动早期崩溃走日志)."""
        if not self.hwnd or self._dead.is_set():
            return
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = NIF_INFO
        nid.szInfoTitle = title[:63]
        nid.szInfo = text[:255]
        nid.dwInfoFlags = NIIF_INFO
        ctypes.WinDLL("shell32").Shell_NotifyIconW(NIM_MODIFY,
                                                   ctypes.byref(nid))

    def _icon_for_state(self):
        st = self.state_getter() or {}
        if st.get("status") == "error":
            rgb = ICON_RED
        elif st.get("stale") or st.get("status") in ("starting",):
            rgb = ICON_YELLOW
        else:
            rgb = ICON_GREEN
        if rgb not in self._icons:
            u, _, _, g = _windll()
            h = _color_icon(u, g, rgb)
            if not h:                        # GDI失败兜底: 系统图标(无色态)
                h = u.LoadIconW(0, IDI_APPLICATION)
            self._icons[rgb] = h
        return self._icons[rgb]

    def _load_file_icon(self):
        """随包 steam_pred.ico(品牌图); 缺失回退 None(用色态圆盘).
        restype=c_void_p: 默认c_int会截断64位句柄(对抗审查R1 P3-2)。"""
        ico = ROOT / "steam_pred.ico"
        if not ico.exists():
            return None
        u = ctypes.WinDLL("user32")
        u.LoadImageW.restype = ctypes.c_void_p
        return u.LoadImageW(0, str(ico), IMAGE_ICON, 0, 0, LR_LOADFROMFILE) or None

    def refresh(self, use_file_icon=None):
        """重建/刷新图标与tooltip(NIM_MODIFY; hwnd未就位=启动期, 跳过)."""
        if not self.hwnd or self._dead.is_set():
            return
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = NIF_ICON | NIF_TIP
        nid.hIcon = int(use_file_icon) if use_file_icon else self._icon_for_state()
        nid.szTip = tooltip_text(self.state_getter, self.cfg)[:127]
        ctypes.WinDLL("shell32").Shell_NotifyIconW(NIM_MODIFY,
                                                   ctypes.byref(nid))

    # ---- 消息泵
    def _run(self):
        user32, kernel32, shell32, _ = _windll()
        # 签名约定(冻结冒烟实锤): GetModuleHandleW 返回64位HINSTANCE(高熵
        # ASLR下超32位), 无argtypes的CreateWindowExW按c_int转换直接
        # OverflowError -> 托盘线程死在窗口创建。相关句柄API统一显式声明。
        kernel32.GetModuleHandleW.restype = ctypes.c_void_p
        kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        user32.CreateWindowExW.restype = wt.HWND
        user32.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            wt.INT, wt.INT, wt.INT, wt.INT,
            wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID]
        user32.RegisterClassW.restype = wt.ATOM
        user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
        user32.DestroyIcon.argtypes = [wt.HICON]
        hinst = kernel32.GetModuleHandleW(None)
        cls = WNDCLASSW()
        cls.style = CS_VREDRAW | CS_HREDRAW
        cls.lpfnWndProc = ctypes.cast(self._wndproc, ctypes.c_void_p)
        cls.hInstance = hinst
        cls.lpszClassName = "SteamPredTrayWnd"
        if not user32.RegisterClassW(ctypes.byref(cls)):
            print("[tray] RegisterClassW 失败(托盘不可用, 服务本体不受影响)")
            return
        # 隐藏顶层窗口(非HWND_MESSAGE): TrackPopupMenu/SetForegroundWindow 对
        # message-only窗口不生效(菜单无法正常弹出/失焦关闭), 托盘标准做法
        self.hwnd = user32.CreateWindowExW(
            0, "SteamPredTrayWnd", "steam_pred tray", 0,
            0, 0, 0, 0, None, None, hinst, None)
        if not self.hwnd:
            print("[tray] CreateWindowEx 失败(托盘不可用, 服务本体不受影响)")
            return
        # 文件图标只加载一次(P3-1), 常驻优先; 色态在30s刷新时接管(计划B3)
        self._file_icon = self._load_file_icon()
        self._added = False
        self._try_add(shell32)
        user32.SetTimer(self.hwnd, 1, 30000, None)
        self.refresh(use_file_icon=self._file_icon)

        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_TIMER:
                if not self._added:          # P3-4: Explorer未就绪时30s重试ADD
                    self._try_add(shell32)
                self.refresh(use_file_icon=self._file_icon if self._added
                             and self._file_icon else None)
                continue
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))
        # GetMessage 返回0(收到WM_QUIT)或-1(错误): 统一走收尾
        self._teardown(shell32, user32)
        if self._exit_requested:
            # 菜单退出路径: 图标已删/窗口已毁, 进程整体结束(daemon线程随进程
            # 回收; 状态已在 on_exit 落盘 —— live_state.json 沿用现有机制)
            os._exit(0)

    def _try_add(self, shell32):
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = TRAY_MSG
        nid.hIcon = int(self._file_icon or self._icon_for_state())
        nid.szTip = tooltip_text(self.state_getter, self.cfg)[:127]
        self._nid = nid
        self._added = bool(shell32.Shell_NotifyIconW(NIM_ADD,
                                                     ctypes.byref(nid)))
        if not self._added:
            print("[tray] Shell_NotifyIconW(NIM_ADD) 失败(Explorer未就位?), "
                  "30s后重试")

    def _teardown(self, shell32, user32):
        try:
            if self.hwnd:
                if self._nid:
                    self._nid.uFlags = 0
                    shell32.Shell_NotifyIconW(NIM_DELETE,
                                              ctypes.byref(self._nid))
                user32.DestroyWindow(self.hwnd)
                user32.PostQuitMessage(0)
            # 图标句柄统一回收(P3-1): OS兜底之外的第一道干净
            for h in list(self._icons.values()) + [self._file_icon]:
                if h:
                    user32.DestroyIcon(int(h))
            self._icons.clear()
            self._file_icon = None
        except Exception as e:
            print(f"[tray] 收尾异常: {e}")
        finally:
            self._dead.set()

    # ---- 窗口过程
    def _proc(self, hwnd, msg, wparam, lparam):
        user32 = u32()
        if msg == TRAY_MSG:
            lo = lparam & 0xFFFF
            if lo == WM_LBUTTONDBLCLK:
                self._open_ui()
            elif lo == WM_RBUTTONUP:
                self._popup_menu(user32)
            return 0
        if msg in (WM_DESTROY, TRAY_QUIT):
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    # ---- 菜单/动作
    def _popup_menu(self, user32):
        user32.SetForegroundWindow(self.hwnd)   # MSDN: 否则菜单无法失焦关闭
        # CreatePopupMenu/AppendMenuW/DestroyMenu 都是 user32 导出
        # (对抗审查R1 P1-1: 调在 shell32 上 AttributeError 被回调吞掉,
        #  右键菜单完全打不开 —— 静态测试防回归见 test_tray)
        menu = user32.CreatePopupMenu()
        for mid, text, enabled in menu_items(model_gen_text(self.cfg)):
            mf = 0 if enabled else 0x0001       # MF_GRAYED=1 只读项
            user32.AppendMenuW(menu, mf, mid, text)

        class POINT(ctypes.Structure):
            _fields_ = [("x", wt.LONG), ("y", wt.LONG)]
        pt = POINT()
        user32.GetCursorPos(ctypes.byref(pt))   # 必须给POINT出参, 裸调必炸
        cmd = user32.TrackPopupMenu(menu, TPM_RETURNCMD,
                                    pt.x, pt.y, 0, self.hwnd, None)
        user32.PostMessageW(self.hwnd, WM_NULL, 0, 0)   # MSDN: 菜单后必发
        user32.DestroyMenu(menu)
        self._dispatch(cmd)

    def _dispatch(self, cmd):
        if cmd == MENU_OPEN:
            self._open_ui()
        elif cmd == MENU_COPY:
            self._copy_url()
        elif cmd == MENU_STATUS:
            self._open_url(self.url + "/api/state")
        elif cmd == MENU_LOGDIR:
            self._open_dir()
        elif cmd == MENU_CONSOLE:
            self._show_console()
        elif cmd == MENU_EXIT:
            print("[tray] 菜单退出")
            try:
                if self.on_exit:
                    self.on_exit()            # 落盘状态(live_state.json沿用)
            except Exception as e:
                print(f"[tray] on_exit异常: {e}")
            self._exit_requested = True
            u32().PostMessageW(self.hwnd, TRAY_QUIT, 0, 0)
            # 泵线程收到TRAY_QUIT -> 干净收尾(NIM_DELETE+DestroyWindow)后
            # 由 _run 尾部 os._exit(0) 结束进程

    def _open_ui(self):
        self._open_url(self.url)

    @staticmethod
    def _open_url(url):
        try:
            subprocess.Popen(["cmd", "/c", "start", "", url],
                             close_fds=True, creationflags=0x08000000)
        except Exception as e:
            print(f"[tray] 打开 {url} 失败: {e}")

    def _copy_url(self):
        try:
            # 免PowerShell(现场无): cmd 的 set /p 管道写剪贴板(无尾换行)。
            # URL不含空格/特殊字符 -> 不加引号: 加引号时 subprocess 的
            # list2cmdline 转义成 \" 会被 cmd 原样吐进剪贴板(对抗审查R1 P1-2)
            r = subprocess.run(["cmd", "/c", f"echo|set /p={self.url}|clip"],
                               capture_output=True)
            if r.returncode in (0, 1):   # set /p 对空变量名恒返回1, 属正常
                self.balloon("已复制", self.url)
            else:
                print(f"[tray] 复制失败 rc={r.returncode}")
        except Exception as e:
            print(f"[tray] 复制失败: {e}")

    def _open_dir(self):
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            subprocess.Popen(["explorer", str(self.log_dir)])
        except Exception as e:
            print(f"[tray] 打开日志目录失败: {e}")

    def _show_console(self):
        """显示控制台; 关窗幸存(FreeConsole)后原hwnd已废 -> 现查现显,
        没有console就AllocConsole新开一屏并重绑tee屏显端(文件侧照写)."""
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetConsoleWindow.restype = wt.HWND
        hwnd = k.GetConsoleWindow()
        if hwnd:
            ctypes.WinDLL("user32").ShowWindow(hwnd, SW_SHOW)
            self.console_hwnd = hwnd
            return
        k.AllocConsole.restype = wt.BOOL
        if not k.AllocConsole():
            print("[tray] AllocConsole 失败(屏显不可用; 文件日志照常)")
            return
        k.SetConsoleTitleW.argtypes = [wt.LPCWSTR]
        k.SetConsoleTitleW("steam_pred 控制台(调试)")
        reattach_console_output()


# ------------------------------------------------------------------ 控制台/崩溃钩子
def hide_console():
    """frozen+--tray 才隐藏; dev 永远保留控制台(计划B4). 返回hwnd(可再显示)."""
    if not getattr(sys, "frozen", False):
        return None
    try:
        u = ctypes.WinDLL("kernel32")
        hwnd = u.GetConsoleWindow()
        if hwnd:
            ctypes.WinDLL("user32").ShowWindow(hwnd, SW_HIDE)
            return hwnd
    except Exception:
        pass
    return None


def show_console(hwnd):
    """恢复控制台(绑定失败报错前/菜单"显示控制台"用)."""
    if hwnd:
        ctypes.WinDLL("user32").ShowWindow(hwnd, SW_SHOW)


_CLOSE_GUARD = None   # WINFUNCTYPE实例模块级引用(回调被GC=崩溃, 同_wndproc)


def make_close_guard(tray=None):
    """构造关窗幸存处理器(只构造不安装; 单测直接调handler按事件断言分支)."""
    def on_ctrl(ctrl_type):
        if ctrl_type == CTRL_CLOSE_EVENT:
            try:
                ctypes.WinDLL("kernel32").FreeConsole()
            except Exception:
                pass
            if tray is not None:
                try:
                    tray.balloon("控制台已关闭", "服务仍在托盘后台运行(右下角图标)")
                except Exception:
                    pass
            return 1
        return 0     # Ctrl+C(KeyboardInterrupt干净退出)/注销/关机随系统走
    return ctypes.WINFUNCTYPE(wt.BOOL, wt.DWORD)(on_ctrl)


def install_close_guard(tray=None):
    """frozen托盘形态装"关控制台X不杀进程"钩子(2026-10-24).

    默认行为: 控制台窗口点X -> Windows给挂在console上的进程发
    CTRL_CLOSE_EVENT, 处理器返回/超时后进程被TerminateProcess —— 菜单
    "显示控制台"重新亮出的窗口一旦被X, 服务即死, 这是"关闭后托盘运行"
    语义的最后一块缺口。处理器内FreeConsole把本进程从console摘除:
    窗口照关, 服务活着(win32经典存活技巧; tee屏显端写死句柄有
    try/except兜底, 文件日志不受影响)。仅frozen装 —— dev终端关窗=
    正常退出, 同hide_console的B4取向。
    """
    global _CLOSE_GUARD
    if not getattr(sys, "frozen", False):
        return None
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.SetConsoleCtrlHandler.restype = wt.BOOL
    k.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wt.BOOL]
    handler = make_close_guard(tray)
    if not k.SetConsoleCtrlHandler(handler, 1):
        print("[tray] SetConsoleCtrlHandler 失败(关窗幸存不生效, 服务不受影响)")
        return None
    _CLOSE_GUARD = handler
    return handler


def install_excepthook(tray=None, log_path=None):
    """崩溃气泡 + 日志落盘; 保留原钩子行为(traceback仍上屏/上管道)."""
    orig = sys.excepthook

    def hook(tp, val, tb):
        import traceback
        txt = "".join(traceback.format_exception(tp, val, tb))
        try:
            p = Path(log_path) if log_path else ROOT / "output" / "crash.log"
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8", errors="replace") as f:
                f.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n{txt}")
        except Exception:
            pass
        if tray:
            tray.balloon("预测程序异常", f"{tp.__name__}: {val}"[:200])
        orig(tp, val, tb)

    sys.excepthook = hook

    def thook(args):
        import traceback
        print(f"[thread:{args.thread.name}] 未捕获异常:\n"
              + "".join(traceback.format_exception(args.exc_type, args.exc_value,
                                                    args.exc_traceback)))

    threading.excepthook = thook
