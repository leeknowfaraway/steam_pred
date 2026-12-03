# -*- coding: utf-8 -*-
"""托盘后台(Part B)单元测试: 纯逻辑层, 不创建窗口/图标(GUI路径由冻结冒烟覆盖).

覆盖: tooltip 文案/状态映射, 菜单规格(7项+只读项), 模型代际读meta,
日志tee, 崩溃钩子落盘, 菜单分发(动作到位+退出语义), 控制台隐藏的dev旁路。
"""
import json
import sys
import threading
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import tray  # noqa: E402


# ---------------- tooltip / 菜单 / 模型代际 ----------------
def test_tooltip_states(tmp_path, monkeypatch):
    monkeypatch.setattr(tray, "ROOT", tmp_path)
    cfg = {"unit": "2号机", "paths": {"models_dir": "models"}}
    mdir = tmp_path / "models"
    mdir.mkdir()
    (mdir / "meta.json").write_text(json.dumps(
        {"feature_cols": ["a"] * 1007,
         "train_range": ["2026-01-01 00:00:00", "2026-09-10 03:03:00"]}),
        encoding="utf-8")
    # 运行中(last_ts=epoch分钟, 2026-10-07 18:32本地 ≈ 29856672; 坏值不炸)
    tip = tray.tooltip_text(lambda: {"status": "running", "last_ts":
                                     29856672, "stale": None}, cfg)
    assert "2号机" in tip and "运行中" in tip and "模型1007代(09-10)" in tip
    bad = tray.tooltip_text(lambda: {"status": "running", "last_ts":
                                     10 ** 12, "stale": None}, cfg)
    assert "--:--" in bad
    # 停滞 -> 黄态文案
    tip2 = tray.tooltip_text(lambda: {"status": "running", "last_ts": None,
                                      "stale": {"wall": "x"}}, cfg)
    assert "数据停滞" in tip2
    # 启动中/None
    assert "启动中" in tray.tooltip_text(None, cfg)
    assert "引擎异常" in tray.tooltip_text(
        lambda: {"status": "error", "last_ts": None, "stale": None}, cfg)


def test_model_gen_text_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tray, "ROOT", tmp_path)
    assert tray.model_gen_text({}) == "模型:meta未就位"
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "meta.json").write_text("{ 坏json", encoding="utf-8")
    assert tray.model_gen_text({}) == "模型:meta未就位"


def test_menu_items():
    items = tray.menu_items("模型1007代(09-10)")
    assert len(items) == 7
    assert [i[0] for i in items] == [tray.MENU_OPEN, tray.MENU_COPY,
                                     tray.MENU_STATUS, tray.MENU_LOGDIR,
                                     tray.MENU_CONSOLE, tray.MENU_MODEL,
                                     tray.MENU_EXIT]
    assert items[5][2] is False            # 模型代际=只读(灰显)
    assert all(e for _, _, e in items[:5] + [items[6]])


# ---------------- 日志tee / 崩溃钩子 ----------------
def test_tee_stream(tmp_path):
    class Orig:
        def __init__(self):
            self.buf = []

        def write(self, s):
            self.buf.append(s)

        def flush(self):
            pass

    orig = Orig()
    log = tmp_path / "output" / "ui.log"
    ts = tray.TeeStream(orig, log, threading.Lock())
    ts.write("hello 托盘\n")
    ts.flush()
    ts.close()
    assert orig.buf == ["hello 托盘\n"]
    assert log.exists() and "hello 托盘" in log.read_text(encoding="utf-8")


def test_excepthook_writes_crash_log(tmp_path, monkeypatch):
    monkeypatch.setattr(tray, "ROOT", tmp_path)
    calls = []

    def orig_hook(tp, val, tb):
        calls.append(tp)

    monkeypatch.setattr(sys, "excepthook", orig_hook)
    tray.install_excepthook(tray=None, log_path=tmp_path / "crash.log")
    try:
        raise ValueError("气泡测试")
    except ValueError:
        sys.excepthook(*sys.exc_info())
    txt = (tmp_path / "crash.log").read_text(encoding="utf-8")
    assert "ValueError" in txt and "气泡测试" in txt and calls == [ValueError]
    # 线程钩子不炸
    sys.excepthook = orig_hook


# ---------------- 菜单分发(不起消息泵) ----------------
@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setattr(tray, "ROOT", tmp_path)
    t = tray.TrayApp({"unit": "1号机"}, "http://127.0.0.1:8050",
                     lambda: {"status": "running", "last_ts": None, "stale": None},
                     on_exit=None, console_hwnd=0x1234,
                     log_dir=tmp_path / "output")
    t.done = []
    t._open_url = lambda u: t.done.append(("url", u))
    t._copy_url = lambda: t.done.append(("copy",))
    t._open_dir = lambda: t.done.append(("dir",))
    t._show_console = lambda: t.done.append(("console",))
    return t


def test_dispatch_actions(app):
    url = "http://127.0.0.1:8050"
    for cmd, want in ((tray.MENU_OPEN, ("url", url)),
                      (tray.MENU_STATUS, ("url", url + "/api/state")),
                      (tray.MENU_COPY, ("copy",)),
                      (tray.MENU_LOGDIR, ("dir",)),
                      (tray.MENU_CONSOLE, ("console",))):
        app._dispatch(cmd)
        assert app.done[-1] == want


def test_dispatch_unknown_noop(app):
    before = list(app.done)
    app._dispatch(0)
    app._dispatch(6999)
    assert app.done == before


def test_dispatch_exit_requests_quit(app, monkeypatch):
    """退出: on_exit先落盘, 再置退出标志发TRAY_QUIT(进程结束由泵线程收尾)."""
    app.on_exit = lambda: app.done.append(("saved",))
    posted = []
    tray._U32 = None                       # 清缓存, 让u32()吃到monkeypatch

    class FakeU:
        PostMessageW = staticmethod(lambda *a: posted.append(a) or 1)
        DefWindowProcW = staticmethod(lambda *a: 0)
    monkeypatch.setattr(tray.ctypes, "WinDLL", lambda *a, **k: FakeU())
    app._dispatch(tray.MENU_EXIT)
    assert app.done == [("saved",)] and app._exit_requested
    assert len(posted) == 1 and posted[0][1] == tray.TRAY_QUIT
    tray._U32 = None


def test_hide_console_dev_noop(monkeypatch):
    """dev(非frozen)永不隐藏控制台(计划B4)."""
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert tray.hide_console() is None


def test_ico_exists():
    """随包ico在场且非空(打包脚本靠它; 缺失时托盘回退色态圆盘)."""
    f = HERE / "steam_pred.ico"
    assert f.exists() and f.stat().st_size > 100


def test_menu_api_on_user32():
    """菜单三函数必须走user32(对抗审查R1 P1-1防回归: 调在shell32上
    AttributeError被ctypes回调吞掉=右键菜单完全打不开)."""
    import inspect
    import ctypes
    src = inspect.getsource(tray.TrayApp._popup_menu)
    assert "shell32.CreatePopupMenu" not in src
    assert "shell32.AppendMenuW" not in src
    u = ctypes.WinDLL("user32")
    assert hasattr(u, "CreatePopupMenu") and hasattr(u, "AppendMenuW") \
        and hasattr(u, "DestroyMenu")
    s = ctypes.WinDLL("shell32")
    assert not hasattr(s, "CreatePopupMenu")   # shell32确实没有此导出


def test_nid_layout_x64():
    """NOTIFYICONDATAW 关键字段偏移与SDK一致(GUID修复P2-3的防回归)."""
    import ctypes as C
    import sys as _s
    if C.sizeof(C.c_void_p) != 8 or _s.platform != "win32":
        pytest.skip("仅x64 Windows校验布局")
    n = tray.NOTIFYICONDATAW()
    assert C.sizeof(n) in (976, 968)           # GUID16B版=976; 老巧合值968不再出现
    off = tray.NOTIFYICONDATAW.szTip.offset
    assert off == 40                            # hWnd/uID/uFlags/uCallback/hIcon之后


# ---------------- 关窗幸存(close guard, 2026-10-24) ----------------
# 假DLL约定: 函数一律做成实例属性(lambda), 造出 k.SetConsoleCtrlHandler
# 后代码给它赋 .restype/.argtypes 才不炸(绑定方法拒绝属性赋值)。
class _FakeK:
    """替身kernel32: 记录FreeConsole/SetConsoleCtrlHandler调用."""

    def __init__(self, rec):
        self._rec = rec
        self.FreeConsole = lambda: rec.append("FreeConsole") or 1
        self.SetConsoleCtrlHandler = (
            lambda handler, add: rec.append(("install", handler, add)) or 1)


class _FakeBalloon:
    def __init__(self):
        self.balloons = []

    def balloon(self, title, text, timeout_ms=10000):
        self.balloons.append((title, text))


def test_close_guard_dev_bypass(monkeypatch):
    """dev(非frozen)不装钩子: 终端关窗=正常退出(同hide_console的B4取向)."""
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(tray.ctypes, "WinDLL",
                        lambda *a, **k: pytest.fail("dev下不应触WinDLL"))
    assert tray.install_close_guard(None) is None


def test_close_guard_close_event_survives(monkeypatch):
    """CTRL_CLOSE_EVENT: FreeConsole摘进程+气泡告知, 返回1(已处理)."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    rec = []
    monkeypatch.setattr(tray.ctypes, "WinDLL", lambda *a, **k: _FakeK(rec))
    t = _FakeBalloon()
    handler = tray.install_close_guard(t)
    try:
        assert rec == [("install", handler, 1)]
        assert tray._CLOSE_GUARD is handler
        assert handler(tray.CTRL_CLOSE_EVENT) == 1
        assert rec[-1] == "FreeConsole"
        assert t.balloons and t.balloons[0][0] == "控制台已关闭"
    finally:
        tray._CLOSE_GUARD = None


def test_close_guard_other_events_pass_through(monkeypatch):
    """Ctrl+C(0)/BREAK(1)/注销(5)/关机(6)不拦: 返回0交还系统, 且不FreeConsole."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    rec = []
    monkeypatch.setattr(tray.ctypes, "WinDLL", lambda *a, **k: _FakeK(rec))
    handler = tray.install_close_guard(None)
    try:
        for evt in (tray.CTRL_C_EVENT, tray.CTRL_BREAK_EVENT,
                    tray.CTRL_LOGOFF_EVENT, tray.CTRL_SHUTDOWN_EVENT):
            assert handler(evt) == 0
        assert rec == [("install", handler, 1)]   # 只有安装, 无FreeConsole
    finally:
        tray._CLOSE_GUARD = None


def test_show_console_existing_window(app, monkeypatch):
    """有console时现查现显(GetConsoleWindow), 不再信启动时的旧hwnd."""
    shown = []
    k = type("K", (), {})()
    k.GetConsoleWindow = lambda: 4321
    u = type("U", (), {})()
    u.ShowWindow = lambda h, s: shown.append((h, s)) or 1

    def factory(name, **kw):
        return k if name == "kernel32" else u

    monkeypatch.setattr(tray.ctypes, "WinDLL", factory)
    # fixture把实例的_show_console换成了记录桩, 这里显式走类上的真方法
    tray.TrayApp._show_console(app)
    assert shown == [(4321, tray.SW_SHOW)] and app.console_hwnd == 4321


def test_show_console_alloc_after_detach(app, monkeypatch):
    """关窗幸存后(GetConsoleWindow=0): AllocConsole新台+标题+tee屏显重绑."""
    calls = []
    k = type("K", (), {})()
    k.GetConsoleWindow = lambda: 0
    k.AllocConsole = lambda: calls.append("alloc") or 1
    k.SetConsoleTitleW = lambda title: calls.append(("title", title))

    def factory(name, **kw):
        return k

    monkeypatch.setattr(tray.ctypes, "WinDLL", factory)
    rebound = []
    monkeypatch.setattr(tray, "reattach_console_output",
                        lambda: rebound.append(1) or True)
    tray.TrayApp._show_console(app)
    assert calls == ["alloc", ("title", "steam_pred 控制台(调试)")]
    assert rebound == [1]


def test_reattach_console_output_rebinds_tee(tmp_path, monkeypatch):
    """重绑只动屏显端(_orig), 文件端照写; 打不开CONOUT$不算失败路径爆炸."""
    class Orig:
        def write(self, s):
            pass

        def flush(self):
            pass

    outs = [tray.TeeStream(Orig(), tmp_path / "u.log", threading.Lock())]
    errs = [tray.TeeStream(Orig(), tmp_path / "u.log", threading.Lock())]
    monkeypatch.setattr(tray, "TEE_OUT", outs[0])
    monkeypatch.setattr(tray, "TEE_ERR", errs[0])
    made = []

    def fake_open():
        made.append(1)
        return Orig()

    monkeypatch.setattr(tray, "_open_conout", fake_open)
    assert tray.reattach_console_output() is True
    assert len(made) == 2
    assert outs[0]._orig is not errs[0]._orig      # 两个tee各自持有句柄
    # dev形态(未接管stdout) -> 不动
    monkeypatch.setattr(tray, "TEE_OUT", None)
    monkeypatch.setattr(tray, "TEE_ERR", None)
    made.clear()
    assert tray.reattach_console_output() is False and not made
