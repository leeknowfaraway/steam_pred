# -*- coding: utf-8 -*-
"""冻结冒烟辅助: 托盘窗口存在性/干净退出检查(一次性工具, 2026-10-07)."""
import ctypes
import sys

u = ctypes.WinDLL("user32")
u.FindWindowW.restype = ctypes.c_void_p
u.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]

if sys.argv[1:] == ["find"]:
    h = u.FindWindowW("SteamPredTrayWnd", "steam_pred tray")
    print("tray hwnd:", hex(h) if h else None)
    sys.exit(0 if h else 1)
if sys.argv[1:] == ["quit"]:
    # 模拟外部stop(): 发TRAY_QUIT(WM_APP+2), 泵线程应NIM_DELETE+销毁窗
    h = u.FindWindowW("SteamPredTrayWnd", "steam_pred tray")
    if not h:
        print("tray hwnd: None (已不在)")
        sys.exit(1)
    u.PostMessageW(h, 0x8002, 0, 0)
    import time
    time.sleep(2)
    h2 = u.FindWindowW("SteamPredTrayWnd", "steam_pred tray")
    print("after quit hwnd:", hex(h2) if h2 else None, "(None=干净销毁)")
    sys.exit(0 if not h2 else 1)
