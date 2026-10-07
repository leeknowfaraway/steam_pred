# -*- coding: utf-8 -*-
"""生成 steam_pred.ico(一次性工具, 2026-10-07 托盘版).

纯 struct 手写 ICO(32bpp BMP-in-ICO), 无PIL依赖(spec排除清单含PIL, 开发机
也没有) —— 图标=深蓝圆角底 + 白色温度计 + 绿色汽柱, 32/16 双尺寸。
运行: py -3.11 _make_icon.py  -> steam_pred.ico
"""
import struct
from pathlib import Path


def render(size):
    """简单光栅绘制: 深蓝圆角方底 + 白温度计泡+杆 + 绿汽柱三段."""
    s = size
    px = [[(0, 0, 0, 0)] * s for _ in range(s)]
    bg, bg2 = (23, 42, 78), (32, 58, 108)      # 深蓝渐变
    r = max(2, s // 5)                          # 圆角半径

    def bgcol(x, y):
        t = y / max(s - 1, 1)
        return tuple(int(a + (b - a) * t) for a, b in zip(bg, bg2)) + (255,)

    for y in range(s):
        for x in range(s):
            cx = min(x, s - 1 - x)
            cy = min(y, s - 1 - y)
            if cx + cy < r:                     # 切角
                continue
            px[y][x] = bgcol(x, y)

    # 温度计: 泡(下半圆) + 杆(竖条), 白色
    white = (255, 255, 255, 255)
    green = (76, 209, 122, 255)
    cx = s // 2
    bulby = int(s * 0.68)
    bulbr = int(s * 0.16) + 1
    stem_half = max(1, int(s * 0.07))
    for y in range(s):
        for x in range(s):
            inbulb = (x - cx) ** 2 + (y - bulby) ** 2 <= bulbr ** 2
            instem = abs(x - cx) <= stem_half and int(s * 0.2) <= y <= bulby
            if inbulb or instem:
                px[y][x] = white
    # 汽柱(右上三段横杠, 绿色=运行中)
    for i, yy in enumerate((0.22, 0.34, 0.46)):
        y = int(s * yy)
        x0 = int(s * 0.58)
        for x in range(x0, min(s - 2, x0 + int(s * (0.30 - 0.07 * i)))):
            px[y][x] = green
    return px


def ico_entry(px, size):
    """32bpp BMP-in-ICO 条目字节. AND掩码按DWORD行对齐(16px=4B/行, 32px=4B/行,
    一般式 ((size+31)//32)*4 —— 之前16px条目少一半字节, 靠目录偏移巧合不串位)."""
    hdr = struct.pack("<IiiHHIIiiII", 40, size, size * 2, 1, 32, 0,
                      size * size * 4 + ((size + 31) // 32) * 4 * size, 0, 0, 0, 0)
    xor = bytearray()
    for y in range(size - 1, -1, -1):           # bottom-up
        for x in range(size):
            r_, g, b, a = px[y][x]
            xor += bytes((b, g, r_, a))
    and_row = ((size + 31) // 32) * 4           # 每行DWORD对齐补零
    andmask = bytearray(and_row * size)         # 全0(alpha足够)
    return hdr + bytes(xor) + bytes(andmask)


def main():
    sizes = (32, 16)
    imgs = [render(s) for s in sizes]
    entries = [ico_entry(p, s) for p, s in zip(imgs, sizes)]
    out = struct.pack("<HHH", 0, 1, len(sizes))
    off = 6 + 16 * len(sizes)
    dirbytes = b""
    for (p, s), e in zip(zip(imgs, sizes), entries):
        dirbytes += struct.pack("<BBBBHHII", s, s, 0, 0, 1, 32, len(e), off)
        off += len(e)
    Path("steam_pred.ico").write_bytes(out + dirbytes + b"".join(entries))
    print("steam_pred.ico written:", Path("steam_pred.ico").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
