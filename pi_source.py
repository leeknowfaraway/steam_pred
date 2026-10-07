# -*- coding: utf-8 -*-
"""PI 实时取数适配层: 统一输出"最近hist_window_min分钟的tag宽表(ts为索引)".

四种模式(config: pi.mode):
  afsdk  - AF SDK直连PI Data Archive(推荐): 加载OSIsoft.AFSDK.dll, 以当前Windows身份
           连接PI服务器取1分钟插值归档值. 这正是PI DataLink公式
           =PIArcVal(tag,time,0,"server","auto") 背后的同一底层库与同一取数方式,
           等效于"程序伪装成表格", 全程不需要Excel.
  excel  - 读取 PI DataLink 填充的Excel工作簿(布局同 1号机_1分钟_*.xlsx 模板:
           第1行表头+时间戳(第12列起), 第2行起每行一个测点, 第5列=tag, 值从第12列起)
  csv    - 回放历史CSV(演示/测试), 列: ts + tag列
  webapi - PI Web API直连(/points解析WebID + /streamsets/interpolated批量插值)

连通性自检(在电厂机器上确定可用模式):
  python pi_source.py --diagnose [--server 172.21.224.25]
"""
import sys
import time
import datetime as dt
from pathlib import Path

import pandas as pd
import requests

# frozen(exe)下配置/数据文件一律相对exe目录解析: 不能依赖CWD(计划任务/快捷方式的
# 起始目录任意), 也不能用__file__(onedir下指向_internal而非exe目录)
ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent

# 诊断提示: 部署机上没有python与源码py, 用exe子命令; 开发机用脚本
DIAGNOSE_HINT = "steam_pred.exe diagnose(部署机) 或 python pi_source.py --diagnose(开发机)"


# ---------------------------------------------------------------- AF SDK直连(无Excel取数)
# 装过PI DataLink/AF Client的机器上DLL的常见位置(经典PC布局 + 2023+新布局);
# 找不到时find_afsdk_dll还会扫描PI安装树/GAC/程序目录
AFSDK_DLL_SEARCH = [
    r"C:\Program Files\PI\PC\AF\PublicAssemblies\4.0\OSIsoft.AFSDK.dll",
    r"C:\Program Files (x86)\PI\PC\AF\PublicAssemblies\4.0\OSIsoft.AFSDK.dll",
    r"C:\Program Files\PI\AF\PublicAssemblies\4.0\OSIsoft.AFSDK.dll",
    r"C:\Program Files (x86)\PI\AF\PublicAssemblies\4.0\OSIsoft.AFSDK.dll",
]


def find_afsdk_dll(a=None):
    """定位OSIsoft.AFSDK.dll: config显式路径 > 程序目录 > 常规安装布局 >
    PI安装树扫描(布局随版本变化) > GAC. 找不到返回None.
    模块级(2026-09-07): dry-run/回取入口在不连接PI时也要能报告DLL状态."""
    a = a or {}
    cands = []
    if a.get("dll"):
        cands.append(str(a["dll"]))
    # 程序目录: 把dll拷到exe/脚本旁边即可用, 无需改配置
    cands.append(str(ROOT / "OSIsoft.AFSDK.dll"))
    cands += AFSDK_DLL_SEARCH
    for root in (r"C:\Program Files\PI", r"C:\Program Files (x86)\PI"):
        p = Path(root)
        if p.is_dir():
            cands += [str(x) for x in p.rglob("OSIsoft.AFSDK.dll")]
    gac = Path(r"C:\Windows\Microsoft.NET\assembly\GAC_MSIL\OSIsoft.AFSDK")
    if gac.is_dir():
        cands += [str(x) for x in gac.rglob("OSIsoft.AFSDK.dll")]
    seen = set()
    for c in cands:
        k = str(c).lower()
        if k in seen or not Path(c).exists():
            continue
        seen.add(k)
        f = Path(c)
        # 防拷错文件(2026-09-05): Policy.2.0.OSIsoft.AFSDK.dll是.NET版本策略程序集
        # (仅十几KB, 负责版本重定向), 不是AF SDK本体; 真OSIsoft.AFSDK.dll有几MB.
        # 文件名必须正好是OSIsoft.AFSDK.dll且>500KB
        if f.name.lower() != "osisoft.afsdk.dll":
            continue
        if f.stat().st_size < 500 * 1024:
            continue
        return c
    return None


class AfSdkSource:
    """AF SDK直连PI Data Archive —— "程序伪装成DataLink".

    PIArcVal公式真正调用的是OSIsoft.AFSDK(PI DataLink自带的本机类库):
    本类加载同一个OSIsoft.AFSDK.dll, 以当前Windows身份连接同一台PI服务器,
    逐分钟插值取归档值, 与 =PIArcVal(tag,time,0,"server","auto") 完全等效.

    依赖(仅本模式):
      1. pip install pythonnet
      2. 本机装有PI客户端(装过PI DataLink即含AF SDK DLL);
         或在config pi.afsdk.dll显式指定OSIsoft.AFSDK.dll路径
    """

    # 常见DLL位置表(2026-09-07起实现移至模块级find_afsdk_dll/AFSDK_DLL_SEARCH)
    DLL_SEARCH = AFSDK_DLL_SEARCH

    def __init__(self, cfg, tagset):
        a = dict(cfg["pi"].get("afsdk") or {})
        self.server = a.get("server") or cfg["pi"].get("datalink_server", "172.21.224.25")
        self.window = cfg["features"]["hist_window_min"] + 30
        self.tags = list(tagset)
        self._pts = {}          # tag -> PIPoint 解析缓存
        self._missing = {}      # tag -> 首次解析失败时刻(带TTL重试, 防瞬时故障永久化)
        self._span = None       # 已验证可用的1分钟AFTimeSpan(首次取数时试调确定)
        self._init_sdk(a)

    def _find_afsdk(self, a):
        """定位OSIsoft.AFSDK.dll(实现见模块级find_afsdk_dll, 供dry-run等复用)."""
        return find_afsdk_dll(a)

    def _init_sdk(self, a):
        try:
            import clr    # pythonnet
        except ImportError:
            raise RuntimeError(
                "afsdk模式需要pythonnet(pip install pythonnet); "
                "或退回 pi.mode=excel / webapi")
        dll = self._find_afsdk(a)
        if not dll:
            raise RuntimeError(
                "未找到OSIsoft.AFSDK.dll(已查: config指定路径/程序目录/常规PI安装路径/"
                "PI安装树/GAC). 解决方式任选其一:\n"
                "  1) 从装有PI客户端(DataLink/AF Client)的电脑拷 OSIsoft.AFSDK.dll\n"
                "     (连同其同目录dll, 建议整个PublicAssemblies\\4.0文件夹)到本程序目录,\n"
                "     或在config pi.afsdk.dll 填完整路径(纯英文路径);\n"
                "  2) 本机Excel的DataLink能取数的话, config pi.mode 改成 excel\n"
                "     (用取数工作簿模式, 程序读工作簿数值);\n"
                "  3) 安装PI AF Client(含AF SDK).\n"
                "注意: Policy.2.0.OSIsoft.AFSDK.dll(十几KB)是版本策略文件, 不是AF SDK;\n"
                "      要拷的是 OSIsoft.AFSDK.dll(几MB, 同目录).")
        try:
            clr.AddReference(str(dll))
        except Exception as e:
            raise RuntimeError(
                f"OSIsoft.AFSDK.dll加载失败: {dll}\n"
                f"({type(e).__name__}: {str(e)[:200]})\n"
                "常见原因: ①缺伴生依赖——请拷整个PublicAssemblies\\4.0文件夹而非单个dll;\n"
                "②缺.NET Framework 4.x运行时; ③dll与本机.NET版本不匹配.\n"
                "或改用工作簿模式: config pi.mode: excel")
        # 加载方式与PIconnect(pythonnet 3兼容库)同款: DLL目录加入sys.path后按名引用.
        # 2026-09-05现场实测: 按全路径AddReference在pythonnet 3.1下出现
        # "'PIPoint' object has no attribute 'Data'"成员暴露异常
        import sys
        ddir = str(Path(dll).parent)
        if ddir not in sys.path:
            sys.path.append(ddir)
        try:
            clr.AddReference("OSIsoft.AFSDK")
        except Exception:
            clr.AddReference(str(dll))
        from OSIsoft.AF.PI import PIServers, PIPoint
        from OSIsoft.AF.Time import AFTimeRange, AFTimeSpan
        self._PIServers = PIServers
        self._PIPoint = PIPoint
        self._AFTimeRange = AFTimeRange
        self._AFTimeSpan = AFTimeSpan
        print(f"[pi] AF SDK已加载: {dll}")
        self._connect()

    def _connect(self, force=False):
        servers = self._PIServers()
        srv = None
        for s in servers:            # 优先精确匹配已知服务器表
            if s.Name == self.server:
                srv = s
                break
        if srv is None:
            srv = servers[self.server]   # 不在已知表时按主机名新建(与DataLink输入IP同机制)
        # 半开连接(服务端已断但本端IsConnected仍True)时跳过Connect会重连失败,
        # force=True用于异常恢复路径: 无条件重连(AF SDK的Connect幂等)
        if force or not srv.ConnectionInfo.IsConnected:
            srv.Connect()             # Windows集成认证, 等效公式的"auto"连接
        self.srv = srv
        self._pts.clear()
        self._missing.clear()   # 重连成功: 之前因连接抖动判失败的tag允许重新解析

    MISSING_RETRY_SEC = 600    # 解析失败tag的重试间隔(PI侧补建测点/闪断恢复后自愈)

    def _point(self, tag):
        if tag in self._pts:
            return self._pts[tag]
        miss_at = self._missing.get(tag)
        if miss_at is not None and time.time() - miss_at < self.MISSING_RETRY_SEC:
            return None
        try:
            pt = self._PIPoint.FindPIPoint(self.srv, tag)
        except Exception as e:
            # 连接类异常与"点不存在"不区分都会进这里: 带TTL让两类都可自愈
            self._missing[tag] = time.time()
            if len(self._missing) <= 5 or len(self._missing) % 20 == 0:
                print(f"[pi] 测点在PI服务器上未找到/不可访问: {tag}"
                      f"({type(e).__name__}; {self.MISSING_RETRY_SEC // 60}分钟后自动重试)"
                      + (f" (当前{len(self._missing)}个)" if len(self._missing) > 1 else ""))
            return None
        self._pts[tag] = pt
        return pt

    def read(self):
        end = pd.Timestamp.now().floor("1min")
        start = end - pd.Timedelta(minutes=self.window)
        try:
            df = self._fetch(str(start), str(end))
        except Exception:
            # 连接被服务端断开等情况: 强制重连一次再取
            self._connect(force=True)
            df = self._fetch(str(start), str(end))
        if len(df) == 0:
            # 空结果常因断连期FindPIPoint批量失败进_missing(不抛异常): 重连清missing重试一次
            self._connect(force=True)
            df = self._fetch(str(start), str(end))
        if len(df) == 0:
            raise RuntimeError(
                f"AF SDK未取到任何数据(server={self.server}): "
                f"检查测点权限/服务是否运行(可用 {DIAGNOSE_HINT} 自检)")
        return df

    def _span_candidates(self):
        """1分钟AFTimeSpan的候选构造法(按正统程度排序)."""
        cands = []
        try:
            from System import TimeSpan
            cands.append(("TimeSpan带参构造",
                          lambda: self._AFTimeSpan(TimeSpan.FromMinutes(1))))
        except Exception:
            pass
        cands.append(("字符串构造'1m'", lambda: self._AFTimeSpan("1m")))
        cands.append(("Parse('60s')", lambda: self._AFTimeSpan.Parse("60s")))
        cands.append(("属性赋值", self._span_by_property))
        return cands

    def _span_by_property(self):
        span = self._AFTimeSpan()
        span.Minutes = 1
        return span

    def _get_span(self, tr):
        """返回实际可用的1分钟插值步长AFTimeSpan, 成功后缓存.

        构造成功≠生效(2026-09-05现场三连修: ①span.Minutes=1赋值未生效,
        interval=0, AF SDK报"TimeSpan '0' was invalid"; ②改span.Value校验,
        结果Value成员在该AF SDK+pythonnet组合下读不出, 三条路径全被误拒).
        因此不再依赖任何成员校验——用第一个可解析测点实际试调一次
        InterpolatedValues: 抛"TimeSpan"字样的零步长异常就换下一种构造法.
        """
        if self._span is not None:
            return self._span
        pt = None
        for t in self.tags:
            pt = self._point(t)
            if pt is not None:
                break
        fails = []
        for name, mk in self._span_candidates():
            try:
                span = mk()
            except Exception as e:
                fails.append(f"{name}:构造异常({str(e)[:40]})")
                continue
            if pt is None:   # 无测点可试调: 直接采用, 让后续正常报错
                self._span = span
                return span
            try:
                next(iter(pt.InterpolatedValues(tr, span, "", False)), None)
                self._span = span
                print(f"[pi] 插值步长构造方式: {name}")
                return span
            except Exception as e:
                if "TimeSpan" in str(e):
                    fails.append(f"{name}:零步长")
                    continue
                raise    # 其他异常(网络/权限)与步长无关, 原样抛出
        raise RuntimeError("1分钟AFTimeSpan全部构造路径失效: " + "; ".join(fails))

    def _fetch(self, start, end):
        tr = self._AFTimeRange(start, end)
        span = self._get_span(tr)       # 1分钟插值步长(与DataLink模板口径一致)
        # 所有tag都占一列(无数据的整列NaN): 列集不随测点瞬时坏点/断链波动,
        # 否则rolling.csv的列结构每轮漂移, 追加端会被迫整文件重对齐
        cols = {t: {} for t in self.tags}
        for t in self.tags:
            pt = self._point(t)
            if pt is None:
                continue
            s = cols[t]
            # PIPoint实例方法(与Data.InterpolatedValues等价, PIconnect同款用法);
            # pythonnet 3.1对PIPoint.Data属性暴露有兼容问题(现场实测AttributeError)
            try:
                vals = pt.InterpolatedValues(tr, span, "", False)
            except AttributeError:
                vals = pt.Data.InterpolatedValues(tr, span, "", False)
            for v in vals:
                try:
                    if not v.IsGood:
                        continue
                    ts = pd.Timestamp(v.Timestamp.LocalTime.ToString("yyyy-MM-dd HH:mm:ss"))
                    s[ts] = float(v.Value)
                except (TypeError, ValueError):
                    continue   # 数字状态/枚举值等非数值
        df = pd.DataFrame({t: pd.Series(s, dtype=float) for t, s in cols.items()}).sort_index()
        df.index.name = "ts"   # rolling.csv归档依赖首列名ts(与excel/csv模式一致)
        return df


# ---------------------------------------------------------------- Excel(DataLink)
class ExcelDataLinkSource:
    META_TAG_COL = 4      # 0基: 第5列是对应Tag
    DATA_START_COL = 11   # 0基: 第12列起是时间序列
    DATA_START_ROW = 1    # 0基: 第2行起是测点数据
    EXCEL_EPOCH = pd.Timestamp("1899-12-30")   # Excel 1900日期系统序列号原点

    @classmethod
    def _parse_time_cell(cls, v):
        """时间单元格解析. DataLink机器上公式计算保存后是Excel序列号(数值),
        pd.to_datetime会把数值误当纳秒解释成1970年(2026-09-05现场实测触发停滞
        守卫"数据时间1970-01-01"), 数值必须按1900序列号显式换算.
        序列号越界(如坏格缓存的0/1, 换算成1899年)按无效处理: 放行会被当合法
        时间进入1分钟网格, date_range跨百年=千万行reindex直接内存爆炸."""
        if isinstance(v, dt.datetime):
            return pd.Timestamp(v)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not pd.isna(v):
            serial = float(v)
            if not (30000.0 <= serial <= 80000.0):   # 约1982~2119年之外=坏格
                return pd.NaT
            return cls.EXCEL_EPOCH + pd.Timedelta(days=serial)
        return pd.to_datetime(v, errors="coerce")

    def __init__(self, cfg, tagset):
        f = Path(cfg["pi"]["excel_file"])
        if not f.is_absolute():
            f = ROOT / f    # 相对路径一律锚定程序目录, 与CWD(计划任务起始目录)解耦
        self.file = f
        self.window = cfg["features"]["hist_window_min"] + 30   # 多取一些余量
        if not self.file.exists():
            raise FileNotFoundError(
                f"找不到PI DataLink工作簿: {self.file}\n"
                f"请先在电厂机器上用PI DataLink填充该模板并保存(或另存副本后改config.pi.excel_file)")
        self.tagset = set(tagset)

    def read(self):
        # 优先读"PI数据"sheet(生成的工作簿含"使用说明"首sheet), 否则第一个sheet
        xl = pd.ExcelFile(self.file, engine="openpyxl")
        sheet = "PI数据" if "PI数据" in xl.sheet_names else xl.sheet_names[0]
        raw = xl.parse(sheet, header=None)
        ts = pd.Series([self._parse_time_cell(v)
                        for v in raw.iloc[0, self.DATA_START_COL:].values])
        keep = ts.notna().values
        ts = ts[keep]
        if len(ts) == 0:
            raise ValueError("工作簿时间行(第1行, 第12列起)没有可解析的时间戳, DataLink是否已刷新?")
        # 只要最近窗口
        ts = ts.iloc[-self.window:]
        rows = {}
        for i in range(self.DATA_START_ROW, len(raw)):
            tag = str(raw.iat[i, self.META_TAG_COL]).strip()
            if tag in self.tagset:
                vals = pd.to_numeric(raw.iloc[i, self.DATA_START_COL:], errors="coerce").values[keep]
                rows[tag] = vals[-self.window:]
        if not rows:
            raise ValueError(f"工作簿中未匹配到任何taglist测点(共{len(self.tagset)}个)")
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(ts, name="ts"))
        # 修剪尾部整行NaN(DataLink刷新后残留的旧时间列)
        while len(df) and df.iloc[-1].notna().sum() == 0:
            df = df.iloc[:-1]
        if len(df) == 0:
            raise ValueError(
                "工作簿数据区为空: PIArcVal公式尚未在装有PI DataLink的Excel中"
                "计算并保存(打开工作簿->F9->Ctrl+S后再试)")
        return df


# ---------------------------------------------------------------- CSV回放
class CsvReplaySource:
    """回放历史CSV: 每次read()返回截至当前进度的最新窗口; realtime=True时按墙钟推进."""

    def __init__(self, cfg, tagset, realtime=False, speed=60.0):
        files = cfg["pi"].get("replay_files") or [cfg["pi"].get("csv_file", "")]
        files = [f for f in files if f]
        if not files:
            raise RuntimeError(
                "csv回放模式未指定文件: 在config pi.replay_files/pi.csv_file配置, "
                "或命令行 --csv-file <路径> 传入")
        dfs = []
        for f in files:
            p = Path(f)
            if not p.is_absolute():
                p = ROOT / f     # exe下__file__指向_internal, 相对路径锚定程序目录
            d = pd.read_csv(p, parse_dates=["ts"]).set_index("ts").sort_index()
            dfs.append(d)
        self.df = pd.concat(dfs).sort_index()
        self.df = self.df[~self.df.index.duplicated()]
        cols = [c for c in self.df.columns if c in set(tagset)]
        self.df = self.df[cols]
        self.window = cfg["features"]["hist_window_min"] + 30
        self.pos = self.window
        self.realtime = realtime
        self.speed = speed   # 回放倍速(每秒推进的分钟数); realtime=False时全速
        self.t_last = time.time()

    def read(self):
        if self.pos >= len(self.df):
            raise StopIteration("回放结束")
        if self.realtime:
            adv = max(1, int((time.time() - self.t_last) * self.speed / 60))
            self.pos = min(len(self.df), self.pos + adv)
            self.t_last = time.time()
        else:
            self.pos = min(len(self.df), self.pos + 1)
        return self.df.iloc[max(0, self.pos - self.window):self.pos]


# ---------------------------------------------------------------- PI Web API
class PiWebApiSource:
    # WebID解析失败tag的重试间隔(与afsdk._missing同款): 永久404/无权限的测点
    # 不带TTL的话每分钟read()都会重新解析一遍, 白耗请求与轮次耗时
    WID_RETRY_SEC = 600

    def __init__(self, cfg, tagset):
        w = cfg["pi"]["webapi"]
        self.base = w["base_url"].rstrip("/")
        # 厂内PI Web API常用自签名证书: 默认校验, 配置 verify_ssl=false 时才关闭
        self.verify = bool(w.get("verify_ssl", True))
        self.session = requests.Session()
        if w.get("auth") == "basic" and w.get("username"):
            self.session.auth = (w["username"], w.get("password", ""))
        else:
            self.session.auth = None   # Windows集成认证可装requests-negotiate-sspi
        self.server = w.get("data_server", "")
        self.window = cfg["features"]["hist_window_min"] + 30
        self.tags = list(tagset)
        self._webids = {}
        self._miss_wid = {}    # tag -> 解析失败时刻(TTL内不再重试)

    def _url(self, path):
        return f"{self.base}{path}"

    def _get(self, path, **kw):
        r = self.session.get(self._url(path), timeout=kw.pop("timeout", 15), verify=self.verify, **kw)
        r.raise_for_status()
        return r

    def _resolve_webids(self):
        """按tag解析WebID(带缓存), path方式逐个解析, 仅首次产生请求.

        GET /points?path=... (GetPointByPath)返回的是单个Point对象(顶层WebId字段),
        不是{Items:[...]}集合 —— 返回Items的是/points/search等端点, 两种形态都兼容.
        """
        todo = [t for t in self.tags
                if t not in self._webids
                and time.time() - self._miss_wid.get(t, 0.0) >= self.WID_RETRY_SEC]
        if not todo:
            return
        if not self.server:
            srvs = self._get("/dataservers").json().get("Items", [])
            if not srvs:
                raise RuntimeError("PI Web API未返回任何Data Server")
            self.server = srvs[0]["Name"]
        n404 = 0
        for t in todo:
            try:
                rr = self.session.get(self._url("/points"),
                                      params={"path": f"\\\\{self.server}\\{t}"},
                                      timeout=15, verify=self.verify)
            except Exception as e:
                print(f"[pi][webapi] 解析{t}请求失败: {type(e).__name__}: {e}")
                self._miss_wid[t] = time.time()
                continue
            if rr.status_code == 404:
                n404 += 1
                self._miss_wid[t] = time.time()
                continue
            if not rr.ok:
                self._miss_wid[t] = time.time()
                continue
            try:
                j = rr.json() if rr.text else {}
            except Exception:
                self._miss_wid[t] = time.time()   # 200但畸形响应体: 当作该点解析失败
                continue
            webid = j.get("WebId") if isinstance(j, dict) else None
            if not webid:   # 兼容返回集合形态的网关
                items = (j or {}).get("Items", []) if isinstance(j, dict) else []
                webid = items[0].get("WebId") if items else None
            if webid:
                self._webids[t] = webid
                self._miss_wid.pop(t, None)
            else:
                self._miss_wid[t] = time.time()
        if n404:
            print(f"[pi][webapi] {n404}个测点在服务器上未找到(404), 已跳过")

    @staticmethod
    def _to_naive_local(ts):
        """PI Web API时间戳一律UTC(tz-aware): 转本地墙钟再去时区标记,
        与afsdk/excel模式的naive本地时间口径一致(否则停滞守卫naive-aware相减抛TypeError)."""
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert(dt.datetime.now().astimezone().tzinfo).tz_localize(None)
        return t

    def read(self):
        self._resolve_webids()
        end = dt.datetime.now().astimezone()      # 带本地时区偏移, 不依赖服务器时区
        start = end - dt.timedelta(minutes=self.window + 5)
        found = [(t, w) for t, w in ((t, self._webids.get(t)) for t in self.tags) if w]
        if not found:
            raise RuntimeError("未能解析任何测点的WebID, 检查PI Web API地址/权限/测点名")
        r = self._get("/streamsets/interpolated",
                      params=[("webid", w) for _, w in found] +
                             [("startTime", start.isoformat()),
                              ("endTime", end.isoformat()),
                              ("interval", "1m")], timeout=60)
        items = r.json().get("Items", []) if isinstance(r.json(), dict) else r.json()
        # 列集对全部tag稳定(与afsdk同口径): 404/解析失败的tag整列NaN,
        # 否则rolling.csv的列集随解析成功率波动, 追加端每轮误判"列变更"整文件重写
        cols = {t: {} for t in self.tags}
        w2t = {w: t for t, w in found}
        for entry in items:
            t = w2t.get(entry.get("WebId"))
            if t is None:
                continue   # 网关按webid回带, 不依赖请求顺序
            for v in entry.get("Items", []):
                if v.get("Good"):
                    cols[t][self._to_naive_local(v["Timestamp"])] = v.get("Value")
        df = pd.DataFrame({t: pd.Series(s, dtype=float) for t, s in cols.items()}).sort_index()
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if len(df) == 0:
            raise RuntimeError(
                f"PI Web API未取到任何数据({self.base}): 响应Items为空/全非Good, "
                "检查测点权限与服务状态")
        return df


def make_source(cfg, tagset, realtime=False, speed=60.0):
    mode = cfg["pi"].get("mode", "excel")
    if mode == "afsdk":
        return AfSdkSource(cfg, tagset)
    if mode == "excel":
        return ExcelDataLinkSource(cfg, tagset)
    if mode == "csv":
        return CsvReplaySource(cfg, tagset, realtime=realtime, speed=speed)
    if mode == "webapi":
        return PiWebApiSource(cfg, tagset)
    raise ValueError(f"未知pi.mode: {mode}")


# ---------------------------------------------------------------- 连通性自检
def diagnose(cfg, server=None, tag=None):
    """在电厂机器上逐项自检, 判断哪种取数模式可用."""
    print("=" * 62)
    print("PI 取数连通性自检")
    print("=" * 62)
    server = server or cfg["pi"].get("datalink_server", "172.21.224.25")
    cfg["pi"].setdefault("afsdk", {})["server"] = server
    if tag is None:
        tag = next(iter(cfg["targets"].values()))["tag"]
    tagset = {tag}

    # --- 1. AF SDK直连(推荐, 无需Excel) ---
    print(f"\n[1] AF SDK 直连 (server={server}, tag={tag})")
    try:
        src = AfSdkSource(cfg, tagset)
        print(f"    DLL加载/服务器连接: OK (已知服务器表: "
              f"{', '.join(s.Name for s in src._PIServers())[:80]})")
        df = src.read()
        tail = df[tag].dropna().tail(3)
        if len(tail):
            print(f"    取数成功, 最近值: "
                  + "; ".join(f"{t}={v:g}" for t, v in tail.items()))
            print("    => 结论: pi.mode=afsdk 可用(推荐, 程序直连PI, 不依赖Excel)")
        else:
            print(f"    连接成功但 {tag} 无有效值, 检查测点名/权限")
    except Exception as e:
        print(f"    不可用: {type(e).__name__}: {e}")
        print("       (需 pip install pythonnet + 本机装有PI客户端, 见README)")

    # --- 2. PI Web API (端到端: 实际解析WebID并取一次数, 只看/system/status会误判) ---
    w = cfg["pi"].get("webapi", {})
    base = w.get("base_url", "")
    print(f"\n[2] PI Web API ({base})")
    try:
        src = PiWebApiSource(cfg, tagset)
        df = src.read()
        tail = df[tag].dropna().tail(3) if tag in df.columns else pd.Series(dtype=float)
        if len(tail):
            print("    取数成功, 最近值: "
                  + "; ".join(f"{t}={v:g}" for t, v in tail.items()))
            print("    => 结论: pi.mode=webapi 可用")
        else:
            print(f"    服务可达, 但 {tag} 无有效值, 检查测点名/权限")
    except Exception as e:
        print(f"    不可用: {type(e).__name__}: {e}")

    # --- 3. Excel DataLink工作簿 ---
    f = Path(cfg["pi"].get("excel_file", ""))
    if str(f) and not f.is_absolute():
        f = ROOT / f
    print(f"\n[3] Excel DataLink工作簿 ({f})")
    if str(f) and f.is_file():
        try:
            src = ExcelDataLinkSource(cfg, tagset)
            df = src.read()
            print(f"    读取OK, {len(df)}行, 最新时间 {df.index.max()}"
                  + (" (注意: 需有人用DataLink刷新并保存)" if len(df) else ""))
        except Exception as e:
            print(f"    读取失败: {e}")
    else:
        print("    文件不存在(用 make_datalink_workbook.py 生成)")
    print("\n结论: 优先把 config pi.mode 设为 afsdk; 不可用时按上面可用的模式设置.")


if __name__ == "__main__":
    import argparse
    import sys

    import yaml

    ap = argparse.ArgumentParser(description="PI取数连通性自检")
    ap.add_argument("--diagnose", action="store_true", help="运行自检")
    ap.add_argument("--server", default=None, help="PI服务器地址(默认读config)")
    ap.add_argument("--tag", default=None, help="用哪个测点试取数(默认第一个预测目标)")
    a = ap.parse_args()
    if not a.diagnose:
        ap.print_help()
        sys.exit(0)
    _root = Path(__file__).resolve().parent
    _cfg = yaml.safe_load((_root / "config.yaml").read_text(encoding="utf-8"))
    diagnose(_cfg, server=a.server, tag=a.tag)
