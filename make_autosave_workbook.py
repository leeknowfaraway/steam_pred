# -*- coding: utf-8 -*-
"""生成excel模式取数工作簿的自动保存方案(免宏.vbs为主 + .bas宏源码为辅).

背景: 预测程序(excel模式)读的是工作簿的磁盘文件, PIArcVal/NOW()公式只在Excel
内存里滚动, 无人Ctrl+S时磁盘内容停在最后保存时刻, 数据时间停滞>10分钟会被
停滞守卫拦截. 本脚本生成两个互补方案:
  1) 自动保存工作簿.vbs —— 免宏(推荐): 双击后台运行, 定时让Excel重算并保存
     打开着的取数工作簿; 无宏安全限制, .xlsx不用改格式.
  2) 自动保存宏.bas —— 宏方案: 在电厂电脑Excel里一次性导入(Alt+F11→导入文件)
     并另存为.xlsm启用宏, 之后工作簿自带每N秒自动保存.
注: 带宏.xlsm无法在开发机直接生成(开发机只有WPS, 其VBA工程对象模型不可访问
且无视MS Office信任注册表; 需在装真Excel+DataLink的电厂机上按.bas步骤生成).

用法: python make_autosave_workbook.py [输出目录, 默认部署包]
"""
import sys
from pathlib import Path

ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) \
    else Path(__file__).resolve().parent

SAVE_SEC = 120   # 自动保存间隔(秒); 守卫阈值10分钟, 2分钟绰绰有余

VBS = r''' ' 免宏自动保存(推荐): 后台定时保存Excel中打开的取数工作簿
' 用法: 在装PI DataLink的那台电脑上双击本文件即后台运行(wscript无窗口);
'       停止=任务管理器结束wscript.exe; 重启电脑后需再次双击(或放启动文件夹)
' 附加方式: 优先 GetObject(工作簿完整路径) —— 对多个Excel实例/SDI各自独立
' 进程的场景鲁棒(ROT只暴露第一个实例, 工作簿在别的实例里就找不到);
' 工作簿尚未打开时 GetObject 会隐式打开它(无人值守时正好兜底).
' 回退: 枚举第一个Excel实例的工作簿(工作簿不在本目录时的兼容路径).
Dim fso, f, wbPath, wb, xl, saved, miss
Set fso = CreateObject("Scripting.FileSystemObject")
miss = 0
Do
  On Error Resume Next
  wbPath = ""
  For Each f In fso.GetFolder(fso.GetParentFolderName(WScript.ScriptFullName)).Files
    If InStr(1, f.Name, "取数工作簿", vbTextCompare) > 0 Then
      If LCase(fso.GetExtensionName(f.Name)) = "xlsx" _
         Or LCase(fso.GetExtensionName(f.Name)) = "xlsm" Then
        wbPath = f.Path
        Exit For
      End If
    End If
  Next
  saved = False
  If wbPath <> "" Then
    Err.Clear
    Set wb = GetObject(wbPath)          ' 附加到任意实例中的该工作簿(未打开则隐式打开)
    If Err.Number = 0 Then
      Err.Clear
      wb.Application.Calculate          ' 先重算, 让NOW()时间行滚动
      wb.Save                           ' 写盘, 预测程序才能读到新值
      If Err.Number = 0 Then saved = True   ' Save失败(只读/磁盘满/模态框)不算成功
    End If
    Err.Clear
  End If
  If Not saved Then
    Err.Clear
    Set xl = GetObject(, "Excel.Application")   ' 回退: 枚举已运行的Excel实例
    If Err.Number = 0 Then
      For Each wb In xl.Workbooks
        If InStr(1, wb.Name, "取数工作簿", vbTextCompare) > 0 Then
          Err.Clear
          xl.Calculate
          wb.Save
          If Err.Number = 0 Then saved = True
        End If
      Next
    End If
    Err.Clear
  End If
  If Not saved Then
    miss = miss + 1
    If miss = 15 Then   ' 连续约30分钟无一次成功保存: 提示一次(不刷屏)
      ' Popup带60秒超时: 不能用WScript.Echo —— 它是模态弹窗, 无人值守(夜间/
      ' 锁屏)时会一直阻塞循环, PI恢复后自动保存也不再恢复, 看门狗反被杀死
      CreateObject("WScript.Shell").Popup _
        "自动保存: 约30分钟未保存成功." & vbCrLf & vbCrLf & _
        "请检查: 1) 取数工作簿(文件名含'取数工作簿')是否与本vbs在同一文件夹," & vbCrLf & _
        "或已用Excel打开; 2) 该Excel能否连上PI服务器." & vbCrLf & _
        "本提示60秒后自动关闭且只出现一次; 停止本脚本=任务管理器结束wscript.exe", _
        60, "取数工作簿自动保存"
    End If
  Else
    miss = 0
  End If
  WScript.Sleep {save_ms}
Loop
'''

BAS = r'''Attribute VB_Name = "Module1"
' ===== 取数工作簿自动保存宏(锅炉汽温/汽压预测程序 excel模式) =====
' 预测程序读的是本文件的磁盘内容; 公式只在Excel内存刷新, 不保存程序读到旧值.
' 导入步骤(一次性, 在装PI DataLink的电脑上):
'   1. 用Excel打开 取数工作簿_实时.xlsx
'   2. Alt+F11 打开VBA编辑器 -> 菜单[文件]->[导入文件]->选本 自动保存宏.bas
'   3. Alt+F8 运行 ScheduleNext (启动定时器)
'   4. 另存为 xlsm格式(取数工作簿_实时.xlsm), 以后打开时点"启用宏";
'      预测程序config pi.excel_file 改成该.xlsm文件名
' 关闭工作簿前先 Alt+F8 运行 StopAutoSave 取消定时器(防Excel重开文件)

Public Const SAVE_SEC As Long = {save_sec}      ' 自动保存间隔(秒), 可改
Public NextRun As Double

Public Sub AutoSaveWb()
    On Error Resume Next
    Application.Calculate               ' 先重算, 确保NOW()时间行滚动
    ThisWorkbook.Save
    ScheduleNext
End Sub

Public Sub ScheduleNext()
    On Error Resume Next
    NextRun = Now + TimeSerial(0, 0, SAVE_SEC)
    Application.OnTime NextRun, "AutoSaveWb"
End Sub

Public Sub StopAutoSave()
    On Error Resume Next
    Application.OnTime NextRun, "AutoSaveWb", , False
End Sub
'''

README_TXT = """excel模式自动保存方案(二选一)
================================

问题: 预测程序读的是工作簿的磁盘文件; PIArcVal/NOW()公式只在Excel内存里刷新,
不保存(Ctrl+S)程序读到的就是旧值 —— 网页"数据时间"会停在最后保存时刻,
超过10分钟被停滞守卫拦截(暂停预测).

方案A(推荐, 免宏): 自动保存工作簿.vbs
  1. 把本文件夹拷到装PI DataLink的那台电脑(和取数工作簿在一起)
  2. 用Excel打开 取数工作簿_实时.xlsx
  3. 双击 自动保存工作簿.vbs —— 后台运行, 每{save_sec}秒自动重算+保存
     (验证: 任务管理器有wscript.exe进程; 网页"数据时间"跟随当前时间)
  4. 停止=任务管理器结束wscript.exe; 开机自启=把.vbs放入启动文件夹
  (Win+R输入 shell:startup 回车即打开启动文件夹)

方案B(宏): 自动保存宏.bas
  1. 用Excel打开 取数工作簿_实时.xlsx
  2. Alt+F11 -> [文件]->[导入文件] -> 选 自动保存宏.bas
  3. Alt+F8 运行 ScheduleNext
  4. 另存为"Excel启用宏的工作簿"= 取数工作簿_实时.xlsm; 以后打开点"启用宏"
  5. 预测程序 config.yaml: pi.excel_file 改成 "取数工作簿_实时.xlsm"
  注意: 关闭工作簿前 Alt+F8 运行 StopAutoSave(防定时器把文件重新打开)

无论哪种方案: 取数工作簿必须一直开着, 且Excel能连上PI服务器.

更省心: afsdk模式(程序直连PI)不需要Excel开着也不需要保存, 若DLL可用建议优先.
"""


def main():
    outdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "部署包"
    if not outdir.is_absolute():
        outdir = (ROOT / outdir).resolve()
    outdir.mkdir(exist_ok=True)
    (outdir / "自动保存工作簿.vbs").write_text(
        VBS.format(save_ms=SAVE_SEC * 1000), encoding="gbk")
    (outdir / "自动保存宏.bas").write_text(
        BAS.format(save_sec=SAVE_SEC), encoding="gbk")
    (outdir / "excel模式自动保存-读我.txt").write_text(
        README_TXT.format(save_sec=SAVE_SEC), encoding="utf-8-sig")
    print(f"[ok] 已生成到 {outdir}: 自动保存工作簿.vbs / 自动保存宏.bas / "
          f"excel模式自动保存-读我.txt (间隔{SAVE_SEC}s)")


if __name__ == "__main__":
    main()
