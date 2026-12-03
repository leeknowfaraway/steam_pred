$items = Get-Clipboard -Format FileDropList
if ($items) {
  foreach ($i in $items) { Write-Output ("{0} | {1} bytes" -f $i.FullName, $i.Length) }
} else {
  Write-Output "CLIPBOARD-EMPTY"
}
