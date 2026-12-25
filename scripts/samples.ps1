# Names the hottest functions in a PS2_SAMPLE file with the linker map: samples.ps1 samp.txt [-Top 25]
param([string]$File, [int]$Top = 25)
$map = "$(Split-Path $PSScriptRoot)\build\pc\ps2run.map"
$pref = 0L
$syms = New-Object 'Collections.Generic.SortedDictionary[long,string]'
foreach ($l in [IO.File]::ReadLines($map)) {
    if ($l -match 'Preferred load address is ([0-9a-fA-F]+)') { $pref = [Convert]::ToInt64($matches[1], 16) }
    elseif ($l -match '^\s*000\d:[0-9a-fA-F]{8}\s+(\S+)\s+([0-9a-fA-F]{16})\s') { $syms[[Convert]::ToInt64($matches[2], 16) - $pref] = $matches[1] }
}
$keys = New-Object long[] $syms.Count
$syms.Keys.CopyTo($keys, 0)
$sum = @{}; $all = 0
foreach ($l in [IO.File]::ReadLines($File)) {
    $p = $l.Split(' '); $rip = [Convert]::ToInt64($p[0], 16); $n = [int]$p[1]; $all += $n
    $i = [Array]::BinarySearch($keys, $rip); if ($i -lt 0) { $i = -bnot $i; $i-- }
    $name = if ($rip -gt $keys[-1] + 0x100000 -or $i -lt 0) { '[system or driver] ' + ('{0:x}' -f ($rip -shr 20)) } else { $syms[$keys[$i]] }
    $sum[$name] += $n
}
$sum.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First $Top | ForEach-Object { '{0,5:n1}% {1}' -f (100.0 * $_.Value / $all), $_.Key.Substring(0, [Math]::Min(110, $_.Key.Length)) }
"samples: $all"
