# Runs the Windows build headless with a time limit and keeps its log and frames in games/getaway/<name>.
param([string]$Name,[string]$Disc,[int]$Frames=1500,[int]$Every=150,[int]$Seconds=55,[string[]]$Extra=@())
$port=Split-Path $PSScriptRoot; $out="$port\games\getaway\$Name"
New-Item -ItemType Directory -Force "$out\shots" | Out-Null
$a=@("`"$port\..\assets\SCUS_971.33`"",'--disc',"`"$Disc`"",'--memcard',"`"$out\card.ps2`"",'--misses',"`"$out\misses.txt`"",'--frames',$Frames,'--frames-dir',"`"$out\shots`"",'--frame-every',$Every)+$Extra
$sw=[Diagnostics.Stopwatch]::StartNew()
$r=Start-Process "$port\build\pc\ps2run.exe" -ArgumentList $a -RedirectStandardError "$out\err.log" -RedirectStandardOutput "$out\out.log" -PassThru -WindowStyle Hidden
$null=$r.Handle
if(!$r.WaitForExit($Seconds*1000)){ $r.Kill(); $r.WaitForExit(); "${Name}: time limit after $($sw.Elapsed.TotalSeconds) s" } else { "${Name}: exit $($r.ExitCode) after $($sw.Elapsed.TotalSeconds) s" }
