# Times the 3D scene from a saved state: bench.ps1 -Name x -Set @{PS2_SCALE='2'} [-From 1064 -Count 30] [-State file] [-Shots n]
param([string]$Name = 'bench', [hashtable]$Set = @{}, [string]$State = 'scene.state', [int]$From = 1064, [int]$Count = 30, [int]$Shots = 0, [int]$Seconds = 40, [string]$Extra = '', [string]$Exe = 'ps2run.exe')
$port = Split-Path $PSScriptRoot
$project = Split-Path $port
$games = "$port\games\getaway"
$out = "$games\$Name"
New-Item -ItemType Directory -Force "$out\shots" | Out-Null
$iso = (Get-ChildItem "$project\*.iso" | Select-Object -First 1).FullName
$Set['PS2_TIME'] = "$From,$Count"
foreach ($k in $Set.Keys) { Set-Item "env:$k" $Set[$k] }
$line = "`"$project\assets\SCUS_971.33`" --disc `"$iso`" --memcard `"$out\card.ps2`" --misses `"$out\misses.txt`" --frames $($From + $Count + 2) --load-state `"$games\$State`" $Extra"
if ($Shots) { $line += " --frames-dir `"$out\shots`" --frame-every $Shots" }
$run = Start-Process "$port\build\pc\$Exe" -ArgumentList $line -RedirectStandardError "$out\err.log" -RedirectStandardOutput "$out\out.log" -PassThru -WindowStyle Hidden
$null = $run.Handle
if (!$run.WaitForExit($Seconds * 1000)) { $run.Kill(); $run.WaitForExit(); "${Name}: time limit" }
foreach ($k in $Set.Keys) { Remove-Item "env:$k" }
"${Name}: cpu $([int]$run.TotalProcessorTime.TotalMilliseconds) ms"
Select-String "$out\err.log" -Pattern '\[time\]|\[gpu\] (\d+ sub|GL|shader|time)|GPU renderer' | ForEach-Object { '  ' + $_.Line }
