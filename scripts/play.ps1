# Plays a saved state in the window for a while: play.ps1 -Name x [-Set @{PS2_SCALE='2'}] [-Shot 60] [-Seconds 12]
param([string]$Name = 'play', [hashtable]$Set = @{}, [string]$State = 'scene.state', [int]$Shot = 40, [int]$Seconds = 12, [string]$Extra = '', [string]$Exe = 'ps2run.exe')
$port = Split-Path $PSScriptRoot
$project = Split-Path $port
$out = "$port\games\getaway\$Name"
New-Item -ItemType Directory -Force $out | Out-Null
$iso = (Get-ChildItem "$project\*.iso" | Select-Object -First 1).FullName
$Set['SDL_AUDIODRIVER'] = 'dummy'
$Set['PS2_SHOT'] = "$out\screen.ppm,$Shot"
foreach ($k in $Set.Keys) { Set-Item "env:$k" $Set[$k] }
$line = "`"$project\assets\SCUS_971.33`" --disc `"$iso`" --memcard `"$out\card.ps2`" --misses `"$out\misses.txt`" --window $Extra"
if ($State) { $line += " --load-state `"$port\games\getaway\$State`"" }
$run = Start-Process "$port\build\pc\$Exe" -ArgumentList $line -RedirectStandardError "$out\err.log" -RedirectStandardOutput "$out\out.log" -PassThru
foreach ($k in $Set.Keys) { Remove-Item "env:$k" }
for ($i = 0; $i -lt $Seconds -and !$run.HasExited; $i += 3) { Start-Sleep 3; $run.Refresh(); "$Name $($run.MainWindowTitle)" }
if (!$run.HasExited) { $run.Kill() }
