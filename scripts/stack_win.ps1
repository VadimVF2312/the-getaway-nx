# Prints who calls whom in a running ps2run.exe: samples each thread's stack and resolves it with the linker map.
param([int]$Id,[string]$Map,[int]$Samples=30)
Add-Type @"
using System;using System.Collections.Generic;using System.Runtime.InteropServices;
public static class Stk{
[DllImport("kernel32")]static extern IntPtr OpenThread(int a,bool b,int c);[DllImport("kernel32")]static extern int SuspendThread(IntPtr h);[DllImport("kernel32")]static extern int ResumeThread(IntPtr h);[DllImport("kernel32")]static extern bool CloseHandle(IntPtr h);
[DllImport("kernel32")]static extern bool GetThreadContext(IntPtr h,IntPtr c);[DllImport("kernel32")]static extern bool ReadProcessMemory(IntPtr p,IntPtr a,byte[] b,IntPtr n,out IntPtr r);
public static long[] Take(IntPtr proc,int tid,long lo,long hi){IntPtr h=OpenThread(0x1A,false,tid);if(h==IntPtr.Zero)return new long[0];IntPtr m=Marshal.AllocHGlobal(1300);IntPtr a=(IntPtr)(((long)m+15)&~15L);for(int i=0;i<1232;i+=4)Marshal.WriteInt32(a,i,0);Marshal.WriteInt32(a,0x30,0x100003);SuspendThread(h);var o=new List<long>();if(GetThreadContext(h,a)){long rip=Marshal.ReadInt64(a,0xF8),rsp=Marshal.ReadInt64(a,0x98);o.Add(rip-lo);byte[] b=new byte[3072];IntPtr r;ReadProcessMemory(proc,(IntPtr)rsp,b,(IntPtr)b.Length,out r);for(int i=0;i+8<=(int)r;i+=8){long v=BitConverter.ToInt64(b,i);if(v>=lo&&v<hi)o.Add(v-lo);}}ResumeThread(h);CloseHandle(h);Marshal.FreeHGlobal(m);return o.ToArray();}}
"@
$r=Get-Process -Id $Id; $lo=$r.MainModule.BaseAddress.ToInt64(); $hi=$lo+$r.MainModule.ModuleMemorySize
$pref=0L; $syms=New-Object 'Collections.Generic.SortedList[long,string]'
foreach($l in [IO.File]::ReadLines($Map)){ if($l -match 'Preferred load address is ([0-9a-fA-F]+)'){ $pref=[Convert]::ToInt64($matches[1],16) } elseif($l -match '^\s*0001:[0-9a-fA-F]{8}\s+(\S+)\s+([0-9a-fA-F]{16})\s'){ $syms[[Convert]::ToInt64($matches[2],16)-$pref]=$matches[1] } }
$keys=New-Object long[] $syms.Count; $syms.Keys.CopyTo($keys,0)
function Name($v){ $i=[Array]::BinarySearch($keys,[long]$v); if($i -lt 0){ $i=-bnot $i; $i-- }; if($i -lt 0 -or $v -gt $keys[-1]+0x4000){ return $null }; $n=$syms[$keys[$i]]; "{0}+{1:x}" -f $n.Substring(0,[Math]::Min(70,$n.Length)),($v-$keys[$i]) }
$count=@{}
for($k=0;$k -lt $Samples;$k++){ foreach($t in $r.Threads){ $v=[Stk]::Take($r.Handle,$t.Id,$lo,$hi); if($v.Count -gt 1){ $c=($v | Select-Object -Skip 1 | ForEach-Object { Name $_ } | Where-Object { $_ } | Select-Object -First 9) -join "`n    "; $top= if($v[0] -ge 0 -and $v[0] -lt ($hi-$lo)){ Name $v[0] } else { '[system]' }; $key="$top`n    $c"; $count[$key]=1+$count[$key] } }; Start-Sleep -Milliseconds 40 }
$count.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 6 | ForEach-Object { "$($_.Value)x $($_.Key)" }
