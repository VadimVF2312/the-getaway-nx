# Lays PPM frames out on one PNG: frames.ps1 -Out sheet.png -Files a.ppm,b.ppm
param([string]$Out,[string[]]$Files,[int]$Columns=3)
Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing @"
using System;using System.Drawing;using System.Drawing.Imaging;using System.IO;using System.Runtime.InteropServices;
public static class Ppm{public static Bitmap Read(string p){byte[] b=File.ReadAllBytes(p);int i=0;string[] t=new string[4];for(int k=0;k<4;k++){int s=i;while(b[i]>32)i++;t[k]=System.Text.Encoding.ASCII.GetString(b,s,i-s);i++;}int w=int.Parse(t[1]),h=int.Parse(t[2]);Bitmap m=new Bitmap(w,h,PixelFormat.Format24bppRgb);BitmapData d=m.LockBits(new Rectangle(0,0,w,h),ImageLockMode.WriteOnly,m.PixelFormat);byte[] o=new byte[d.Stride*h];for(int y=0;y<h;y++)for(int x=0;x<w*3;x+=3){int q=i+y*w*3+x,r=y*d.Stride+x;o[r]=b[q+2];o[r+1]=b[q+1];o[r+2]=b[q];}Marshal.Copy(o,0,d.Scan0,o.Length);m.UnlockBits(d);return m;}}
"@
$w=480;$h=336;$sheet=New-Object Drawing.Bitmap ($w*$Columns),($h*[Math]::Ceiling($Files.Count/$Columns)); $g=[Drawing.Graphics]::FromImage($sheet); $n=0
foreach($f in $Files){ $b=[Ppm]::Read((Resolve-Path $f)); $x=$w*($n%$Columns); $y=$h*[Math]::Floor($n/$Columns); $g.DrawImage($b,$x,$y,$w,$h); $g.DrawString((Split-Path $f -Leaf),(New-Object Drawing.Font 'Arial',10),[Drawing.Brushes]::Yellow,$x+4,$y+4); $b.Dispose(); $n++ }
$sheet.Save($Out)
