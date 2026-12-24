[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$SkipShortcut,
    [string]$ShortcutPath = (Join-Path ([Environment]::GetFolderPath('Desktop')) '会议助手.lnk')
)

$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $PSScriptRoot
$iconPath    = Join-Path $projectRoot 'src\meeting_assistant\assets\app-icon.ico'
$csPath      = Join-Path $projectRoot 'launcher\MeetingAssistant.cs'
$exePath     = Join-Path $projectRoot 'MeetingAssistant.exe'

if (-not (Test-Path -LiteralPath $iconPath)) {
    throw "未找到图标文件：$iconPath"
}

if (-not $SkipBuild) {
    if (-not (Test-Path -LiteralPath $csPath)) {
        throw "未找到启动器源码：$csPath"
    }

    $cscCandidates = @(
        'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe',
        'C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe'
    )
    $cscPath = $cscCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (-not $cscPath) {
        throw "未在本机找到 .NET Framework 4 的 csc.exe（已检查：$($cscCandidates -join '、')），请确认系统已启用 .NET Framework 4.x。"
    }

    & $cscPath /nologo /target:winexe /optimize+ /utf8output "/win32icon:$iconPath" "/out:$exePath" "$csPath"
    if ($LASTEXITCODE -ne 0) {
        throw "编译 MeetingAssistant.exe 失败（退出码：$LASTEXITCODE）。"
    }
}

if (-not $SkipShortcut) {
    if (-not (Test-Path -LiteralPath $exePath)) {
        throw "未找到快捷方式目标文件：$exePath"
    }

    $shortcutDir = Split-Path -Parent $ShortcutPath
    if ($shortcutDir -and -not (Test-Path -LiteralPath $shortcutDir)) {
        New-Item -ItemType Directory -Path $shortcutDir -Force | Out-Null
    }

    $wsh = New-Object -ComObject WScript.Shell
    $shortcut = $wsh.CreateShortcut($ShortcutPath)
    $shortcut.TargetPath = $exePath
    $shortcut.WorkingDirectory = $projectRoot
    $shortcut.IconLocation = "$iconPath,0"
    $shortcut.Description = 'Meeting Assistant 会议录制与智能纪要助手'
    $shortcut.Save()
}

if (-not ('MeetingAssistantShellNotify' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class MeetingAssistantShellNotify
{
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(int wEventId, uint uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
'@
}
[MeetingAssistantShellNotify]::SHChangeNotify(0x08000000, 0x0000, [IntPtr]::Zero, [IntPtr]::Zero)

Write-Host '=== Meeting Assistant 启动器配置完成 ==='
if ($SkipBuild) {
    Write-Host "编译步骤：已跳过（-SkipBuild）"
} else {
    Write-Host "编译产物：$exePath"
}
if ($SkipShortcut) {
    Write-Host "快捷方式：已跳过（-SkipShortcut）"
} else {
    Write-Host "快捷方式：$ShortcutPath"
    Write-Host "指向目标：$exePath"
    Write-Host "图标路径：$iconPath,0"
}
Write-Host '图标缓存：已调用 SHChangeNotify 刷新'
