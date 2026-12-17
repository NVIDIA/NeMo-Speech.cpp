# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
<#
.SYNOPSIS
    Import the Visual Studio C++ build environment (vcvars) into this PowerShell process.

.DESCRIPTION
    Finds the newest Visual Studio with the C++ tools for -Architecture, runs the vcvars batch
    file for this host and target, and copies the environment it sets into the current process.
    nvcc needs it: on Windows its only supported CUDA host compiler is cl.exe.
    scripts\windows\build.ps1 uses it; a GitHub Actions step passes -GitHubEnv so that the
    later steps of the job get the environment too. Outputs the Visual Studio installation path.

.PARAMETER Architecture
    Target architecture: x64 (default) or arm64.

.PARAMETER VsVersion
    vswhere version range of the Visual Studio to use when several are installed, for example
    '[17.0,18.0)' for 2022 (default: the newest).

.PARAMETER GitHubEnv
    Also append the variables that vcvars changes to the file named by GITHUB_ENV.

.EXAMPLE
    pwsh scripts\windows\import-msvc-env.ps1 -Architecture x64 -GitHubEnv
#>
[CmdletBinding()]
param(
    [ValidateSet('x64', 'arm64')]
    [string]$Architecture = 'x64',
    [string]$VsVersion,
    [switch]$GitHubEnv
)

$ErrorActionPreference = 'Stop'
if ($GitHubEnv -and -not $env:GITHUB_ENV) { throw '-GitHubEnv needs GITHUB_ENV (a GitHub Actions step).' }

$hostArch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "vswhere not found; install VS 2022 Build Tools (VC++ workload)." }
$vcToolset = if ($Architecture -eq 'arm64') { 'Microsoft.VisualStudio.Component.VC.Tools.ARM64' }
             else { 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64' }
$vsVersionRange = if ($VsVersion) { @('-version', $VsVersion) } else { @() }
$vsPath = & $vswhere -latest -products * @vsVersionRange -requires $vcToolset -property installationPath
if (-not $vsPath) { throw "No VS install with the C++ toolset for $Architecture found." }
$vcvarsBat = if ($hostArch -eq 'ARM64' -and $Architecture -eq 'x64') {
    'vcvarsarm64_x64.bat'
} elseif ($hostArch -ne 'ARM64' -and $Architecture -eq 'arm64') {
    'vcvarsamd64_arm64.bat'
} elseif ($Architecture -eq 'arm64') {
    'vcvarsarm64.bat'
} else {
    'vcvars64.bat'
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\$vcvarsBat"
if (-not (Test-Path $vcvars)) { throw "$vcvarsBat not found at $vcvars" }
Write-Host "==> importing MSVC env from $vsPath ($vcvarsBat)"
cmd /c "`"$vcvars`" >NUL 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') {
        $name, $value = $Matches[1], $Matches[2]
        if ($GitHubEnv -and [Environment]::GetEnvironmentVariable($name) -ne $value) {
            Add-Content -Path $env:GITHUB_ENV -Value "$name=$value"
        }
        Set-Item -Path "env:$name" -Value $value
    }
}
$vsPath
