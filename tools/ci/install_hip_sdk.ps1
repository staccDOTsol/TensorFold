# Install AMD HIP SDK 7.2 when hipcc is not already on disk. The -install switch is silent and does not reboot.
$ErrorActionPreference = "Stop"
$Version = "7.2"
$InstallerName = "AMD-Software-PRO-Edition-26.Q3-Win11-For-HIP.exe"
$Url = "https://download.amd.com/developer/eula/rocm-hub/$InstallerName"
$Cache = "C:\hip-sdk-cache"
$Installer = Join-Path $Cache $InstallerName
$Log = Join-Path $Cache "installer_log.txt"

function Find-Hipcc {
    $roots = @(
        "C:\Program Files\AMD\ROCm\$Version",
        "C:\Program Files\AMD\ROCm",
        "C:\Program Files\AMD"
    )
    foreach ($root in $roots) {
        if (-not (Test-Path $root)) { continue }
        $found = Get-ChildItem -Path $root -Filter hipcc.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) { return $found.FullName }
    }
    return $null
}

$existing = Find-Hipcc
if ($existing) {
    Write-Host "HIP SDK $Version already present: $existing"
    exit 0
}

New-Item -ItemType Directory -Force -Path $Cache | Out-Null
if (-not (Test-Path $Installer)) {
    Write-Host "Downloading $Url"
    Invoke-WebRequest -Uri $Url -OutFile $Installer
}
Write-Host "Installing HIP SDK $Version"
$proc = Start-Process -FilePath $Installer -ArgumentList @("-install", "-log", $Log) -NoNewWindow -Wait -PassThru
if (Test-Path $Log) { Get-Content $Log | Write-Host }
if ($proc.ExitCode -ne 0) {
    throw "HIP SDK installer exited $($proc.ExitCode)"
}
$installed = Find-Hipcc
if (-not $installed) {
    throw "hipcc.exe not found after the HIP SDK $Version install"
}
Write-Host "Installed $installed"
