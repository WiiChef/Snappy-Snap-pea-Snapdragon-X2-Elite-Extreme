# Raise (or restore) how much system RAM the GPU may use on Windows.
# Sets Microsoft's DxgKrnl override under HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager:
#   SystemPartitionCommitLimitPercentage     (minimum % of RAM accelerators may use)
#   SystemPartitionCommitLimitPercentageMax  (maximum % of RAM accelerators may use)
# Docs: https://learn.microsoft.com/windows-hardware/drivers/display/dxgkrnl-configuration
# Needs an elevated PowerShell and a reboot. Check the result with: dxdiag /t dx.txt  (look for "Shared Memory").
#
#   .\set-gpu-memory-limit.ps1 -Percent 80     # set to 80% of RAM
#   .\set-gpu-memory-limit.ps1 -Restore        # delete the override (Windows default, ~66% on a 48 GB X2 Elite)
param(
    [ValidateRange(50, 90)][int]$Percent = 80,
    [switch]$Restore,
    [switch]$Reboot
)
$ErrorActionPreference = 'Stop'
$key = 'HKLM:\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager'

if ($Restore) {
    if (Test-Path $key) {
        Remove-ItemProperty $key -Name SystemPartitionCommitLimitPercentage, SystemPartitionCommitLimitPercentageMax -ErrorAction SilentlyContinue
        if (-not (Get-Item $key).Property) { Remove-Item $key }
    }
    Write-Host 'GPU memory override removed. Reboot to apply.'
} else {
    New-Item -Path $key -Force | Out-Null
    New-ItemProperty $key -Name SystemPartitionCommitLimitPercentage -PropertyType DWord -Value $Percent -Force | Out-Null
    New-ItemProperty $key -Name SystemPartitionCommitLimitPercentageMax -PropertyType DWord -Value $Percent -Force | Out-Null
    $ramGB = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
    Write-Host ("GPU memory limit set to {0}% (~{1:N1} GB of {2:N1} GB RAM). Reboot to apply." -f $Percent, ($ramGB * $Percent / 100), $ramGB)
}
if ($Reboot) { shutdown /r /t 15 /c 'Applying GPU memory limit change' }
