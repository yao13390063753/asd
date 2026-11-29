#Requires -RunAsAdministrator
param([ValidateRange(1024,65535)][int]$Port = 8443, [switch]$Remove)
$ErrorActionPreference = 'Stop'
$phoneRuleName = "ASD-Phone-Camera-TCP-$Port"
if ($Remove) {
    Get-NetFirewallRule -Name $phoneRuleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    exit 0
}
if (Get-NetFirewallRule -Name $phoneRuleName -ErrorAction SilentlyContinue) {
    Set-NetFirewallRule -Name $phoneRuleName -Enabled True -Direction Inbound -Action Allow -Profile Private,Public -RemoteAddress LocalSubnet -Protocol TCP -LocalPort $Port | Out-Null
} else {
    New-NetFirewallRule -Name $phoneRuleName -DisplayName "ASD phone camera (LAN TCP $Port)" -Description 'Local ASD phone camera demo only. Same-subnet inbound TCP; no Internet-wide exception.' -Enabled True -Direction Inbound -Action Allow -Profile Private,Public -RemoteAddress LocalSubnet -Protocol TCP -LocalPort $Port | Out-Null
}
