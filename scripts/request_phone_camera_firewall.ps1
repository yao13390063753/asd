$ErrorActionPreference = 'Stop'
$phoneScript = Join-Path $PSScriptRoot 'allow_phone_camera.ps1'
try {
    # Execution policy applies only to this child process; no machine setting changes.
    $phoneArguments = '-NoProfile -ExecutionPolicy Bypass -File "' + $phoneScript + '"'
    $phoneProcess = Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -ArgumentList $phoneArguments -Wait -PassThru
    exit $phoneProcess.ExitCode
} catch {
    Write-Error $_
    exit 1
}
