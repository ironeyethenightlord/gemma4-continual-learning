# Run S7 P0 schema audit (the step-0 script must sit next to this file,
# in the lab root that contains season4\data\).
#   powershell -ExecutionPolicy Bypass -File .\run_s7_p0.ps1

$LabRoot = $PSScriptRoot
if (-not $LabRoot) { $LabRoot = (Get-Location).Path }
Set-Location $LabRoot

Write-Host "== Step 1: discover only (counts nothing) ==" -ForegroundColor Cyan
python .\s7_exp00_schema_audit.py
Write-Host "`n== Step 2: accept fields:entity,attr,value ==" -ForegroundColor Cyan
python .\s7_exp00_schema_audit.py --accept fields:entity,attr,value
Write-Host "`nExitCode=$LASTEXITCODE  (0 = P0_PASS, 3 = P0_SUSPECT / P0_FAIL)" -ForegroundColor Yellow
Write-Host "wrote: results_s7\s7_schema_audit.json"
