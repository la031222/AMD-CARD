# Check if Python is available
try {
    $pyVersion = python --version 2>&1
    Write-Host "Python Check: OK ($pyVersion)" -ForegroundColor Green
} catch {
    Write-Error "Python not found! Please activate your conda environment."
    exit 1
}

# Check directory structure
$requiredDirs = @("checkpoints", "test_results", "vis_outputs", "dataset")
foreach ($dir in $requiredDirs) {
    if (-not (Test-Path $dir)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        Write-Host "Directory Created: $dir" -ForegroundColor Yellow
    } else {
        Write-Host "Directory Check: $dir exists" -ForegroundColor Green
    }
}

# Check critical data
if (-not (Test-Path "dataset/ETT-small/ETTh1.csv")) {
    Write-Warning "Data Missing: dataset/ETT-small/ETTh1.csv not found."
} else {
    Write-Host "Data Check: ETTh1.csv found" -ForegroundColor Green
}

Write-Host "`nEnvironment Ready for AMD-CARD Experiments!" -ForegroundColor Cyan
