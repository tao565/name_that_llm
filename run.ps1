param([ValidateSet('train','demo','download','prepare','select')][string]$Action='demo', [ValidateSet('cpu','cuda','svm')][string]$Backend='cuda')
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
switch ($Action) {
    'train' {
        if ((Test-Path 'data/train.csv') -or (Test-Path 'data/train.parquet')) {
            & $projectPython train.py --backend $Backend
        } else {
            if (!(Test-Path 'data/public_train/train.csv')) {
                & $projectPython prepare_public_data.py
                if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            }
            & $projectPython train.py --backend $Backend --data-dir data/public_train --output-dir "outputs/public_$Backend"
            if ($LASTEXITCODE -eq 0) { & $projectPython select_model.py }
        }
    }
    'demo' { & $projectPython app.py --port 7862 }
    'download' { & $projectPython download_data.py }
    'prepare' { & $projectPython prepare_public_data.py }
    'select' { & $projectPython select_model.py }
}
exit $LASTEXITCODE
