
$script_path = ".\run.py"
$root_path = ".\dataset"
$train_epochs = 1
$batch_size = 16
$patience = 3

$datasets = @(
    @{ name="ETTm1"; data="ETTm1"; path="ETT-small/ETTm1.csv"; seq_len=96; pred_len=96 },
    @{ name="ETTm2"; data="ETTm2"; path="ETT-small/ETTm2.csv"; seq_len=96; pred_len=96 },
    @{ name="ETTh2"; data="ETTh2"; path="ETT-small/ETTh2.csv"; seq_len=96; pred_len=96 }
)

foreach ($ds in $datasets) {
    $model_id_baseline = "$($ds.name)_96_96_Baseline"
    Write-Host "Model ID Baseline: $model_id_baseline"
    Write-Host "Name: $($ds.name)"
}
