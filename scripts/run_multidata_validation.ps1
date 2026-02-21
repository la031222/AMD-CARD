# Windows PowerShell Script to run multi-dataset validation for AMD-CARD

$root_path = "./dataset/"
$script_path = "run.py"

# Define datasets and their configs
$datasets = @(
    @{ name="ETTm1"; data="ETTm1"; path="ETT-small/ETTm1.csv"; seq_len=96; pred_len=96 },
    @{ name="ETTm2"; data="ETTm2"; path="ETT-small/ETTm2.csv"; seq_len=96; pred_len=96 },
    @{ name="ETTh2"; data="ETTh2"; path="ETT-small/ETTh2.csv"; seq_len=96; pred_len=96 }
    # Add Weather, Traffic, Electricity if available
)

# Common params
$train_epochs = 10
$batch_size = 32
$patience = 3

foreach ($ds in $datasets) {
    Write-Host "========================================================"
    Write-Host "Running Validation on Dataset: $($ds.name)"
    Write-Host "========================================================"

    # 1. Run Baseline (Original CARD)
    Write-Host "  -> Running Baseline (CARD)..."
    $model_id_baseline = "$($ds.name)_96_96_Baseline"
    python -u $script_path --task_name long_term_forecast --is_training 1 `
        --root_path $root_path --data_path $($ds.path) `
        --model_id $model_id_baseline `
        --model CARD --data $($ds.data) --features M `
        --seq_len $($ds.seq_len) --label_len 48 --pred_len $($ds.pred_len) `
        --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 `
        --des 'Exp_Baseline' `
        --itr 1 --train_epochs $train_epochs --batch_size $batch_size --patience $patience `
        --num_workers 0

    # 2. Run AMD-CARD (With MD-CARD and CMR)
    Write-Host "  -> Running AMD-CARD (Ours)..."
    $model_id_amd = "$($ds.name)_96_96_AMD_CARD"
    python -u $script_path --task_name long_term_forecast --is_training 1 `
        --root_path $root_path --data_path $($ds.path) `
        --model_id $model_id_amd `
        --model CARD --data $($ds.data) --features M `
        --seq_len $($ds.seq_len) --label_len 48 --pred_len $($ds.pred_len) `
        --e_layers 2 --d_layers 1 --factor 3 --enc_in 7 --dec_in 7 --c_out 7 `
        --des 'Exp_AMD_CARD' `
        --itr 1 --train_epochs $train_epochs --batch_size $batch_size --patience $patience `
        --num_workers 0 `
        --use_md_card --use_cas
}
