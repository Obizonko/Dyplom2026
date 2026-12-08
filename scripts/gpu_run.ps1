# Етапи для комп'ютера з NVIDIA GPU (преєстрація 1.1). Інструкція: plan/GPU_ETAPY.md
# Запуск з кореня репозиторію (PowerShell):
#   powershell -ExecutionPolicy Bypass -File scripts\gpu_run.ps1 -Stage check
#   powershell -ExecutionPolicy Bypass -File scripts\gpu_run.ps1 -Stage s08
#   powershell -ExecutionPolicy Bypass -File scripts\gpu_run.ps1 -Stage s09
#   powershell -ExecutionPolicy Bypass -File scripts\gpu_run.ps1 -Stage xlmr
#   powershell -ExecutionPolicy Bypass -File scripts\gpu_run.ps1 -Stage all
# Кожен етап можна переривати і запускати знову: готові одиниці (results/.../units/*.json) пропускаються.
param(
    [ValidateSet("check", "s08", "s09", "xlmr", "all")] [string]$Stage = "check",
    [int]$Seeds = 5,
    [int]$SeedsOther = 3,    # преєстрація 11.3: R-GCN і HGT по 3 seed
    [int]$SeedsAbl = 3,      # преєстрація 11.6: абляції S8 (nofwd, nocopub, notext) і S9 по 3 seed
    [int]$XlmrSeeds = 3,
    [int]$XlmrPerm = 5,      # преєстрація 11.2: 5 перестановок замість 20
    [int]$XlmrP2Seeds = 1,   # преєстрація 11.2: P2 з одним seed
    [int]$GnnBatch = 512,    # преєстрація 11.2: партія GNN 512 (на 6 ГБ VRAM)
    [int]$BatchSize = 16,
    [switch]$Unfreeze  # XLM-R: навчати й словникові ембединги (лише якщо GPU має від 12 ГБ; на 6 ГБ не вміщається)
)
$ErrorActionPreference = "Stop"
$py = ".venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
New-Item -ItemType Directory -Force logs | Out-Null

function Run-Step([string]$name, [string[]]$pyArgs, [string]$log, [int]$retries = 0) {
    Write-Host "[$(Get-Date -Format HH:mm:ss)] $name -> $log"
    # Перенаправлення через cmd: у Windows PowerShell 5.1 `*>` пише UTF-16, а будь-який рядок у stderr (наприклад UserWarning від torch)
    # разом з $ErrorActionPreference = "Stop" обривав скрипт. Тут stdout і stderr йдуть у UTF-8 файл як є.
    $cmdline = "$py -I " + ($pyArgs -join " ") + " > $log 2>&1"  # шляхи відносні, без пробілів
    for ($try = 0; $try -le $retries; $try++) {
        if ($try -gt 0) {
            # Нестача оперативної пам'яті на ноутбуці інколи валить CUDA посеред прогону; готові одиниці пропускаються, тож повтор безпечний.
            Write-Host "[$(Get-Date -Format HH:mm:ss)] повтор $try з $retries після помилки, пауза 30 с"
            Copy-Item $log ($log -replace "\.log$", ".fail$try.log") -Force
            Start-Sleep -Seconds 30
        }
        & cmd.exe /c $cmdline
        if ($LASTEXITCODE -eq 0) { return }
    }
    throw "$name завершився з кодом $LASTEXITCODE, див. $log"
}

if ($Stage -in @("check", "all")) {
    & $py -c "import torch; assert torch.cuda.is_available(), 'CUDA недоступна: поставте torch зі збіркою cu128'; print('GPU:', torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/2**30,1), 'ГБ')"
    if ($LASTEXITCODE -ne 0) { throw "немає CUDA" }
    & $py -c "import pyg_lib, torch_geometric; print('PyG', torch_geometric.__version__, 'pyg-lib', pyg_lib.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "немає pyg-lib: див. plan/GPU_ETAPY.md, крок 3" }
    foreach ($f in @("data\raw\telegram_messages.parquet", "data\interim\embeddings\bge_m3_fp16.npy", "data\raw\extracted\parquet_set\forward_edges.parquet",
                     "data\interim\features\copub_pairs.parquet", "data_small\corpus_channel_counts.csv")) {
        if (-not (Test-Path $f)) { throw "немає файлу ${f}: розпакуйте архів даних (plan/GPU_ETAPY.md, крок 2)" }
    }
    Run-Step "v11_prepare (ваги пулу; пари копій рахуються, якщо їх немає)" @("scripts\v11_prepare.py") "logs\gpu_v11_prepare.log"
    Run-Step "S8 sanity: перенавчання на 32 прикладах (GraphSAGE)" @("scripts\s08_run.py", "--sanity", "--arch", "sage") "logs\gpu_s08_sanity_sage.log"
    Run-Step "S8 sanity (R-GCN)" @("scripts\s08_run.py", "--sanity", "--arch", "rgcn") "logs\gpu_s08_sanity_rgcn.log"
    Run-Step "S8 sanity (HGT)" @("scripts\s08_run.py", "--sanity", "--arch", "hgt") "logs\gpu_s08_sanity_hgt.log"
    Run-Step "XLM-R самоперевірка (крихітна модель)" @("scripts\s06_train.py", "--selftest") "logs\gpu_xlmr_selftest.log"
    Write-Host "Перевірку пройдено."
}

if ($Stage -in @("s08", "all")) {
    # Пріоритет 1. GNN за v1.1 з абляціями для H2; скорочення за преєстрацією 11.6.
    # Крок 1: повна модель, 20 перестановок і H2 (nosem, sem975, sem990) по $Seeds seed. Готові одиниці пропускаються.
    Run-Step "S8 v1.1: GraphSAGE (повна модель, H2), P1, $Seeds seed, 20 перестановок" @("scripts\s08_run.py", "--v11", "--variants", "sage_full,sage_nosem,sage_sem975,sage_sem990", "--protocols", "P1",
        "--seeds", "$Seeds", "--n-perm", "20", "--batch-size", "$GnnBatch", "--out", "results\v11\08_gnn") "logs\v11_s08.log" 5
    # Крок 2 (11.6 п. 1б): абляції без форвардів, без co_publication, без тексту по $SeedsAbl seed
    Run-Step "S8 v1.1: абляції GraphSAGE, P1, $SeedsAbl seed" @("scripts\s08_run.py", "--v11", "--variants", "sage_nofwd,sage_nocopub,sage_notext", "--protocols", "P1",
        "--seeds", "$SeedsAbl", "--batch-size", "$GnnBatch", "--out", "results\v11\08_gnn") "logs\v11_s08_abl.log" 5
    # Крок 3: R-GCN і HGT лише повні моделі (11.6 п. 1а), 3 seed за 11.3
    Run-Step "S8 v1.1: R-GCN і HGT, P1, $SeedsOther seed" @("scripts\s08_run.py", "--v11", "--variants", "rgcn_full,hgt_full", "--protocols", "P1",
        "--seeds", "$SeedsOther", "--batch-size", "$GnnBatch", "--out", "results\v11\08_gnn") "logs\v11_s08_other.log" 5
}

if ($Stage -in @("s09", "all")) {
    # S9: гейтований гібрид (11.3), абляції по $SeedsAbl seed (11.6 п. 2). Архітектура GNN-гілки вибирається за валідацією S8 (--arch auto).
    if (-not (Test-Path "logs\gpu_s09_sanity.log")) { Run-Step "S9 sanity: перенавчання на 32 прикладах" @("scripts\s09_run.py", "--sanity", "--arch", "sage") "logs\gpu_s09_sanity.log" }
    Run-Step "S9: gate_full, concat_full, stack_full, 5 seed, 5 перестановок" @("scripts\s09_run.py", "--v11", "--variants", "gate_full,concat_full,stack_full",
        "--seeds", "$Seeds", "--n-perm", "5", "--batch-size", "$GnnBatch", "--out", "results\v11\09_fusion") "logs\v11_s09.log" 5
    Run-Step "S9: gate_nosem (розвідувальний H2), $SeedsAbl seed; абляції nofwd, nocopub, notext скасовано (11.8)" @("scripts\s09_run.py", "--v11", "--variants", "gate_nosem",
        "--seeds", "$SeedsAbl", "--batch-size", "$GnnBatch", "--out", "results\v11\09_fusion") "logs\v11_s09_abl.log" 5
}

if ($Stage -in @("xlmr", "all")) {
    # Пріоритет 2. XLM-R base за v1.1 (ваги пулу у втраті), 3 епохи; бюджет за преєстрацією 11.2: P1 3 seed, P2 1 seed, XlmrPerm перестановок по 1 епосі.
    # TF-IDF і bge-m3 у тій самій папці вже пораховані й будуть пропущені.
    $common = @("scripts\s06_train.py", "--raw-dir", "data\raw", "--splits-dir", "splits", "--emb-dir", "data\interim\embeddings",
        "--out", "results\v11\06_text", "--models", "xlmr", "--epochs", "3", "--batch-size", "$BatchSize", "--v11", "--n-perm", "20")
    if ($Unfreeze) { $common += "--unfreeze-embeddings" }
    # P1: основні seed і перестановки; потім P2 (без перестановок, вони лише для P1)
    Run-Step "S6 v1.1: XLM-R, P1" ($common + @("--protocols", "P1", "--xlmr-protocols", "P1", "--seeds", "$XlmrSeeds", "--xlmr-perm", "$XlmrPerm")) "logs\v11_xlmr.log" 8
    Run-Step "S6 v1.1: XLM-R, P2" ($common + @("--protocols", "P2", "--xlmr-protocols", "P2", "--seeds", "$XlmrP2Seeds")) "logs\v11_xlmr_p2.log" 8
}
Write-Host "Готово. Прогрес: python -I scripts\progress_page.py, далі відкрийте reports\progress.html"
