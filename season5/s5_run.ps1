#Requires -Version 5.1
<#
    s5_run.ps1  --  Season 5b one-shot runner (IDF-weighted pooling)

    用法（在仓库根目录）：
        .\s5_run.ps1                  # 冒烟 -> 全量 -> 五臂对比
        .\s5_run.ps1 -SkipSmoke       # 跳过冒烟，直接全量
        .\s5_run.ps1 -SmokeOnly       # 只跑冒烟（30 槽，约 30 秒）
        .\s5_run.ps1 -RerunS5a        # 附带用修好的 --match-cells 复跑 S5a

    注意
    ----
    * 需要先解压 s5_pack.zip 到仓库根目录（与 s4_*.py 并列）。
    * 每个步骤失败即整体退出，退出码 = python 的退出码。
    * exp04 在 [replication] 不过时会自己 return 1，所以无需额外解析。
    * exp02 的 --match-cells 现在是 hard-fail（字段缺失/恒定即抛），
      不会再出现 S5a 那种"日志照打、数字没变"的静默降级。
#>
[CmdletBinding()]
param(
    [string]$Python     = 'python',
    [string]$ModelDir   = 'F:\gemma4_E2B_it_textonly',
    [string]$Checkpoint = 'results_s4\stream_v2_kv_rerank\checkpoint_latest.pt',
    [string]$AddrCkpt   = 'results_s4\exp02_addr_aug_dense.pt',
    [string]$OutDir     = 'results_s5',
    [int]   $SmokeLimit = 30,
    [switch]$SkipSmoke,
    [switch]$SmokeOnly,
    [switch]$RerunS5a
)

# 不要用 'Stop'：PowerShell 5.1 里把原生程序 stderr 用 2>&1 重定向时，
# ErrorActionPreference='Stop' 会抛 NativeCommandError。改成靠 $LASTEXITCODE 判断。
$ErrorActionPreference = 'Continue'

function Fail([string]$msg) {
    Write-Host ""
    Write-Host "[FATAL] $msg" -ForegroundColor Red
    exit 2
}

# ---------------------------------------------------------------- preflight
$pyCmd = Get-Command $Python -ErrorAction SilentlyContinue
if (-not $pyCmd) { Fail ("找不到 Python 启动器 '{0}'。用 -Python py 或 -Python .\.venv\Scripts\python.exe 指定。" -f $Python) }

foreach ($f in @($Checkpoint, $AddrCkpt)) {
    if (-not (Test-Path $f)) { Fail ("缺少文件：$f") }
}
foreach ($f in @('s5_exp04_idf_pooling.py', 's5_exp02_compare_rekey.py')) {
    if (-not (Test-Path $f)) { Fail ("缺少脚本：$f（先把 s5_pack.zip 解压到仓库根目录）") }
}

$logDir = Join-Path $OutDir 'logs'
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# ---------------------------------------------------------------- helpers
function Invoke-Step {
    param(
        [string]  $Name,
        [string]  $Script,
        [string[]]$Argv,
        [string]  $Log
    )
    Write-Host ""
    Write-Host ("=" * 78) -ForegroundColor DarkGray
    Write-Host ("=== $Name") -ForegroundColor Cyan
    Write-Host ("    $Script " + ($Argv -join ' ')) -ForegroundColor DarkGray
    Write-Host ("=" * 78) -ForegroundColor DarkGray

    & $Python $Script @Argv 2>&1 | Tee-Object -FilePath $Log
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host ("[FAILED] {0}   exit={1}" -f $Name, $LASTEXITCODE) -ForegroundColor Red
        Write-Host ("         日志：$Log") -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

function Show-Key {
    param([string]$Log, [string[]]$Patterns)
    if (-not (Test-Path $Log)) { return }
    Write-Host ""
    Write-Host ("--- 关键行  {0} ---" -f (Split-Path $Log -Leaf)) -ForegroundColor Yellow
    foreach ($p in $Patterns) {
        Select-String -Path $Log -Pattern $p | ForEach-Object { Write-Host $_.Line }
    }
}

$rekeyCommon = @(
    '--checkpoint', $Checkpoint,
    '--addresser', 'learned',
    '--addresser-ckpt', $AddrCkpt,
    '--model-dir', $ModelDir
)

$compareCommon = @(
    '--addresser', 'learned',
    '--addresser-ckpt', $AddrCkpt,
    '--model-dir', $ModelDir,
    '--match-cells', 'type,age,attr',
    '--dump-per-query'
)

# ---------------------------------------------------------------- step 1
if (-not $SkipSmoke) {
    $log = Join-Path $logDir 'idf_smoke.log'
    Invoke-Step -Name ('step1 冒烟：{0} 槽 IDF 重键' -f $SmokeLimit) `
        -Script 's5_exp04_idf_pooling.py' `
        -Argv ($rekeyCommon + @('--limit', "$SmokeLimit", '--out', (Join-Path $OutDir 'idf_smoke.npz'))) `
        -Log  $log

    Show-Key -Log $log -Patterns @(
        '\[checkpoint\]', '\[idf\] corpus', '\[idf\] lowest-weight', '\[idf\] highest-weight',
        '\[replication\]', '\[consistency\]', '\[geometry\]', '\[idf mass\]'
    )

    Write-Host ""
    Write-Host "判读（三个都必须过，否则别往下跑）：" -ForegroundColor Yellow
    Write-Host "  1. [replication] cos(...) = 1.0000000x   -> 加权池化的前向路径忠实"
    Write-Host "  2. [consistency] median = 1.0000000      -> 句子恢复与写入路径一致"
    Write-Host "  3. [idf] lowest-weight 里能看到 新站/扩建 -> 机制方向正确（否则 --idf-source 选错）"

    if ($SmokeOnly) {
        Write-Host ""
        Write-Host "SmokeOnly：到此为止。确认无误后跑  .\s5_run.ps1 -SkipSmoke" -ForegroundColor Green
        exit 0
    }
}

# ---------------------------------------------------------------- step 2
$fullNpz = Join-Path $OutDir 'idf_1060.npz'
Invoke-Step -Name 'step2 全量：980 槽 IDF 重键（约 5-6 分钟）' `
    -Script 's5_exp04_idf_pooling.py' `
    -Argv ($rekeyCommon + @('--out', $fullNpz)) `
    -Log  (Join-Path $logDir 'idf_1060.log')

Show-Key -Log (Join-Path $logDir 'idf_1060.log') -Patterns @(
    '\[replication\]', '\[consistency\]', '\[geometry\]', '\[idf mass\]'
)

# ---------------------------------------------------------------- step 3
$cmpJson = Join-Path $OutDir 'compare_idf.json'
Invoke-Step -Name 'step3 五臂对比 + IDF 门槛（约 5-6 分钟）' `
    -Script 's5_exp02_compare_rekey.py' `
    -Argv (@('--rekey', $fullNpz, '--prereg', 'idf') + $compareCommon + @('--out', $cmpJson)) `
    -Log  (Join-Path $logDir 'compare_idf.log')

Show-Key -Log (Join-Path $logDir 'compare_idf.log') -Patterns @(
    '=== R@1 / R@5 / R@10', '^arm', '^base', '^vm\s', '^idf\s', '^vmidf', '^idfrand',
    '=== suffix groups', '=== updated facts', '=== PREREGISTERED GATES', '\[(PASS|FAIL|N/A )\]', 'VERDICT'
)

# ---------------------------------------------------------------- step 4 (optional)
if ($RerunS5a) {
    $s5aNpz = Join-Path $OutDir 'rekey_1060.npz'
    if (Test-Path $s5aNpz) {
        Invoke-Step -Name 'step4(可选) 用修好的 --match-cells 复跑 S5a 四臂' `
            -Script 's5_exp02_compare_rekey.py' `
            -Argv (@('--rekey', $s5aNpz, '--prereg', 'h1') + $compareCommon +
                   @('--out', (Join-Path $OutDir 'compare_1060_attrmatch.json'))) `
            -Log  (Join-Path $logDir 'compare_s5a_attrmatch.log')
        Show-Key -Log (Join-Path $logDir 'compare_s5a_attrmatch.log') -Patterns @(
            '\[match\]', '=== updated facts', '=== PREREGISTERED GATES', 'VERDICT'
        )
    } else {
        Write-Host ""
        Write-Host "[skip] 找不到 $s5aNpz（S5a 的重键产物），跳过 -RerunS5a" -ForegroundColor Yellow
    }
}

# ---------------------------------------------------------------- summary
Write-Host ""
Write-Host ("=" * 78) -ForegroundColor Green
Write-Host "全部完成。请回贴以下四项：" -ForegroundColor Green
Write-Host "  1. idf_1060.log 的 [replication] / [idf mass] / [geometry] 段"
Write-Host "  2. compare_idf.log 的 === suffix groups (S5b target) === 两张表"
Write-Host "  3. compare_idf.log 的 === PREREGISTERED GATES (idf) === 与 VERDICT"
Write-Host "  4. compare_idf.json 里的 gates / stats_overall"
Write-Host ""
Write-Host "产物：" -ForegroundColor Green
Get-ChildItem -Path $OutDir -File | Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
Write-Host ""
