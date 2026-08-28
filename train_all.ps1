param(
    [string]$PythonPath = "D:\conda_envs\siglip-torch\python.exe",
    [string]$ConfigPath = ".\configs.json",
    [string]$LogRoot = ".\outputs\batch_logs",
    [switch]$ContinueOnError,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $PythonPath)) {
    throw "Python executable not found: $PythonPath"
}

if (-not (Test-Path -LiteralPath $ConfigPath)) {
    throw "Config file not found: $ConfigPath"
}

$runStamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = Join-Path $LogRoot $runStamp
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$tasks = @(
    @{ Category = "automation_equipment_parts"; Attribute = "main_ic" },
    @{ Category = "automation_equipment_parts"; Attribute = "backplane_slots" },
    @{ Category = "automation_equipment_parts"; Attribute = "lcd_screen" },
    @{ Category = "automation_equipment_parts"; Attribute = "power_components" },
    @{ Category = "automation_equipment_parts"; Attribute = "io_channel_array" },
    @{ Category = "automation_equipment_parts"; Attribute = "relay_array" },
    @{ Category = "automation_equipment_parts"; Attribute = "communication_ports" },
    @{ Category = "pipe_elbow"; Attribute = "bend_angle" },
    @{ Category = "pipe_elbow"; Attribute = "surface_color" },
    @{ Category = "pipe_elbow"; Attribute = "material_appearance" },
    @{ Category = "pipe_elbow"; Attribute = "connection_type" },
    @{ Category = "residual_current_device"; Attribute = "appearance_type" },
    @{ Category = "residual_current_device"; Attribute = "pole_configuration" },
    @{ Category = "safety_helmet"; Attribute = "reinforcement_ribs_visible" },
    @{ Category = "safety_helmet"; Attribute = "smart_module_visible" },
    @{ Category = "safety_helmet"; Attribute = "face_shield_visible" },
    @{ Category = "safety_helmet"; Attribute = "color" },
    @{ Category = "safety_helmet"; Attribute = "helmet_form" }
)
Write-Host "Batch log dir: $logDir"
Write-Host "Total tasks: $($tasks.Count)"

$summaryPath = Join-Path $logDir "summary.csv"
"category_name,attribute_name,status,exit_code,log_path" |
    Set-Content -LiteralPath $summaryPath -Encoding UTF8

foreach ($task in $tasks) {
    $category = $task.Category
    $attribute = $task.Attribute
    $logPath = Join-Path $logDir "$category`_$attribute.log"

    $args = @(
        "train.py",
        "--config", $ConfigPath,
        "--category_name", $category,
        "--attribute_name", $attribute
    )

    Write-Host ""
    Write-Host "==> Training category=$category attribute=$attribute"
    Write-Host "$PythonPath $($args -join ' ')"

    if ($DryRun) {
        "$category,$attribute,dry_run,0,$logPath" |
            Add-Content -LiteralPath $summaryPath -Encoding UTF8
        continue
    }

    & $PythonPath @args 2>&1 | Tee-Object -FilePath $logPath
    $exitCode = $LASTEXITCODE

    if ($exitCode -eq 0) {
        $status = "success"
    }
    else {
        $status = "failed"
    }

    "$category,$attribute,$status,$exitCode,$logPath" |
        Add-Content -LiteralPath $summaryPath -Encoding UTF8

    if ($exitCode -ne 0 -and -not $ContinueOnError) {
        throw "Training failed for category=$category attribute=$attribute. See log: $logPath"
    }
}

Write-Host ""
Write-Host "Batch training finished. Summary: $summaryPath"
