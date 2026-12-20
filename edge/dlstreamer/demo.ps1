
# ==========================================================
# Intel DL Streamer - Car Instance Segmentation
# Model     : YOLO11s-seg
# Precision : FP16
# Runtime   : OpenVINO
# Device    : Intel GPU
# Python    : uv
# Platform  : Windows
# ==========================================================

$ErrorActionPreference = "Stop"

# 1. Dynamic configuration
$DEMO = Join-Path $HOME "dlstreamer_demo"

$MODELS = Join-Path $DEMO "models"
$VIDEOS = Join-Path $DEMO "videos"
$TOOLS  = Join-Path $DEMO "tools"

$MODEL_DIR = Join-Path $MODELS "public\yolo11s-seg\FP16"
$MODEL_XML = Join-Path $MODEL_DIR "yolo11s-seg.xml"
$VIDEO = Join-Path $VIDEOS "bridge.mp4"

Write-Host "`n[1/9] Creating project directories..." -ForegroundColor Cyan

New-Item -ItemType Directory -Force -Path @(
    $MODEL_DIR,
    $VIDEOS,
    $TOOLS
) | Out-Null

# 2. Detect DL Streamer installation
Write-Host "`n[2/9] Detecting DL Streamer..." -ForegroundColor Cyan

$DLSTREAMER_DIR = $env:DLSTREAMER_DIR

if (!$DLSTREAMER_DIR -or !(Test-Path $DLSTREAMER_DIR)) {
    $candidates = @(
        (Join-Path $env:ProgramFiles "Intel\dlstreamer"),
        (Join-Path $env:LOCALAPPDATA "Programs\Intel\dlstreamer")
    )

    $DLSTREAMER_DIR = $candidates |
        Where-Object { Test-Path $_ } |
        Select-Object -First 1
}

if (!$DLSTREAMER_DIR) {
    throw "DL Streamer installation not found. Set DLSTREAMER_DIR."
}

$env:DLSTREAMER_DIR = $DLSTREAMER_DIR

Write-Host "DL Streamer: $DLSTREAMER_DIR"

# 3. Initialize DL Streamer environment
Write-Host "`n[3/9] Activating DL Streamer..." -ForegroundColor Cyan

$SETUP = Join-Path $DLSTREAMER_DIR "scripts\setup_dls_env.ps1"

if (!(Test-Path $SETUP)) {
    throw "DL Streamer setup script not found: $SETUP"
}

. $SETUP

# 4. Check uv
Write-Host "`n[4/9] Checking uv..." -ForegroundColor Cyan

if (!(Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."

    winget install --id astral-sh.uv -e `
        --accept-package-agreements `
        --accept-source-agreements

    throw "uv installed. Restart PowerShell and rerun this script."
}

uv --version

# 5. Prepare Python environment
Write-Host "`n[5/9] Preparing Python environment..." -ForegroundColor Cyan

uv python install 3.12

$VENV = Join-Path $DEMO ".venv"
$PYTHON = Join-Path $VENV "Scripts\python.exe"

if (!(Test-Path $PYTHON)) {
    uv venv --python 3.12 $VENV
}

# 6. Download model conversion scripts
Write-Host "`n[6/9] Preparing model conversion tools..." -ForegroundColor Cyan

$BASE_URL = "https://raw.githubusercontent.com/open-edge-platform/dlstreamer/main/scripts/download_models"

$DL_SCRIPT = Join-Path $TOOLS "download_ultralytics_models.py"
$REQ_FILE = Join-Path $TOOLS "requirements_download_ultralytics_models.txt"

Invoke-WebRequest `
    "$BASE_URL/download_ultralytics_models.py" `
    -OutFile $DL_SCRIPT

Invoke-WebRequest `
    "$BASE_URL/requirements_download_ultralytics_models.txt" `
    -OutFile $REQ_FILE

uv pip install --python $PYTHON -r $REQ_FILE

# 7. Download and convert YOLO11s-seg
Write-Host "`n[7/9] Downloading YOLO11s-seg FP16..." -ForegroundColor Cyan

if (!(Test-Path $MODEL_XML)) {
    uv run --python $PYTHON $DL_SCRIPT `
        --model yolo11s-seg.pt@v8.4.0 `
        --outdir $MODEL_DIR `
        --half
} else {
    Write-Host "Model already exists. Skipping conversion."
}

if (!(Test-Path $MODEL_XML)) {
    throw "Model conversion failed: XML not found."
}

if (!(Test-Path (Join-Path $MODEL_DIR "yolo11s-seg.bin"))) {
    throw "OpenVINO BIN file missing."
}

# 8. Download video and verify plugins
Write-Host "`n[8/9] Preparing input video and GStreamer..." -ForegroundColor Cyan

if (!(Test-Path $VIDEO)) {
    Invoke-WebRequest `
        -Uri "https://www.pexels.com/download/video/34129177/?w=1920&h=1080" `
        -OutFile $VIDEO
}

if (!(Get-Command gst-launch-1.0 -ErrorAction SilentlyContinue)) {
    throw "GStreamer executable not found in PATH."
}

foreach ($element in @("gvadetect", "gvawatermark", "gvafpscounter")) {
    gst-inspect-1.0 $element | Out-Null

    if ($LASTEXITCODE -ne 0) {
        throw "Required GStreamer element unavailable: $element"
    }
}

# 9. Run GPU segmentation
Write-Host "`n[9/9] Running car segmentation on Intel GPU..." -ForegroundColor Green

gst-launch-1.0 -e `
    filesrc location="$VIDEO" ! `
    decodebin3 ! `
    gvadetect model="$MODEL_XML" device=GPU ! `
    queue ! `
    gvawatermark ! `
    gvafpscounter ! `
    videoconvert ! `
    autovideosink sync=false

if ($LASTEXITCODE -ne 0) {
    throw "Car segmentation pipeline failed."
}

Write-Host "`nCar segmentation completed successfully!" -ForegroundColor Green
