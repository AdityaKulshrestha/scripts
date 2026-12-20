
# ==========================================
# Intel DL Streamer - Car Instance Segmentation
# Model     : YOLO11s-seg
# Precision : FP16
# Runtime   : OpenVINO
# Device    : Intel GPU
# Python    : uv
# ==========================================

$ErrorActionPreference = "Stop"

# 1. Configuration
$DEMO = "D:\dlstreamer_demo"
$MODELS = "$DEMO\models"
$VIDEOS = "$DEMO\videos"
$TOOLS = "$DEMO\tools"

$DLSTREAMER_DIR = "$env:ProgramFiles\Intel\dlstreamer"

$MODEL_DIR = "$MODELS\public\yolo11s-seg\FP16"
$MODEL_XML = "$MODEL_DIR\yolo11s-seg.xml"
$VIDEO = "$VIDEOS\bridge.mp4"

Write-Host "[1/9] Creating project directories..."

New-Item -ItemType Directory -Force -Path @(
    $MODEL_DIR, $VIDEOS, $TOOLS
) | Out-Null

# 2. Activate DL Streamer
Write-Host "[2/9] Activating DL Streamer..."

if (!(Test-Path $DLSTREAMER_DIR)) {
    throw "DL Streamer installation not found: $DLSTREAMER_DIR"
}

$env:DLSTREAMER_DIR = $DLSTREAMER_DIR

$SETUP = "$DLSTREAMER_DIR\scripts\setup_dls_env.ps1"

if (Test-Path $SETUP) {
    . $SETUP
} else {
    throw "DL Streamer environment setup script not found."
}

# 3. Install uv if missing
Write-Host "[3/9] Checking uv..."

if (!(Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv..."
    winget install --id astral-sh.uv -e
    throw "Restart PowerShell and run this script again after installing uv."
}

uv --version

# 4. Create Python environment using uv
Write-Host "[4/9] Creating Python environment..."

uv python install 3.12

if (!(Test-Path "$DEMO\.venv\Scripts\python.exe")) {
    uv venv --python 3.12 "$DEMO\.venv"
}

$PYTHON = "$DEMO\.venv\Scripts\python.exe"

# 5. Download conversion scripts
Write-Host "[5/9] Downloading YOLO conversion scripts..."

$BASE_URL = "https://raw.githubusercontent.com/open-edge-platform/dlstreamer/main/scripts/download_models"

Invoke-WebRequest `
    "$BASE_URL/download_ultralytics_models.py" `
    -OutFile "$TOOLS\download_ultralytics_models.py"

Invoke-WebRequest `
    "$BASE_URL/requirements_download_ultralytics_models.txt" `
    -OutFile "$TOOLS\requirements_download_ultralytics_models.txt"

# Install dependencies using uv
uv pip install --python $PYTHON `
    -r "$TOOLS\requirements_download_ultralytics_models.txt"

# 6. Download and convert YOLO11s-seg
Write-Host "[6/9] Downloading YOLO11s-seg FP16 model..."

uv run --python $PYTHON `
    "$TOOLS\download_ultralytics_models.py" `
    --model yolo11s-seg.pt@v8.4.0 `
    --outdir "$MODEL_DIR" `
    --half

# 7. Download sample video
Write-Host "[7/9] Downloading traffic video..."

if (!(Test-Path $VIDEO)) {
    Invoke-WebRequest `
        -Uri "https://www.pexels.com/download/video/34129177/?w=1920&h=1080" `
        -OutFile $VIDEO
}

# 8. Verify files and plugins
Write-Host "[8/9] Verifying model, video and plugins..."

if (!(Test-Path $MODEL_XML)) {
    throw "Model XML missing."
}

if (!(Test-Path "$MODEL_DIR\yolo11s-seg.bin")) {
    throw "Model BIN missing."
}

if (!(Test-Path $VIDEO)) {
    throw "Input video missing."
}

foreach ($element in @("gvadetect", "gvawatermark", "gvafpscounter")) {
    gst-inspect-1.0 $element | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "GStreamer element unavailable: $element"
    }
}

# 9. Run GPU segmentation
Write-Host "[9/9] Running YOLO11s-seg on Intel GPU..."

gst-launch-1.0 -e `
    filesrc location="$VIDEO" ! `
    decodebin3 ! `
    gvadetect model="$MODEL_XML" device=GPU ! `
    queue ! `
    gvawatermark ! `
    gvafpscounter ! `
    videoconvert ! `
    d3d11videosink sync=false

if ($LASTEXITCODE -ne 0) {
    throw "Segmentation pipeline failed."
}

Write-Host "Car segmentation completed!" -ForegroundColor Green
