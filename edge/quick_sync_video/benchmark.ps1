<#
=============================================================================
 bench_codec_windows.ps1  -  Video codec speed baseline: CPU vs GPU (Windows)
=============================================================================
 WHAT IT DOES
   Measures how many frames per second (fps) each video codec runs at, for
     * ENCODE: H.264, HEVC, AV1, VP9   (only what your machine supports)
     * DECODE: H.264, HEVC, AV1, VP9
   on every back-end it can find:
     * CPU           (libx264, libx265, libsvtav1, libvpx-vp9 / software decode)
     * NVIDIA GPU    (NVENC / NVDEC via CUDA)
     * Intel GPU     (Quick Sync, "QSV")
     * AMD GPU       (AMF)
     * Any GPU       (Direct3D 11 Video Acceleration, D3D11VA - decode only)

 HOW IT WORKS (so the numbers can be trusted)
   1. The source video is decoded ONCE into a raw file in %TEMP%. Encoders then
      read raw frames, so the source decoder does not pollute encode numbers.
      The file is read once up-front so Windows keeps it in its file cache.
   2. Output goes to ffmpeg's "null" muxer: nothing is written to disk.
   3. WARM STATE. Every configuration goes through three phases:
        a) COLD run   - first ever run: loads drivers, wakes the GPU, ramps
                        clocks. Reported separately as "COLD_FPS", never used
                        in the headline number. Also calibrates run length.
        b) WARM-UP    - extra runs that are thrown away.
        c) MEASURED   - several runs; we report the MEDIAN (robust to
                        outliers) plus min / max / spread to show noise.
   4. Very short runs would be dominated by process start-up (~0.3 s for a GPU
      encoder). After the cold run the script loops the clip so each measured
      run lasts about -TargetSecs seconds, making start-up cost negligible.
   5. Same target bitrate for every encoder; each uses a "balanced"
      medium-speed preset. Compare speeds at comparable presets, not at the
      "fastest possible" setting - speed and quality always trade off.
   6. A configuration that cannot run on this PC (no such GPU, codec not
      supported by the GPU, encoder not in your ffmpeg build) is detected by a
      5-frame probe and simply skipped - never reported as a fake number.

 REQUIREMENTS
   Windows 10/11, PowerShell 5.1 or 7+, and a full ffmpeg build in PATH (or pass
   -Ffmpeg C:\path\ffmpeg.exe). The "full" builds from gyan.dev or BtbN include
   NVENC, QSV, AMF, libx264/265, SVT-AV1 and libvpx.
   Up-to-date GPU drivers are required for NVENC / QSV / AMF.

 USAGE  (run from a normal PowerShell window)
   .\bench_codec_windows.ps1
   .\bench_codec_windows.ps1 -InputFile C:\clips\my_clip.mp4      # real footage (recommended)
   .\bench_codec_windows.ps1 -Test encode -Resolution 3840x2160 -Frames 150
   If scripts are blocked:  powershell -ExecutionPolicy Bypass -File .\bench_codec_windows.ps1

 TIPS FOR CLEAN NUMBERS
   * Plug in the power cable and select the "Best performance" power mode.
   * Close games, browsers, screen recorders - anything touching the GPU.
   * Run it twice; keep the second run.
=============================================================================
#>
[CmdletBinding()]
param(
    [string]$InputFile  = "",            # optional real video; empty = synthetic pattern
    [string]$Resolution = "1920x1080",   # benchmark resolution (source is scaled to this)
    [int]   $Fps        = 30,            # frame rate label of the clip
    [int]   $Frames     = 300,           # frames in the base clip (10 s at 30 fps)
    [string]$Bitrate    = "8M",          # target bitrate used by every encoder
    [int]   $Warmup     = 1,             # discarded warm-up runs (after the cold run)
    [int]   $Runs       = 5,             # measured runs (median is reported)
    [double]$TargetSecs = 5,             # desired length of each warm/measured run
    [int]   $Cooldown   = 2,             # seconds to rest between configurations
    [ValidateSet('encode','decode','both')][string]$Test = 'both',
    [string]$OutDir     = ".\results",   # where CSV + log go
    [string]$Ffmpeg     = "ffmpeg"       # ffmpeg executable (name or full path)
)

Set-StrictMode -Version 2.0
$ErrorActionPreference = 'Stop'
# Force "." as decimal separator so CSV/console output is identical on every locale.
[System.Threading.Thread]::CurrentThread.CurrentCulture = [System.Globalization.CultureInfo]::InvariantCulture

$MaxLoops = 200                          # safety cap for the loop auto-scaling

# ------------------------------ 1. PRE-FLIGHT --------------------------------
function Fail($msg) { Write-Host "ERROR: $msg" -ForegroundColor Red; exit 1 }

$cmd = Get-Command $Ffmpeg -ErrorAction SilentlyContinue
if (-not $cmd) { Fail "ffmpeg not found. Install a full build and add it to PATH, or use -Ffmpeg <path>." }
$FfmpegExe = $cmd.Source
if ($Resolution -notmatch '^\d+x\d+$') { Fail "Resolution must look like 1920x1080" }
if ($InputFile -and -not (Test-Path $InputFile)) { Fail "Input file not found: $InputFile" }

$W, $H = $Resolution -split 'x' | ForEach-Object { [int]$_ }
$FrameBytes = [int64]($W * $H * 3 / 2)   # bytes per raw 4:2:0 8-bit frame (yuv420p and nv12)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$RunId  = Get-Date -Format 'yyyyMMdd_HHmmss'
$Csv    = Join-Path $OutDir "codec_bench_windows_$RunId.csv"
$Log    = Join-Path $OutDir "codec_bench_windows_$RunId.log"
try { Start-Transcript -Path $Log | Out-Null } catch { }   # everything printed is also saved

$Work   = Join-Path $env:TEMP "codecbench_$RunId"
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$Src420  = Join-Path $Work "src_yuv420p.raw"
$SrcNv12 = Join-Path $Work "src_nv12.raw"

# ------------------------------ 2. FFMPEG RUNNER -----------------------------
# Quote an argument list the way Windows expects (needed for Windows PowerShell 5.1).
function ConvertTo-ArgString([string[]]$Items) {
    ($Items | ForEach-Object {
        if ($_ -eq '' -or $_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
    }) -join ' '
}

# Run ffmpeg once. Returns exit code, wall-clock seconds and stderr text.
# We use a Stopwatch around the process: this is "real" time, the same thing a
# user experiences, and includes process start-up (kept small by looping).
function Invoke-Ffmpeg([string[]]$ArgList) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName  = $FfmpegExe
    $psi.Arguments = ConvertTo-ArgString $ArgList
    $psi.UseShellExecute        = $false
    $psi.RedirectStandardError  = $true
    $psi.CreateNoWindow         = $true
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $p  = [System.Diagnostics.Process]::Start($psi)
    $errTask = $p.StandardError.ReadToEndAsync()     # drain stderr so ffmpeg never blocks
    $p.WaitForExit()
    $sw.Stop()
    [pscustomobject]@{ ExitCode = $p.ExitCode; Seconds = $sw.Elapsed.TotalSeconds; Stderr = $errTask.Result }
}

# Short, CSV-safe failure reason: first stderr line without the "[module @ 0x..]" prefix.
function Get-ErrReason([string]$text) {
    $line = ($text -split "`r?`n" | Where-Object { $_.Trim() } | Select-Object -First 1)
    if (-not $line) { return "unknown error" }
    $line = $line -replace '^\[[^\]]*\]\s*', '' -replace '[,"]', ' '
    if ($line.Length -gt 80) { $line = $line.Substring(0, 80) }
    $line
}

$Common = @('-hide_banner', '-nostdin', '-loglevel', 'error', '-y')

# ------------------------------ 3. SYSTEM INFO -------------------------------
$Gpus = @(Get-CimInstance Win32_VideoController |
          Where-Object { $_.Name -notmatch 'Microsoft Basic|Remote|Virtual|Parsec' })

function Show-SystemInfo {
    $os  = Get-CimInstance Win32_OperatingSystem
    $cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
    Write-Host "=============================================================="
    Write-Host " Codec benchmark (Windows)   run id: $RunId"
    Write-Host "=============================================================="
    Write-Host "OS       : $($os.Caption) ($($os.Version))"
    Write-Host "CPU      : $($cpu.Name.Trim()) ($($cpu.NumberOfLogicalProcessors) threads)"
    foreach ($g in $Gpus) { Write-Host "GPU      : $($g.Name)  (driver $($g.DriverVersion))" }
    $plan = (powercfg /getactivescheme) -join ' '
    Write-Host "Power    : $plan"
    if ($plan -notmatch '8c5e7fda|e9a42b02') {
        Write-Host "           (tip: 'High/Ultimate performance' plan gives steadier numbers)"
    }
    Write-Host "ffmpeg   : $((& $FfmpegExe -hide_banner -version | Select-Object -First 1))"
    Write-Host "Settings : $Resolution @ ${Fps}fps, $Frames base frames, bitrate $Bitrate"
    Write-Host "           warm-up runs=$Warmup, measured runs=$Runs, ~${TargetSecs}s per run"
    Write-Host "Scratch  : $Work"
    Write-Host ""
}

# ------------------------------ 4. PREPARE SOURCE ----------------------------
# Produces two raw clips: yuv420p (CPU encoders) and nv12 (GPU encoders prefer it).
# nv12 holds exactly the same pixels, only laid out differently, so the
# comparison stays fair and no colour conversion happens inside timed runs.
function Initialize-Source {
    Write-Host "Preparing raw source clip ..."
    if ($InputFile) {
        $a = $Common + @('-i', $InputFile, '-vf', "fps=$Fps,scale=${W}:${H}:flags=bicubic,format=yuv420p",
                         '-frames:v', "$Frames", '-f', 'rawvideo', $Src420)
    } else {
        # Synthetic stand-in: moving test pattern + temporal noise (so encoders have
        # real work to do). Real footage is better - use -InputFile for that.
        $a = $Common + @('-f', 'lavfi', '-i',
                         "testsrc2=size=${W}x${H}:rate=${Fps},noise=alls=20:allf=t+u,format=yuv420p",
                         '-frames:v', "$Frames", '-f', 'rawvideo', $Src420)
    }
    $r = Invoke-Ffmpeg $a
    if ($r.ExitCode -ne 0) { Fail "could not create source clip: $(Get-ErrReason $r.Stderr)" }

    # The clip may be shorter than requested: derive the real frame count from file size.
    $script:ClipFrames = [int]([int64](Get-Item $Src420).Length / $FrameBytes)
    if ($script:ClipFrames -lt 10) { Fail "source clip too short ($($script:ClipFrames) frames)" }

    $r = Invoke-Ffmpeg ($Common + @('-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', $Resolution, '-r', "$Fps",
                                    '-i', $Src420, '-pix_fmt', 'nv12', '-f', 'rawvideo', $SrcNv12))
    if ($r.ExitCode -ne 0) { Fail "nv12 conversion failed: $(Get-ErrReason $r.Stderr)" }

    # Read every byte once so Windows keeps both files in its file cache (= "warm").
    $buf = New-Object byte[] (4MB)
    foreach ($f in @($Src420, $SrcNv12)) {
        $fs = [System.IO.File]::OpenRead($f)
        while ($fs.Read($buf, 0, $buf.Length) -gt 0) { }
        $fs.Dispose()
    }
    Write-Host ("  clip: {0} frames, {1} MiB per raw copy`n" -f $script:ClipFrames, [int]($FrameBytes * $script:ClipFrames / 1MB))
}

# ------------------------------ 5. CANDIDATE LISTS ---------------------------
# Each candidate = one thing to time.
#   Vendor : label shown in the table      Codec : h264 | hevc | av1 | vp9
#   Impl   : ffmpeg encoder name           Pix   : raw pixel format fed to the encoder
#   Pre    : ffmpeg options before input   Args  : the encoder options
$Enc = New-Object System.Collections.Generic.List[object]
$Dec = New-Object System.Collections.Generic.List[object]

function Split-Opts([string]$s) { [string[]]($s.Trim() -split '\s+') }

function Add-Enc($Vendor, $Codec, $Impl, $Pix, $EncArgs) {
    $Enc.Add([pscustomobject]@{ Vendor = $Vendor; Codec = $Codec; Impl = $Impl; Pix = $Pix
                                Args = (Split-Opts $EncArgs) })
}

function Register-Encoders {
    $b = $Bitrate
    # --- CPU (software) encoders -------------------------------------------
    Add-Enc 'CPU' 'h264' 'libx264'    'yuv420p' "-c:v libx264 -preset medium -b:v $b"
    Add-Enc 'CPU' 'hevc' 'libx265'    'yuv420p' "-c:v libx265 -preset medium -b:v $b -x265-params log-level=error"
    Add-Enc 'CPU' 'av1'  'libsvtav1'  'yuv420p' "-c:v libsvtav1 -preset 8 -b:v $b"
    Add-Enc 'CPU' 'vp9'  'libvpx-vp9' 'yuv420p' "-c:v libvpx-vp9 -deadline good -cpu-used 4 -row-mt 1 -b:v $b"

    # --- NVIDIA NVENC ------------------------------------------------------
    # p4 = balanced preset; "hq" tuning = quality-oriented rate control.
    foreach ($c in 'h264', 'hevc', 'av1') {
        Add-Enc 'NVIDIA' $c "${c}_nvenc" 'nv12' "-c:v ${c}_nvenc -preset p4 -tune hq -b:v $b"
    }
    # --- Intel Quick Sync --------------------------------------------------
    # Accepts raw system-memory frames directly. VP9 encode exists on some Intel parts.
    foreach ($c in 'h264', 'hevc', 'av1', 'vp9') {
        Add-Enc 'Intel/QSV' $c "${c}_qsv" 'nv12' "-c:v ${c}_qsv -preset medium -b:v $b"
    }
    # --- AMD AMF -----------------------------------------------------------
    # usage=transcoding + quality=balanced is AMD's middle-of-the-road setting.
    foreach ($c in 'h264', 'hevc', 'av1') {
        Add-Enc 'AMD/AMF' $c "${c}_amf" 'nv12' "-c:v ${c}_amf -usage transcoding -quality balanced -b:v $b"
    }
}

# Which GPU lives at Direct3D adapter index N? ffmpeg prints "Using device VVVV:DDDD".
function Get-D3D11Vendor([int]$index) {
    $r = Invoke-Ffmpeg @('-hide_banner', '-nostdin', '-loglevel', 'info', '-init_hw_device', "d3d11va=probe:$index",
                         '-f', 'lavfi', '-i', 'nullsrc=s=64x64', '-frames:v', '1', '-f', 'null', '-')
    if ($r.Stderr -match 'Using device ([0-9a-fA-F]{4}):') {
        switch ($Matches[1].ToLower()) {
            '10de' { return 'NVIDIA' }
            '8086' { return 'Intel' }
            '1002' { return 'AMD' }
            '1022' { return 'AMD' }
        }
    }
    "GPU#$index"
}

function Add-Dec($Vendor, $Codec, $Impl, $Pre, $File) {
    $preArr = [string[]]@()                       # empty = pure software decode
    if ($Pre) { $preArr = Split-Opts $Pre }
    $Dec.Add([pscustomobject]@{ Vendor = $Vendor; Codec = $Codec; Impl = $Impl; Pre = $preArr; File = $File })
}

# ------------------------------ 6. COMMAND BUILDERS --------------------------
# "loops" repeats the input clip so a run lasts long enough to time accurately.
function Get-EncArgs($c, [int]$n, [int]$loops) {
    $src = if ($c.Pix -eq 'nv12') { $SrcNv12 } else { $Src420 }
    $a = New-Object System.Collections.Generic.List[string]
    $a.AddRange([string[]]$Common)
    if ($loops -gt 0) { $a.Add('-stream_loop'); $a.Add([string]$loops) }
    $a.AddRange([string[]]@('-f', 'rawvideo', '-pix_fmt', $c.Pix, '-s', $Resolution, '-r', "$Fps",
                            '-i', $src, '-frames:v', "$n", '-an'))
    $a.AddRange([string[]]$c.Args)
    $a.AddRange([string[]]@('-f', 'null', '-'))              # -f null = discard output
    , $a.ToArray()
}

function Get-DecArgs($c, [int]$n, [int]$loops) {
    $a = New-Object System.Collections.Generic.List[string]
    $a.AddRange([string[]]$Common)
    if ($c.Pre.Count -gt 0) { $a.AddRange([string[]]$c.Pre) }
    if ($loops -gt 0) { $a.Add('-stream_loop'); $a.Add([string]$loops) }
    $a.AddRange([string[]]@('-i', $c.File, '-frames:v', "$n", '-f', 'null', '-'))
    , $a.ToArray()
}

function Get-Args([string]$kind, $c, [int]$n, [int]$loops) {
    if ($kind -eq 'enc') { Get-EncArgs $c $n $loops } else { Get-DecArgs $c $n $loops }
}

# ------------------------------ 7. MEASUREMENT CORE --------------------------
function Get-Fps([double]$frames, [double]$secs) { [math]::Round($frames / $secs, 2) }

# A config is "available" if a tiny 5-frame run succeeds.
function Test-Config([string]$kind, $c) {
    $r = Invoke-Ffmpeg (Get-Args $kind $c 5 0)
    [pscustomobject]@{ Ok = ($r.ExitCode -eq 0); Reason = (Get-ErrReason $r.Stderr) }
}

# Returns an object with cold / median / min / max / spread / status.
function Measure-Config([string]$kind, $c) {
    $res = [ordered]@{ Status = 'ok'; Cold = '-'; Med = '-'; Min = '-'; Max = '-'; Spread = '-'; Rt = '-' }

    # (a) COLD run: first touch of drivers/GPU/caches. Also tells us how fast this
    #     config is, so we can size the later runs.
    $r = Invoke-Ffmpeg (Get-Args $kind $c $script:ClipFrames 0)
    if ($r.ExitCode -ne 0) { $res.Status = "failed: $(Get-ErrReason $r.Stderr)"; return [pscustomobject]$res }
    $res.Cold = Get-Fps $script:ClipFrames $r.Seconds
    $loops = [int][math]::Max(0, [math]::Min($MaxLoops, [math]::Floor($TargetSecs / $r.Seconds + 0.5) - 1))
    $total = $script:ClipFrames * ($loops + 1)

    # (b)+(c) WARM-UP runs (discarded) then MEASURED runs, all at the final length.
    $cmdArgs = Get-Args $kind $c $total $loops
    $vals = New-Object System.Collections.Generic.List[double]
    for ($i = 1; $i -le ($Warmup + $Runs); $i++) {
        $r = Invoke-Ffmpeg $cmdArgs
        if ($r.ExitCode -ne 0) { $res.Status = "failed: $(Get-ErrReason $r.Stderr)"; return [pscustomobject]$res }
        if ($i -gt $Warmup) { $vals.Add((Get-Fps $total $r.Seconds)) }
    }

    # Statistics: median, min, max, spread = (max-min)/median.
    $s = @($vals | Sort-Object)
    $n = $s.Count
    $med = if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 }
    $res.Med    = [math]::Round($med, 2)
    $res.Min    = $s[0]
    $res.Max    = $s[$n - 1]
    $res.Spread = [math]::Round(($s[$n - 1] - $s[0]) / $med * 100, 1)
    $res.Rt     = [math]::Round($med / $Fps, 1)
    if ($res.Spread -gt 10) { $res.Status = 'ok (noisy: spread>10%)' }
    [pscustomobject]$res
}

# ------------------------------ 8. OUTPUT HELPERS ----------------------------
$RowFmt = '{0,-13} {1,-5} {2,-24} {3,9} {4,9} {5,9} {6,7} {7,8} {8,9}  {9}'
function Write-TableHeader {
    Write-Host ($RowFmt -f 'VENDOR', 'CODEC', 'IMPLEMENTATION', 'MEDIAN_FPS', 'MIN_FPS', 'MAX_FPS', 'SPREAD%', 'xREALTIME', 'COLD_FPS', 'NOTE')
    Write-Host ('-' * 118)
}
function Initialize-Csv {
    Set-Content -Path $Csv -Encoding ASCII -Value 'run_id,mode,vendor,codec,impl,resolution,clip_frames,bitrate,cold_fps,median_fps,min_fps,max_fps,spread_pct,x_realtime,measured_runs,status'
}
function Write-Result([string]$mode, $c, $m) {
    Write-Host ($RowFmt -f $c.Vendor, $c.Codec, $c.Impl, $m.Med, $m.Min, $m.Max, $m.Spread, $m.Rt, $m.Cold, $m.Status)
    $line = @($RunId, $mode, $c.Vendor, $c.Codec, $c.Impl, $Resolution, $script:ClipFrames, $Bitrate,
              $m.Cold, $m.Med, $m.Min, $m.Max, $m.Spread, $m.Rt, $Runs, $m.Status) -join ','
    Add-Content -Path $Csv -Encoding ASCII -Value $line
}
function Write-Skipped($c, $reason) {
    Write-Host ('{0,-13} {1,-5} {2,-24} {3}' -f $c.Vendor, $c.Codec, $c.Impl, "-- skipped: $reason")
}

# ------------------------------ 9. ENCODE BENCHMARK --------------------------
function Invoke-EncodeBench {
    Write-Host "################  ENCODE BENCHMARK  ################"
    Write-Host "(raw frames in -> encoder -> discarded; higher fps = faster)"
    Write-TableHeader
    foreach ($c in $Enc) {
        $p = Test-Config 'enc' $c
        if (-not $p.Ok) { Write-Skipped $c $p.Reason; continue }   # not installed / no such GPU / unsupported
        $m = Measure-Config 'enc' $c
        Write-Result 'ENCODE' $c $m
        Start-Sleep -Seconds $Cooldown
    }
    Write-Host ""
}

# ------------------------------ 10. DECODE BENCHMARK -------------------------
# Test streams are produced once with fast CPU encoders, then decoded by the
# CPU and by each GPU. Hardware decode keeps frames in GPU memory
# (-hwaccel_output_format) so we time the decoder, not PCIe copies. If the GPU
# cannot decode the stream, ffmpeg errors out (instead of silently falling
# back to CPU) and the row is skipped - so you never get a fake GPU number.
function Register-Decoders {
    $encs = @{ h264 = 'libx264'; hevc = 'libx265'; av1 = 'libsvtav1'; vp9 = 'libvpx-vp9' }
    $opts = @{
        h264 = "-preset veryfast -b:v $Bitrate"
        hevc = "-preset veryfast -b:v $Bitrate -x265-params log-level=error"
        av1  = "-preset 10 -b:v $Bitrate"
        vp9  = "-deadline good -cpu-used 5 -row-mt 1 -b:v $Bitrate" }

    # One-off: find which D3D11 adapter index belongs to which vendor.
    $d3d = @()
    for ($i = 0; $i -lt $Gpus.Count; $i++) { $d3d += , @($i, (Get-D3D11Vendor $i)) }

    foreach ($c in 'h264', 'hevc', 'av1', 'vp9') {
        $f = Join-Path $Work "ref_$c.mkv"
        $a = $Common + @('-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', $Resolution, '-r', "$Fps", '-i', $Src420,
                         '-frames:v', "$($script:ClipFrames)", '-an', '-c:v', $encs[$c]) + (Split-Opts $opts[$c]) + @($f)
        $r = Invoke-Ffmpeg $a
        if ($r.ExitCode -ne 0) { Write-Host "  (cannot create $c test stream - $($encs[$c]) missing; $c decode skipped)"; continue }

        Add-Dec 'CPU'       $c 'software'    ''                                              $f
        Add-Dec 'NVIDIA'    $c 'cuda(nvdec)' '-hwaccel cuda -hwaccel_output_format cuda'     $f
        Add-Dec 'Intel/QSV' $c 'qsv'         '-hwaccel qsv -hwaccel_output_format qsv'       $f
        foreach ($d in $d3d) {
            Add-Dec "$($d[1])/D3D11VA" $c "d3d11va@adapter$($d[0])" `
                    "-hwaccel d3d11va -hwaccel_device $($d[0]) -hwaccel_output_format d3d11" $f
        }
    }
}

function Invoke-DecodeBench {
    Write-Host "################  DECODE BENCHMARK  ################"
    Write-Host "(compressed stream in -> decoder -> discarded; higher fps = faster)"
    Write-Host "Creating CPU-encoded test streams ..."
    Register-Decoders
    Write-TableHeader
    foreach ($c in $Dec) {
        $p = Test-Config 'dec' $c
        if (-not $p.Ok) { Write-Skipped $c $p.Reason; continue }
        $m = Measure-Config 'dec' $c
        Write-Result 'DECODE' $c $m
        Start-Sleep -Seconds $Cooldown
    }
    Write-Host ""
}

# ------------------------------ 11. MAIN -------------------------------------
try {
    Show-SystemInfo
    Initialize-Source
    Initialize-Csv
    Register-Encoders
    if ($Test -in 'encode', 'both') { Invoke-EncodeBench }
    if ($Test -in 'decode', 'both') { Invoke-DecodeBench }
    Write-Host "Done."
    Write-Host "  CSV : $Csv"
    Write-Host "  Log : $Log"
    Write-Host "Reading the table: MEDIAN_FPS is the headline (warm). COLD_FPS is the very first"
    Write-Host "run (driver/GPU wake-up). xREALTIME = MEDIAN_FPS / $Fps (e.g. 4.0 = 4x faster than real time)."
}
finally {
    Remove-Item -Recurse -Force $Work -ErrorAction SilentlyContinue
    try { Stop-Transcript | Out-Null } catch { }
}
