<#
.SYNOPSIS
    Cross-compiles rust_core for Android arm64-v8a and generates UniFFI Kotlin bindings.
#>
$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
$manifest = Join-Path $repoRoot "rust_core\Cargo.toml"
$jniLibsOut = Join-Path $repoRoot "android_app\app\src\main\jniLibs"
$kotlinOut = Join-Path $repoRoot "android_app\app\src\main\java"
$soPath = Join-Path $jniLibsOut "arm64-v8a\libhawk_lock_core.so"

if (-not $env:ANDROID_NDK_HOME) {
    $ndkRoot = Join-Path $env:LOCALAPPDATA "Android\Sdk\ndk"
    if (Test-Path $ndkRoot) {
        $latestNdk = Get-ChildItem $ndkRoot -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($latestNdk) {
            $env:ANDROID_NDK_HOME = $latestNdk.FullName
        }
    }
}

if (-not $env:ANDROID_NDK_HOME -or -not (Test-Path $env:ANDROID_NDK_HOME)) {
    throw "ANDROID_NDK_HOME is not set or does not exist. Set it to your Android NDK directory."
}

Write-Host "Using ANDROID_NDK_HOME=$($env:ANDROID_NDK_HOME)"

Write-Host "[1/2] Building arm64-v8a shared library via cargo-ndk..."
Push-Location (Join-Path $repoRoot "rust_core")
try {
    cargo ndk -t arm64-v8a -o $jniLibsOut build --release --lib --no-default-features --features ort-dynamic
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

if (-not (Test-Path $soPath)) {
    throw "Expected shared library not found at $soPath"
}

Write-Host "[2/2] Generating UniFFI Kotlin bindings..."
Push-Location (Join-Path $repoRoot "rust_core")
try {
    cargo run --features bindgen-cli --bin uniffi-bindgen -- generate --library $soPath --language kotlin --out-dir $kotlinOut
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

Write-Host "Done."
Write-Host "  Shared lib : $soPath"
Write-Host "  Kotlin out : $kotlinOut\uniffi\hawk_lock_core\hawk_lock_core.kt"
