param(
    [string]$UnityPath = $env:UNITY_PATH,
    [string]$Platform = "All"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$ProjectPath = Join-Path $RepoRoot "unity/Chopstick"
$ResultsDir = Join-Path $RepoRoot "unity/Chopstick/TestResults"

if ([string]::IsNullOrWhiteSpace($UnityPath)) {
    $DefaultEditor = "C:\Program Files\Unity\Hub\Editor\6000.3.29f1\Editor\Unity.exe"
    if (Test-Path $DefaultEditor) {
        $UnityPath = $DefaultEditor
    } else {
        $UnityCommand = Get-Command unity-editor -ErrorAction SilentlyContinue
        if ($null -eq $UnityCommand) {
            $UnityCommand = Get-Command unity -ErrorAction SilentlyContinue
        }
        if ($null -ne $UnityCommand) {
            $UnityPath = $UnityCommand.Source
        }
    }
}

if ([string]::IsNullOrWhiteSpace($UnityPath)) {
    throw "Unity editor not found. Set -UnityPath or `$env:UNITY_PATH to Unity 6000.3.29f1."
}

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

function Invoke-UnityTestPlatform {
    param([string]$TestPlatform)

    $ResultFile = Join-Path $ResultsDir "$TestPlatform-results.xml"
    $LogFile = Join-Path $ResultsDir "$TestPlatform-unity.log"

    Write-Host "Running Unity $TestPlatform tests..."
    & $UnityPath `
        -batchmode `
        -nographics `
        -projectPath $ProjectPath `
        -runTests `
        -testPlatform $TestPlatform `
        -testResults $ResultFile `
        -logFile $LogFile

    if ($LASTEXITCODE -ne 0) {
        throw "Unity $TestPlatform tests failed with exit code $LASTEXITCODE. See $LogFile"
    }
    Write-Host "Unity $TestPlatform tests passed. Results: $ResultFile"
}

if ($Platform -eq "All" -or $Platform -eq "EditMode") {
    Invoke-UnityTestPlatform -TestPlatform "EditMode"
}

if ($Platform -eq "All" -or $Platform -eq "PlayMode") {
    Invoke-UnityTestPlatform -TestPlatform "PlayMode"
}
