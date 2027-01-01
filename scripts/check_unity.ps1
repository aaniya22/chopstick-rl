<#
.SYNOPSIS
    Run Unity in batch mode to import the project, compile C# scripts, and run Unity tests.

.DESCRIPTION
    Resolves the pinned Unity Editor version from unity/Chopstick/ProjectSettings/ProjectVersion.txt,
    runs a batchmode compile/import check, and runs EditMode/PlayMode Unity Test Framework
    assemblies when present under unity/Chopstick/Assets/Tests.
    Logs and XML test results are written to unity/Chopstick/Logs/.

.PARAMETER UnityPath
    Optional explicit path to the Unity Editor executable. Overrides UNITY_EDITOR_PATH and auto-detection.

.PARAMETER ProjectPath
    Path to the Unity project directory. Defaults to unity/Chopstick relative to the repository root.

.PARAMETER LogDir
    Directory where Unity logs and test result XML files are written. Defaults to <ProjectPath>\Logs.

.PARAMETER SkipTests
    Run only the project import and C# compilation check without executing Unity Test Framework suites.

.PARAMETER TestPlatform
    Which Unity Test Framework platform(s) to run when test assemblies exist: All, EditMode, or PlayMode.

.EXAMPLE
    .\scripts\check_unity.ps1

.EXAMPLE
    .\scripts\check_unity.ps1 -UnityPath "C:\Program Files\Unity\Hub\Editor\6000.3.29f1\Editor\Unity.exe" -SkipTests
#>
[CmdletBinding()]
param(
    [string]$UnityPath = "",
    [string]$ProjectPath = "",
    [string]$LogDir = "",
    [switch]$SkipTests,
    [ValidateSet("All", "EditMode", "PlayMode")]
    [string]$TestPlatform = "All"
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($ProjectPath)) {
    $ProjectPath = Join-Path $RepoRoot "unity/Chopstick"
}
$ProjectPath = [System.IO.Path]::GetFullPath($ProjectPath)

if (-not (Test-Path -LiteralPath $ProjectPath -PathType Container)) {
    Write-Error "Unity project directory not found: $ProjectPath"
    exit 1
}

$VersionFile = Join-Path $ProjectPath "ProjectSettings/ProjectVersion.txt"
if (-not (Test-Path -LiteralPath $VersionFile -PathType Leaf)) {
    Write-Error "ProjectVersion.txt not found at: $VersionFile"
    exit 1
}

$PinnedVersion = $null
foreach ($line in Get-Content -LiteralPath $VersionFile -Encoding UTF8) {
    if ($line -match '^\s*m_EditorVersion:\s*(\S+)\s*$') {
        $PinnedVersion = $Matches[1]
        break
    }
}
if ([string]::IsNullOrWhiteSpace($PinnedVersion)) {
    Write-Error "Could not parse m_EditorVersion from $VersionFile"
    exit 1
}

function Resolve-UnityExecutable {
    param(
        [string]$ExplicitPath,
        [string]$Version
    )

    if (-not [string]::IsNullOrWhiteSpace($ExplicitPath)) {
        if (Test-Path -LiteralPath $ExplicitPath -PathType Leaf) {
            return [System.IO.Path]::GetFullPath($ExplicitPath)
        }
        throw "Specified -UnityPath does not exist: $ExplicitPath"
    }

    if (-not [string]::IsNullOrWhiteSpace($env:UNITY_EDITOR_PATH)) {
        if (Test-Path -LiteralPath $env:UNITY_EDITOR_PATH -PathType Leaf) {
            return [System.IO.Path]::GetFullPath($env:UNITY_EDITOR_PATH)
        }
        throw "UNITY_EDITOR_PATH does not exist: $env:UNITY_EDITOR_PATH"
    }

    $candidates = @()
    if ($IsLinux) {
        $candidates += @(
            "/opt/unity/Editor/Unity",
            (Join-Path $HOME "Unity/Hub/Editor/$Version/Editor/Unity"),
            "/usr/bin/unity-editor"
        )
    } elseif ($IsMacOS) {
        $candidates += @(
            "/Applications/Unity/Hub/Editor/$Version/Unity.app/Contents/MacOS/Unity"
        )
    } else {
        if (-not [string]::IsNullOrWhiteSpace($env:ProgramFiles)) {
            $candidates += (Join-Path $env:ProgramFiles "Unity\Hub\Editor\$Version\Editor\Unity.exe")
        }
        if (-not [string]::IsNullOrWhiteSpace(${env:ProgramFiles(x86)})) {
            $candidates += (Join-Path ${env:ProgramFiles(x86)} "Unity\Hub\Editor\$Version\Editor\Unity.exe")
        }
        $candidates += "C:\Program Files\Unity\Hub\Editor\$Version\Editor\Unity.exe"
    }

    foreach ($candidate in $candidates) {
        if (-not [string]::IsNullOrWhiteSpace($candidate) -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
            return [System.IO.Path]::GetFullPath($candidate)
        }
    }

    $command = Get-Command unity-editor -ErrorAction SilentlyContinue
    if ($null -eq $command) {
        $command = Get-Command unity -ErrorAction SilentlyContinue
    }
    if ($null -ne $command -and (Test-Path -LiteralPath $command.Source -PathType Leaf)) {
        return [System.IO.Path]::GetFullPath($command.Source)
    }

    $searched = $candidates -join ", "
    throw "Unity Editor $Version not found. Install Unity $Version via Unity Hub, or pass -UnityPath / set UNITY_EDITOR_PATH. Searched: $searched"
}

function Show-LogFailure {
    param(
        [string]$StepName,
        [string]$LogFile
    )

    Write-Host "::error::$StepName failed. See Unity log: $LogFile" -ForegroundColor Red
    if (Test-Path -LiteralPath $LogFile -PathType Leaf) {
        $compilerErrors = Select-String -LiteralPath $LogFile -Pattern 'error CS\d+|Scripts have compiler errors|Compilation failed|AssertionException|FAIL' -ErrorAction SilentlyContinue
        if ($compilerErrors) {
            Write-Host "`n--- Matched error lines from $LogFile ---" -ForegroundColor Yellow
            $compilerErrors | Select-Object -First 50 | ForEach-Object { Write-Host $_.Line }
        }
        Write-Host "`n--- Tail of $LogFile ---" -ForegroundColor Yellow
        Get-Content -LiteralPath $LogFile -Tail 60 | ForEach-Object { Write-Host $_ }
    }
}

function Invoke-UnityStep {
    param(
        [string]$StepName,
        [string]$UnityExe,
        [string[]]$Arguments,
        [string]$LogFile
    )

    Write-Host "[$StepName] Running Unity $PinnedVersion..."
    $stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
    & $UnityExe @Arguments
    $exitCode = $LASTEXITCODE
    $stopwatch.Stop()

    $elapsed = [math]::Round($stopwatch.Elapsed.TotalSeconds, 1)
    if ($exitCode -ne 0) {
        Show-LogFailure -StepName $StepName -LogFile $LogFile
        throw "$StepName failed with exit code $exitCode after ${elapsed}s."
    }

    if (Test-Path -LiteralPath $LogFile -PathType Leaf) {
        $compileHit = Select-String -LiteralPath $LogFile -Pattern 'Scripts have compiler errors' -Quiet
        if ($compileHit) {
            Show-LogFailure -StepName $StepName -LogFile $LogFile
            throw "$StepName reported compiler errors in $LogFile after ${elapsed}s."
        }
    }

    Write-Host "[$StepName] Passed in ${elapsed}s. Log: $LogFile"
}

$ResolvedUnity = Resolve-UnityExecutable -ExplicitPath $UnityPath -Version $PinnedVersion

if ([string]::IsNullOrWhiteSpace($LogDir)) {
    $LogDir = Join-Path $ProjectPath "Logs"
}
$LogDir = [System.IO.Path]::GetFullPath($LogDir)
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

Write-Host "Unity executable: $ResolvedUnity"
Write-Host "Unity project:    $ProjectPath"
Write-Host "Pinned version:   $PinnedVersion"
Write-Host "Log directory:    $LogDir"

$CompileLog = Join-Path $LogDir "check-unity-compile.log"
$CompileArgs = @(
    "-batchmode",
    "-nographics",
    "-quit",
    "-projectPath", $ProjectPath,
    "-logFile", $CompileLog
)
Invoke-UnityStep -StepName "Unity import & C# compile" -UnityExe $ResolvedUnity -Arguments $CompileArgs -LogFile $CompileLog

if ($SkipTests) {
    Write-Host "Skipping Unity Test Framework suites (-SkipTests)."
    exit 0
}

$TestsRoot = Join-Path $ProjectPath "Assets/Tests"
$EditModeDir = Join-Path $TestsRoot "EditMode"
$PlayModeDir = Join-Path $TestsRoot "PlayMode"

$HasAnyTests = (Test-Path -LiteralPath $TestsRoot -PathType Container) -and (
    (Get-ChildItem -LiteralPath $TestsRoot -Recurse -Filter "*.asmdef" -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0 -or
    (Get-ChildItem -LiteralPath $TestsRoot -Recurse -Filter "*.cs" -ErrorAction SilentlyContinue | Measure-Object).Count -gt 0
)

if (-not $HasAnyTests) {
    Write-Host "No Unity test assemblies found under $TestsRoot; skipping test execution."
    exit 0
}

$RunEditMode = ($TestPlatform -eq "All" -or $TestPlatform -eq "EditMode") -and (Test-Path -LiteralPath $EditModeDir -PathType Container)
$RunPlayMode = ($TestPlatform -eq "All" -or $TestPlatform -eq "PlayMode") -and (Test-Path -LiteralPath $PlayModeDir -PathType Container)

if (-not $RunEditMode -and -not $RunPlayMode) {
    # Fallback when tests live directly under Assets/Tests without EditMode/PlayMode subdirectories.
    if ($TestPlatform -eq "All" -or $TestPlatform -eq "EditMode") {
        $RunEditMode = $true
    } elseif ($TestPlatform -eq "PlayMode") {
        $RunPlayMode = $true
    }
}

if ($RunEditMode) {
    $EditModeLog = Join-Path $LogDir "check-unity-editmode.log"
    $EditModeResults = Join-Path $LogDir "editmode-results.xml"
    $EditModeArgs = @(
        "-batchmode",
        "-nographics",
        "-projectPath", $ProjectPath,
        "-runTests",
        "-testPlatform", "EditMode",
        "-testResults", $EditModeResults,
        "-logFile", $EditModeLog
    )
    Invoke-UnityStep -StepName "Unity EditMode tests" -UnityExe $ResolvedUnity -Arguments $EditModeArgs -LogFile $EditModeLog
}

if ($RunPlayMode) {
    $PlayModeLog = Join-Path $LogDir "check-unity-playmode.log"
    $PlayModeResults = Join-Path $LogDir "playmode-results.xml"
    $PlayModeArgs = @(
        "-batchmode",
        "-nographics",
        "-projectPath", $ProjectPath,
        "-runTests",
        "-testPlatform", "PlayMode",
        "-testResults", $PlayModeResults,
        "-logFile", $PlayModeLog
    )
    Invoke-UnityStep -StepName "Unity PlayMode tests" -UnityExe $ResolvedUnity -Arguments $PlayModeArgs -LogFile $PlayModeLog
}

Write-Host "Unity batchmode check completed successfully."
