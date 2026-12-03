# Record 3 test clips of each of the 36 words with the laptop webcam.
#
#   .\tests\collect_test_videos.ps1 -Signer aaron
#   .\tests\collect_test_videos.ps1 -Signer aaron -Part 1        # one of 3 people: words 1-12 (2 = 13-24, 3 = 25-36)
#   .\tests\collect_test_videos.ps1 -Signer aaron -Words help,pain -Takes 5
#   .\tests\collect_test_videos.ps1 -Signer aaron -List          # what is left, no camera
#
# Clips go to tests\videos\<word>\<word>_<signer>_<NNN>.mp4. Run it again to continue where you stopped.
# Python: pass -Python <path to python.exe>, otherwise .venv in the repo, otherwise `py -3.11`.
# It needs the laptop webcam packages: pip install -r jetson-code\requirements-local.txt
param(
    [Parameter(Mandatory = $true)][string]$Signer,
    [int]$Part,
    [string[]]$Words,
    [int]$Takes = 3,
    [int]$Camera = 0,
    [switch]$List,
    [string]$Python
)

$repo = Split-Path -Parent $PSScriptRoot
$script = Join-Path $PSScriptRoot "collect_test_videos.py"
$venvPython = Join-Path $repo ".venv\Scripts\python.exe"

$pyArgs = @($script, "--signer", $Signer, "--takes", $Takes, "--camera", $Camera)
if ($Part) { $pyArgs += @("--part", $Part) }
if ($Words) { $pyArgs += @("--words") + $Words }
if ($List) { $pyArgs += "--list" }

if ($Python) { & $Python @pyArgs }
elseif (Test-Path $venvPython) { & $venvPython @pyArgs }
else { & py -3.11 @pyArgs }
exit $LASTEXITCODE
