<# 
このフォルダを受け取ったPCで、リブ型紙生成に必要なPython環境を作成する。
Excelアドインは不要。ブックにはxlwingsのstandalone VBAモジュールが
あらかじめ埋め込まれていることを前提とする。
#>

$ErrorActionPreference = "Stop"

$project_root = $PSScriptRoot
$venv_path = Join-Path $project_root ".venv"
$python_path = Join-Path $venv_path "Scripts\python.exe"
$pythonw_path = Join-Path $venv_path "Scripts\pythonw.exe"
$requirements_path = Join-Path $project_root "requirements.txt"
$config_path = Join-Path $project_root "xlwings.conf"

if (-not (Test-Path -LiteralPath $requirements_path)) {
    throw "requirements.txt が見つかりません: $requirements_path"
}

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    throw "Python Launcher (py) が見つかりません。Python 3.14 (64-bit) を公式サイトからインストールし、インストール後にPowerShellを開き直してから再実行してください。"
}

if (-not (Test-Path -LiteralPath $python_path)) {

    # Python 3.14 を優先し、なければ 3.13、3.12 の順で使用する。
    $python_version = $null

    foreach ($candidate_version in @("3.14", "3.13", "3.12")) {
        & py "-$candidate_version" --version *> $null

        if ($LASTEXITCODE -eq 0) {
            $python_version = $candidate_version
            break
        }
    }

    if (-not $python_version) {
        throw "Python 3.14、3.13、3.12 のいずれも見つかりません。Python 3.14 (64-bit) をインストールしてから、もう一度実行してください。"
    }

    Write-Host "Python $python_version を使用します。"

    & py "-$python_version" -m venv $venv_path
}

$python_bits = & $python_path -c "import struct; print(struct.calcsize('P') * 8)"
if ($python_bits -ne "64") {
    throw "64-bit版のPythonが必要です。現在の .venv は $python_bits-bit です。.venv を削除してからPython 3.14 (64-bit) をインストールし、再実行してください。"
}

& $python_path -m pip install --upgrade pip
& $python_path -m pip install -r $requirements_path

$config_line = '"INTERPRETER_WIN","' + $pythonw_path + '"'

[System.IO.File]::WriteAllText(
    $config_path,
    $config_line + [Environment]::NewLine,
    # xlwings のVBAは設定ファイルをWindowsのローカル文字コードで読む。
    # 日本語を含むフォルダパスを正しく扱うためShift-JISで保存する。
    [System.Text.Encoding]::GetEncoding(932)
)

Write-Host "セットアップが完了しました。"
Write-Host "次にExcelを開き、CheckRibMasterEnvironment を実行してください。"
