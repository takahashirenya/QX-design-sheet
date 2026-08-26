# 配布・受取セットアップ（Windows・初めてのPC向け）

このフォルダは、ExcelのボタンからPythonを実行してリブ型紙などを生成します。
Pythonが入っていないPCでも、以下の手順で使えるようになります。

## 事前に必要なもの

- Windows 10 または 11（64-bit）
- デスクトップ版 Microsoft Excel
- インターネット接続（初回セットアップ時のみ）
- フォルダへの書き込み権限

## 1. 配布フォルダを展開する

1. 受け取ったZIPファイルを右クリックし、「すべて展開」を選びます。
2. `C:\QX-design-sheet` など、書き込み可能なローカルフォルダへ展開します。
3. 展開後のフォルダ直下に、次があることを確認します。

   - `QX-26.xlsm`
   - `code` フォルダ
   - `Airfoil` フォルダ
   - `Outputs` フォルダ
   - `requirements.txt`
   - `setup_windows.ps1`

Excelブック、`code`、`Airfoil` の位置関係は変更しないでください。

> Excelブック（`.xlsm`）のファイル名は変更して構いません。ただし、この配布フォルダには
> 対象の `.xlsm` を1つだけ置いてください。複数置くと、Pythonが意図しないブックを開く場合があります。

> Excelが「インターネットから取得したためマクロがブロックされました」と表示する場合は、
> 展開前のZIPを右クリック →「プロパティ」→「許可する」にチェック →「適用」してから、
> もう一度展開してください。

## 2. Python 3.14（64-bit）を入れる

1. [Python公式のWindowsダウンロードページ](https://www.python.org/downloads/windows/) を開きます。
2. Python 3.14 の **Windows installer (64-bit)** をダウンロードして実行します。
3. インストール後にPowerShellを開き、次を実行します。

   ```powershell
   py -3.14 --version
   ```

   `Python 3.14.x` と表示されれば成功です。表示されない場合は、PowerShellを閉じて開き直します。

## 3. このフォルダ用のPython環境を作る

1. エクスプローラーで展開したフォルダを開きます。
2. 上部のアドレスバーに `powershell` と入力してEnterを押します。
3. 開いたPowerShellに、次を貼り付けて実行します。

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
   ```

この処理には数分かかることがあります。完了時に「セットアップが完了しました。」と表示されれば成功です。

この操作で、このフォルダ専用の `.venv` と `xlwings.conf` が作られます。どちらもPCごとに異なるため、配布物へ入れる必要はありません。

## 4. Excelから確認する

1. `QX-26.xlsm` を開きます。
2. 「編集を有効にする」「コンテンツの有効化」が表示されたら、両方とも有効にします。
3. Excelのマクロ一覧から `CheckRibMasterEnvironment` を実行します。
4. 成功メッセージが出たら、主翼・尾翼の生成ボタンをそれぞれ1つずつ試します。

## うまくいかないとき

### `Could not find Interpreter!` と表示される

`setup_windows.ps1` を実行したフォルダと、開いている `QX-26.xlsm` が同じ配布フォルダにあることを確認し、セットアップをもう一度実行してください。

### `py` が見つからない、または Python 3.14 が表示されない

Python 3.14（64-bit）をインストールした後、PowerShellをいったん閉じて開き直してください。

### `.venv` に関するエラーが出る

以前のPythonで作られた `.venv` が残っている可能性があります。配布フォルダ内の `.venv` を `.venv_backup` に名前変更してから、手順3を再実行してください。

### Excelのボタンを押しても何も起きない

Excelのマクロが有効か確認してください。OneDrive上に置いた場合は同期を完了し、ファイルをPC本体で利用できる状態にしてから実行してください。

## 配布する人へ（初回のみ）

Excelブックにはxlwingsのstandalone VBAモジュールを埋め込んでおく必要があります。Python環境で次を実行し、出力されたVBAを対象の `.xlsm` に標準モジュールとして貼り付けます。

```powershell
xlwings copy vba
```

既存の共通VBA呼出し `RunPythonScript` は、次の呼び出しを使うようにしておきます。

```vb
RunPython pythonCommand
```
