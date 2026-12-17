# SingleNeuronAnalysis

セッションごとのスパイク HDF5 から、単一ニューロンの変動と figure-ground 応答を計算します。

[English](README.md)

## 環境

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

`requirements.txt` は NumPy、SciPy、matplotlib、h5py、joblib、scikit-learn を固定しています。

## データ

スパイクファイルはこのリポジトリにありません。`F_Variability_s_single.py` の `SetParam` にある `data_path` と `output_path` を、自分のファイルの場所に合わせてください。`data_path` は `Data/RecordingData/Spikes/` です。その中の `Sps_*.h5` を番号順にすべて読みます。

## 実行

このフォルダで、仮想環境を有効にしてから実行します。

```bash
python F_Variability_s_single.py
```

描く図は `SetParam` の `P['Figs']` です。今の設定は `['Fig_CohensD', 'Fig_NCPC', 'Fig_FF']` です。低刺激と高刺激は `P['lkn_thres']` で分け、FG の刺激側は `P['fg_stim_side']` です。`SetParam` の中で後から代入した値が使われます。

## 図

| `P['Figs']` | 内容 | ファイル |
|---|---|---|
| `Fig_CohensD` | figure と ground のスパイク数の Cohen の *d* の絶対値。低刺激と高刺激 | `s_single_Fig_CohensD.pdf` |
| `Fig_NCPC` | 低刺激と高刺激での neural consistency（線形 SVM の精度） | `s_single_Fig_NCPC.pdf` |
| `Fig_FF` | Fano factor。低刺激と高刺激 | `s_single_Fig_FF.png` |

ファイルは `output_path` の下に書かれます。
