"""
スクリプト97: 「発話内の最大から 40 dB」の閾値の根拠を見るため、フレームのパワーの分布を数える

フレームのパワーは scripts 91・92 と同じ定義: STFT（512 点、シフト 128 点、Hann）の |X|^2 を周波数で合計し、
10 log10 をとって、その発話の最大フレームからの差（dB、0 以下）にする。
  air_train : TAPS train セットの気導マイク音声（2.3 節の疑似喉マイクで 40 dB を使う対象）
  gen_test  : 生成×4 の出力（2.5 節のフレームの分類で 40 dB を使う対象）
  gen_dev   : 同じく dev セット
出力: results/threshold/hist_<名前>.csv（1 dB 刻みの度数）と summary.csv（分位点・谷の位置・40 dB より下の割合）

使い方（GPU PC、venv）: python scripts/97_frame_level_hist.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR / 'scripts'))
from dataset_cfg import SE_WAV

TAPS = BASE_DIR / 'data' / 'raw' / 'taps'
WIN = torch.hann_window(512)
EDGES = np.arange(-120, 1, 1.0)          # 1 dB 刻み、−120〜0 dB
OUT = BASE_DIR / 'results' / 'threshold'


def rel_db(x):
    X = torch.stft(torch.from_numpy(x.astype(np.float32)), 512, 128, window=WIN, return_complex=True)
    e = 10 * np.log10((X.abs() ** 2).sum(0).numpy() + 1e-12)
    return e - e.max()


def files(kind):
    if kind == 'air_train':
        return sorted((TAPS / 'acoustic' / 'train').glob('*.wav'))
    split = kind.split('_')[1]
    return sorted((SE_WAV / 'fm_taps_avg4' / split).glob('*.wav'))


def valley(h):
    """平滑化した度数で、無音の山（−75〜−45 dB の最大）と声の山（−30 dB より上の最大）の間の最小点"""
    k = np.ones(5) / 5
    hs = np.convolve(h, k, mode='same')
    centers = EDGES[:-1] + 0.5
    sil = np.argmax(np.where((centers > -75) & (centers < -45), hs, -1))
    sp = np.argmax(np.where(centers > -30, hs, -1))
    seg = np.arange(sil, sp)
    return centers[seg[np.argmin(hs[seg])]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind in ['air_train', 'gen_test', 'gen_dev']:
        fs = files(kind)
        if not fs:
            print(kind, 'ファイルなし'); continue
        allv, floors, below = [], [], []
        for f in fs:
            x, sr = sf.read(f, dtype='float32')
            if x.ndim > 1:
                x = x.mean(axis=1)
            d = rel_db(x)
            allv.append(d)
            floors.append(np.percentile(d, 5))          # 発話ごとの「床」（下位 5% のフレーム）
            below.append(np.mean(d < -40))
        v = np.concatenate(allv)
        v = np.clip(v, EDGES[0], 0)
        h, _ = np.histogram(v, bins=EDGES)
        with open(OUT / f'hist_{kind}.csv', 'w', newline='') as fo:
            w = csv.writer(fo); w.writerow(['db_lo', 'db_hi', 'count'])
            for a, b, c in zip(EDGES[:-1], EDGES[1:], h):
                w.writerow([a, b, int(c)])
        q = np.percentile(v, [5, 10, 25, 50, 75, 90])
        r = dict(kind=kind, n_utt=len(fs), n_frames=len(v),
                 p05=round(q[0], 1), p10=round(q[1], 1), p25=round(q[2], 1), p50=round(q[3], 1),
                 p75=round(q[4], 1), p90=round(q[5], 1),
                 valley_db=round(valley(h), 1),
                 frac_below_40=round(float(np.mean(v < -40)), 4),
                 frac_below_30=round(float(np.mean(v < -30)), 4), frac_below_50=round(float(np.mean(v < -50)), 4),
                 utt_floor_median=round(float(np.median(floors)), 1),
                 utt_floor_p10=round(float(np.percentile(floors, 10)), 1),
                 utt_floor_p90=round(float(np.percentile(floors, 90)), 1),
                 utt_frac_below_40_median=round(float(np.median(below)), 4))
        rows.append(r)
        print(r, flush=True)
    with open(OUT / 'summary.csv', 'w', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('saved →', OUT)


if __name__ == '__main__':
    main()
