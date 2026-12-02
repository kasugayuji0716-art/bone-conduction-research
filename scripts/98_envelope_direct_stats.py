"""
スクリプト98: 包絡だけ・細部だけ・発話別EQ の直接比較（話者単位の Wilcoxon 符号順位検定、9 認識器で Holm 補正）

論文の表は、どれも生成×4 との比較だった。「包絡は有意、細部は有意でない」から「包絡は細部より効く」とは言えないので、
包絡だけを細部だけ・発話別EQ と直接比べる。検定と CER の計算は scripts/88 と同じ。
保存済みの認識結果（results/lambda_asr/hyp_*.csv）だけを使う。音声は読まないので、正解テキストは metadata_all.csv から取る。

使い方（GPU 不要、研究リポジトリの根で実行）
    BCR_DATASET=taps python3 scripts/98_envelope_direct_stats.py
出力: results/review_response/envelope_direct/stats_taps.csv（cer_variants_taps.csv は確認用）
"""

import csv
import os
import sys
from importlib import import_module
from pathlib import Path

os.environ.setdefault('BCR_DATASET', 'taps')
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR / 'scripts'))
s88 = import_module('88_review_stats')

META = BASE_DIR / 'data' / 'raw' / 'taps' / 'metadata_all.csv'


def load_refs(split):
    """音声の有無によらず、metadata から正解テキストを読む"""
    with open(META, encoding='utf-8') as f:
        return [dict(utt=f"{r['speaker_id']}_{r['sentence_id']}", spk=r['speaker_id'], text=r['text'])
                for r in csv.DictReader(f) if r['split'] == split]


def main():
    s88.s64.load_samples = load_refs
    s88.COMPARE = [('fm_avg4_dAG_fine', 'fm_avg4_dAG_env'),   # 細部だけ → 包絡だけ
                   ('fm_avg4_eqA_utt', 'fm_avg4_dAG_env'),    # 発話別EQ → 包絡だけ
                   ('fm_taps_avg4', 'fm_avg4_dAG_env')]       # 確認用: 論文の表と同じ p になること
    s88.CER_CONDS = ['fm_taps_avg4']
    s88.OUT = BASE_DIR / 'results' / 'review_response' / 'envelope_direct'
    s88.main()


if __name__ == '__main__':
    main()
