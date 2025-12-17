"""
閾値を使用してアンカー比率を計算するスクリプト

使用方法:
    python exp/check_anchor_ratio.py --threshold 3.72936 --num_samples 100000
"""

import argparse
import collections
import json
import os
import sys

import datasets
import numpy as np
import torch
import transformers
from tqdm import tqdm

# デフォルト設定
DEFAULT_CACHE_DIR = '/home_lab/b220083/PROJECT/datasets'
DEFAULT_TFIDF_STATS_PATH = '/home_lab/b220083/PROJECT/ADLM-Research/outputs/tf-idf/tf-idf_stats.json'
DEFAULT_TOKENIZER = 'gpt2'
DEFAULT_SEQ_LENGTH = 1024


def load_tfidf_stats(tfidf_stats_path):
    """TF-IDF統計ファイルを読み込む"""
    print(f'Loading TF-IDF stats from: {tfidf_stats_path}')
    with open(tfidf_stats_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # token_id -> IDF マッピング
    id_to_idf = {int(k): float(v) for k, v in data['id_to_idf'].items()}
    
    # TF-IDF統計量（正規化用）
    stats = data.get('statistics', {})
    raw_stats = stats.get('raw_scores', {})
    tfidf_mean = float(raw_stats.get('mean', 0.0))
    tfidf_std = float(raw_stats.get('std', 1.0)) if float(raw_stats.get('std', 0.0)) > 0 else 1.0
    
    print(f'  Vocabulary size: {len(id_to_idf):,}')
    print(f'  TF-IDF mean: {tfidf_mean:.6f}')
    print(f'  TF-IDF std: {tfidf_std:.6f}')
    
    return id_to_idf, tfidf_mean, tfidf_std


def compute_tfidf_scores(sequence, id_to_idf, tfidf_mean, tfidf_std, normalize=True):
    """
    シーケンスのTF-IDFスコアを計算（学習時と同じロジック）
    
    Args:
        sequence: list of token IDs
        id_to_idf: dict mapping token_id -> IDF score
        tfidf_mean: データセット全体のTF-IDF平均
        tfidf_std: データセット全体のTF-IDF標準偏差
        normalize: z-score正規化を適用するか
    
    Returns:
        numpy array of normalized TF-IDF scores
    """
    if len(sequence) == 0:
        return np.array([])
    
    # TF (Term Frequency)を計算
    token_counts = collections.Counter(sequence)
    total_tokens = sum(token_counts.values())
    
    # TF-IDFスコアを計算
    tfidf_scores = []
    for token_id in sequence:
        # TF = (token_count in sequence) / (total tokens in sequence)
        tf = token_counts[token_id] / total_tokens if total_tokens > 0 else 0.0
        
        # IDF = 事前計算済みのIDFスコア（なければ0）
        idf = id_to_idf.get(token_id, 0.0)
        
        # TF-IDF = TF * IDF
        tfidf = tf * idf
        tfidf_scores.append(tfidf)
    
    tfidf_scores = np.array(tfidf_scores, dtype=np.float32)
    
    # z-score正規化
    if normalize:
        tfidf_scores = (tfidf_scores - tfidf_mean) / (tfidf_std + 1e-8)
    
    return tfidf_scores


def compute_anchor_ratio(dataset, tokenizer, id_to_idf, tfidf_mean, tfidf_std, 
                        threshold, num_samples, seq_length):
    """
    データセットの一部を使ってアンカー比率を計算
    
    Args:
        dataset: HuggingFace dataset
        tokenizer: tokenizer
        id_to_idf: token_id -> IDF mapping
        tfidf_mean: TF-IDF mean
        tfidf_std: TF-IDF std
        threshold: 閾値（正規化後のスコア）
        num_samples: 計算に使うサンプル数
        seq_length: シーケンス長
    
    Returns:
        anchor_ratio: アンカートークンの割合
        total_tokens: 総トークン数
        anchor_tokens: アンカートークン数
    """
    print(f'\n=== Computing Anchor Ratio ===')
    print(f'Threshold: {threshold:.6f} (normalized z-score)')
    print(f'Number of samples: {num_samples:,}')
    print(f'Sequence length: {seq_length}')
    
    total_tokens = 0
    anchor_tokens = 0
    num_sequences = 0
    
    # データセットの先頭num_samples件を処理
    sample_count = min(num_samples, len(dataset))
    
    for i in tqdm(range(sample_count), desc='Processing sequences'):
        text = dataset[i]['text']
        
        # トークン化
        token_ids = tokenizer.encode(text, add_special_tokens=False, max_length=seq_length, truncation=True)
        
        if len(token_ids) == 0:
            continue
        
        # TF-IDFスコアを計算（正規化済み）
        tfidf_scores = compute_tfidf_scores(token_ids, id_to_idf, tfidf_mean, tfidf_std, normalize=True)
        
        # 閾値でアンカー判定
        is_anchor = (tfidf_scores >= threshold)
        
        total_tokens += len(token_ids)
        anchor_tokens += is_anchor.sum().item()
        num_sequences += 1
    
    anchor_ratio = anchor_tokens / total_tokens if total_tokens > 0 else 0.0
    
    print(f'\n=== Results ===')
    print(f'Total sequences processed: {num_sequences:,}')
    print(f'Total tokens: {total_tokens:,}')
    print(f'Anchor tokens: {anchor_tokens:,}')
    print(f'Anchor ratio: {anchor_ratio:.4%} ({anchor_ratio * 100:.2f}%)')
    
    return anchor_ratio, total_tokens, anchor_tokens


def main():
    parser = argparse.ArgumentParser(description='Compute anchor ratio for a given TF-IDF threshold')
    parser.add_argument('--threshold', type=float, required=True,
                       help='TF-IDF threshold (normalized z-score)')
    parser.add_argument('--num-samples', type=int, default=100000,
                       help='Number of samples to use for computation (default: 100000)')
    parser.add_argument('--tfidf-stats', type=str, default=DEFAULT_TFIDF_STATS_PATH,
                       help='Path to TF-IDF stats JSON file')
    parser.add_argument('--dataset', type=str, default='openwebtext',
                       help='Dataset name')
    parser.add_argument('--split', type=str, default='train[:-100000]',
                       help='Dataset split')
    parser.add_argument('--cache-dir', type=str, default=DEFAULT_CACHE_DIR,
                       help='Cache directory for datasets')
    parser.add_argument('--tokenizer', type=str, default=DEFAULT_TOKENIZER,
                       help='Tokenizer name')
    parser.add_argument('--seq-length', type=int, default=DEFAULT_SEQ_LENGTH,
                       help='Sequence length')
    
    args = parser.parse_args()
    
    print('=' * 70)
    print('Anchor Ratio Calculator')
    print('=' * 70)
    print(f'Threshold: {args.threshold:.6f}')
    print(f'Number of samples: {args.num_samples:,}')
    print(f'Dataset: {args.dataset} (split: {args.split})')
    print('=' * 70)
    
    # TF-IDF統計を読み込む
    if not os.path.exists(args.tfidf_stats):
        print(f'Error: TF-IDF stats file not found: {args.tfidf_stats}')
        sys.exit(1)
    
    id_to_idf, tfidf_mean, tfidf_std = load_tfidf_stats(args.tfidf_stats)
    
    # トークナイザーを読み込む
    print(f'\nLoading tokenizer: {args.tokenizer}')
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.tokenizer)
    
    # データセットを読み込む
    print(f'\nLoading dataset: {args.dataset} (split: {args.split})')
    dataset = datasets.load_dataset(
        args.dataset,
        split=args.split,
        cache_dir=args.cache_dir,
        streaming=False,
        trust_remote_code=True,
    )
    print(f'Dataset size: {len(dataset):,} examples')
    
    # アンカー比率を計算
    anchor_ratio, total_tokens, anchor_tokens = compute_anchor_ratio(
        dataset, tokenizer, id_to_idf, tfidf_mean, tfidf_std,
        args.threshold, args.num_samples, args.seq_length
    )
    
    print('\n' + '=' * 70)
    print('Summary')
    print('=' * 70)
    print(f'Threshold (z-score): {args.threshold:.6f}')
    print(f'Anchor ratio: {anchor_ratio:.4%} ({anchor_ratio * 100:.2f}%)')
    print(f'This means approximately {anchor_ratio * 100:.2f}% of tokens are')
    print(f'identified as anchor tokens at this threshold.')
    print('=' * 70)
    
    # 解釈のヒント
    if anchor_ratio < 0.001:
        print('\n⚠️  WARNING: Anchor ratio is very low (< 0.1%)')
        print('   The threshold may be too high, which could make')
        print('   the anchor loss less effective.')
    elif anchor_ratio < 0.01:
        print('\n⚠️  NOTE: Anchor ratio is low (< 1%)')
        print('   This is a very selective threshold.')
    elif anchor_ratio > 0.5:
        print('\n⚠️  NOTE: Anchor ratio is high (> 50%)')
        print('   The threshold may be too low.')
    else:
        print('\n✓ Anchor ratio seems reasonable.')


if __name__ == '__main__':
    main()

