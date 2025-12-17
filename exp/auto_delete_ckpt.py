#!/usr/bin/env python3
"""
チェックポイント自動削除スクリプト

指定ディレクトリ内のチェックポイントファイルを監視し、
10000ステップごとのチェックポイント以外を自動削除します。

使用方法:
    python exp/auto_delete_ckpt.py --checkpoint-dir /path/to/checkpoints [--interval 60]

tmuxで実行する場合:
    tmux new-session -d -s ckpt_cleaner 'python exp/auto_delete_ckpt.py --checkpoint-dir /path/to/checkpoints'
"""

import argparse
import os
import re
import time
import glob
from pathlib import Path
from typing import List, Tuple
from datetime import datetime


def extract_step_from_filename(filename: str) -> int:
    """
    チェックポイントファイル名からステップ数を抽出
    
    Args:
        filename: チェックポイントファイル名（例: "0-20000.ckpt", "epoch=0-step=20000.ckpt"）
    
    Returns:
        ステップ数。抽出できない場合はNone
    """
    # パターン1: "0-20000.ckpt" 形式
    match = re.search(r'(\d+)-(\d+)\.ckpt$', filename)
    if match:
        return int(match.group(2))
    
    # パターン2: "epoch=0-step=20000.ckpt" 形式
    match = re.search(r'step=(\d+)', filename)
    if match:
        return int(match.group(1))
    
    # パターン3: "checkpoint-20000.ckpt" 形式
    match = re.search(r'checkpoint-(\d+)\.ckpt$', filename)
    if match:
        return int(match.group(1))
    
    return None


def is_keep_checkpoint(step: int, interval: int = 10000) -> bool:
    """
    チェックポイントを保持するかどうかを判定
    
    Args:
        step: ステップ数
        interval: 保持する間隔（デフォルト: 10000）
    
    Returns:
        保持する場合はTrue、削除する場合はFalse
    """
    # ステップ数が抽出できない場合は削除対象
    # （"last.ckpt" や "best.ckpt" は呼び出し側で別途保持対象として処理する）
    if step is None:
        return False

    # 0ステップのチェックポイントは常に保持
    if step == 0:
        return True
    
    # intervalの倍数かどうかをチェック
    return step % interval == 0


def find_checkpoint_files(checkpoint_dir: str) -> List[str]:
    """
    チェックポイントディレクトリ内のすべての.ckptファイルを検索
    
    Args:
        checkpoint_dir: チェックポイントディレクトリのパス
    
    Returns:
        チェックポイントファイルのパスのリスト
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return []
    
    # 再帰的に.ckptファイルを検索
    checkpoint_files = list(checkpoint_dir.rglob("*.ckpt"))
    return [str(f) for f in checkpoint_files]


def delete_checkpoints(checkpoint_dir: str, interval: int = 10000, dry_run: bool = False) -> List[Tuple[str, int]]:
    """
    チェックポイントファイルを削除
    
    Args:
        checkpoint_dir: チェックポイントディレクトリのパス
        interval: 保持する間隔（デフォルト: 10000）
        dry_run: Trueの場合、実際には削除せずに削除対象を返すだけ
    
    Returns:
        削除したファイルのパスとステップ数のタプルのリスト
    """
    checkpoint_files = find_checkpoint_files(checkpoint_dir)
    deleted_files = []
    
    for ckpt_path in checkpoint_files:
        filename = os.path.basename(ckpt_path)
        
        # "last.ckpt" と "best.ckpt" は常に保持
        if filename in ("last.ckpt", "best.ckpt"):
            continue

        step = extract_step_from_filename(filename)
        
        # ステップ数が抽出できない場合や、保持すべきチェックポイントの場合はスキップ
        if is_keep_checkpoint(step, interval):
            continue
        
        # 削除対象
        if dry_run:
            print(f"[DRY RUN] Would delete: {ckpt_path} (step={step})")
        else:
            try:
                os.remove(ckpt_path)
                deleted_files.append((ckpt_path, step))
                print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Deleted: {ckpt_path} (step={step})")
            except Exception as e:
                print(f"[ERROR] Failed to delete {ckpt_path}: {e}")
    
    return deleted_files


def main():
    parser = argparse.ArgumentParser(
        description="チェックポイント自動削除スクリプト",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
例:
    # 一度だけ実行（削除確認）
    python exp/auto_delete_ckpt.py --checkpoint-dir /path/to/checkpoints --dry-run
    
    # 実際に削除（一度だけ）
    python exp/auto_delete_ckpt.py --checkpoint-dir /path/to/checkpoints
    
    # 継続的に監視（60秒ごとにチェック）
    python exp/auto_delete_ckpt.py --checkpoint-dir /path/to/checkpoints --interval 60
    
    # tmuxでバックグラウンド実行
    tmux new-session -d -s ckpt_cleaner 'python exp/auto_delete_ckpt.py --checkpoint-dir /path/to/checkpoints --interval 60'
        """
    )
    
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="チェックポイントディレクトリのパス"
    )
    
    parser.add_argument(
        "--interval",
        type=int,
        default=0,
        help="チェック間隔（秒）。0の場合は一度だけ実行して終了"
    )
    
    parser.add_argument(
        "--keep-interval",
        type=int,
        default=10000,
        help="保持するチェックポイントの間隔（デフォルト: 10000）"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="実際には削除せず、削除対象を表示するだけ"
    )
    
    args = parser.parse_args()
    
    checkpoint_dir = os.path.abspath(args.checkpoint_dir)
    
    if not os.path.exists(checkpoint_dir):
        print(f"[ERROR] ディレクトリが存在しません: {checkpoint_dir}")
        return
    
    print(f"[INFO] チェックポイントディレクトリ: {checkpoint_dir}")
    print(f"[INFO] 保持間隔: {args.keep_interval}ステップごと")
    
    if args.dry_run:
        print("[INFO] DRY RUNモード: 実際には削除しません")
    
    if args.interval == 0:
        # 一度だけ実行
        print("[INFO] 一度だけ実行モード")
        deleted = delete_checkpoints(checkpoint_dir, args.keep_interval, args.dry_run)
        if not args.dry_run:
            print(f"[INFO] {len(deleted)}個のチェックポイントを削除しました")
    else:
        # 継続的に監視
        print(f"[INFO] 継続監視モード: {args.interval}秒ごとにチェック")
        print("[INFO] Ctrl+Cで終了")
        
        try:
            while True:
                deleted = delete_checkpoints(checkpoint_dir, args.keep_interval, args.dry_run)
                if deleted and not args.dry_run:
                    print(f"[INFO] {len(deleted)}個のチェックポイントを削除しました")
                elif not deleted:
                    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 削除対象のチェックポイントはありませんでした")
                
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n[INFO] 終了します")


if __name__ == "__main__":
    main()




