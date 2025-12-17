import collections
import json
import math
import os
import time
from datetime import datetime
from functools import partial
from multiprocessing import Pool, cpu_count, current_process
from typing import Dict, Iterable, List, Tuple

import datasets
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import transformers
from tqdm import tqdm


CACHE_DIR = '/home_lab/b220083/PROJECT/datasets'
DATASET_NAME = 'openwebtext'
DATASET_SPLIT = 'train[:-100000]'  # Exclude last 100k as in dataloader.py
OUTPUT_DIR = '/home_lab/b220083/PROJECT/ADLM-Research/outputs/tf-idf'
OUTPUT_PATH = OUTPUT_DIR + '/tf-idf_stats.json'
TFIDF_NORM_STATS_PATH = OUTPUT_DIR + '/tfidf_norm_stats.json'
VALIDATION_OUTPUT_PATH = OUTPUT_DIR + '/tf-idf_validation.json'
VALIDATION_MATRIX_PATH = OUTPUT_DIR + '/tf-idf_validation_matrix.txt'

# TF-IDF Vocabulary Selection Parameters
# MAX_FEATURES: Maximum vocabulary size. Larger = more tokens but higher computation cost.
#   Recommendation: 50k-200k for large datasets. 100k is a good balance.
MAX_FEATURES = 100_000

# NGRAM_RANGE: Token n-gram range. (1,1) = unigrams only, (1,2) = unigrams + bigrams.
#   Recommendation: (1,1) for most cases. Bigrams increase vocabulary size significantly.
NGRAM_RANGE = (1, 1)

# MIN_DF: Minimum document frequency. Tokens appearing in fewer documents are excluded.
#   If < 1.0: treated as proportion of total documents
#   If >= 1.0: treated as absolute count
#   Recommendation: 5-10 for large datasets (removes typos/rare terms)
MIN_DF = 5

# MAX_DF: Maximum document frequency. Tokens appearing in too many documents are excluded.
#   If <= 1.0: treated as proportion of total documents
#   If > 1.0: treated as absolute count
#   Recommendation: 0.2-0.5 (removes common stopwords like "the", "a", "is")
MAX_DF = 0.2

# Display Parameters
TOP_K_PRINT = 15  # Number of top tokens to print

# Performance Parameters
NUM_WORKERS = cpu_count()  # Use all available cores for maximum speed
BATCH_SIZE = 5000  # Larger batches for better cache efficiency and less overhead
# Note: Increase BATCH_SIZE if you have more RAM (e.g., 10000 for 32GB+ RAM)

# Percentile Parameters
# PERCENTILE_POINTS: Percentiles to compute (0.01% steps for high resolution)
#   This allows flexible threshold selection without recomputation.
PERCENTILE_STEP = 0.01
PERCENTILE_POINTS = np.round(
    np.arange(PERCENTILE_STEP, 100.0, PERCENTILE_STEP),
    4).tolist()

# DEFAULT_THRESHOLD_PERCENTILE: Default threshold for sample scoring (optional, can be overridden)
#   Note: All percentiles are computed and saved, so this is just for display/sample scoring.
DEFAULT_THRESHOLD_PERCENTILE = 90

TOKENIZER_NAME = 'gpt2'

SAMPLE = (
    "Photosynthesis is one of the most fundamental processes on Earth, serving as the primary engine for life. "
    "Through this mechanism, plants, algae, and certain bacteria convert sunlight, water, and carbon dioxide into glucose and oxygen. "
    "This process not only provides the energy required for growth but also releases the oxygen that almost all living creatures need to survive. "
    "However, this delicate biological balance is currently under threat. In recent decades, human activities such as burning fossil fuels and deforestation have significantly increased the amount of carbon dioxide in the atmosphere. "
    "While plants naturally absorb carbon dioxide, they cannot keep up with the rapid rate of modern emissions. "
    "When forests are destroyed, we lose a critical carbon sink, leading to higher concentrations of greenhouse gases. "
    "This imbalance accelerates global warming, causing more frequent extreme weather events and rising sea levels. "
    "Understanding the science of photosynthesis reminds us that nature is a connected system. "
    "To protect our future, we must not only reduce emissions but also preserve the green ecosystems that regulate our planet's atmosphere."
)


def load_cached_dataset():
    """
    Load dataset from cache, matching dataloader.py behavior.

    Note: With streaming=False, Hugging Face Datasets loads the full dataset
    into memory. For OpenWebText (~7.9M examples), this requires significant RAM
    but ensures all data is processed accurately. The split='train[:-100000]'
    excludes the last 100k examples as used in training.
    """
    dataset = datasets.load_dataset(
        DATASET_NAME,
        split=DATASET_SPLIT,
        cache_dir=CACHE_DIR,
        streaming=False,  # Load full dataset from cache (not streaming)
        trust_remote_code=True,
    )
    total_examples = len(dataset)
    print(f'Loaded dataset from cache: {total_examples:,} examples')
    print(f'  (Expected: ~7,813,769 examples = 8,013,769 - 100,000)')
    return dataset


def iter_texts(dataset) -> Iterable[str]:
    """Yield texts from cached dataset."""
    for example in dataset:
        yield example['text']


def get_batch_from_dataset(dataset, batch_idx, batch_size):
    """Get a batch directly from dataset using slicing (memory efficient)."""
    start_idx = batch_idx * batch_size
    end_idx = min(start_idx + batch_size, len(dataset))
    # HuggingFace datasets return a dict with column names as keys when sliced
    # e.g., {'text': ['text1', 'text2', ...]}
    batch_dict = dataset[start_idx:end_idx]
    # Extract 'text' column which is a list of strings
    return batch_dict['text']


# Global caches per worker (initialized once per worker for maximum speed)
_worker_analyzer_cache = None
_worker_dataset_cache = None

def _get_analyzer(analyzer_params):
    """Get or create analyzer (cached per worker for speed)."""
    global _worker_analyzer_cache
    if _worker_analyzer_cache is None:
        vectorizer = TfidfVectorizer(
            lowercase=analyzer_params['lowercase'],
            ngram_range=analyzer_params['ngram_range'],
            token_pattern=analyzer_params['token_pattern'],
            strip_accents=analyzer_params['strip_accents'],
        )
        _worker_analyzer_cache = vectorizer.build_analyzer()
    return _worker_analyzer_cache

def _get_dataset(dataset_info):
    """Get or create dataset (cached per worker to avoid repeated loading)."""
    global _worker_dataset_cache
    cache_key = (dataset_info['name'], dataset_info['split'], dataset_info['cache_dir'])
    if _worker_dataset_cache is None or _worker_dataset_cache[0] != cache_key:
        dataset = datasets.load_dataset(
            dataset_info['name'],
            split=dataset_info['split'],
            cache_dir=dataset_info['cache_dir'],
            streaming=False,
            trust_remote_code=True,
        )
        _worker_dataset_cache = (cache_key, dataset)
    return _worker_dataset_cache[1]

def process_batch_first_pass(args):
    """Process a batch of texts for first pass (optimized for speed)."""
    dataset_info, analyzer_params, batch_idx = args
    
    # Get process ID for debugging
    process_id = current_process().pid
    
    # Use cached dataset (loaded once per worker)
    dataset = _get_dataset(dataset_info)
    texts_batch = get_batch_from_dataset(dataset, batch_idx, dataset_info['batch_size'])
    
    # Use cached analyzer (created once per worker)
    analyzer = _get_analyzer(analyzer_params)
    
    # Use dict instead of Counter for better performance
    term_counts = {}
    doc_freq_set = set()  # Track unique tokens per document
    doc_freq = {}
    count = 0
    
    start_time = time.time()
    for text in texts_batch:
        count += 1
        # Tokenize (avoid list() if possible, but analyzer returns list)
        tokens = analyzer(text)
        if not tokens:
            continue
        
        # Update term counts (faster than Counter.update)
        for token in tokens:
            term_counts[token] = term_counts.get(token, 0) + 1
        
        # Track document frequency (use set for O(1) lookup)
        unique_tokens = set(tokens)
        for token in unique_tokens:
            doc_freq[token] = doc_freq.get(token, 0) + 1
    
    elapsed = time.time() - start_time
    
    return term_counts, doc_freq, count, process_id, elapsed


def first_pass(analyzer, dataset) -> Tuple[collections.Counter, collections.Counter, int]:
    """Collect term counts and doc frequencies over first pass (parallelized)."""
    dataset_size = len(dataset)
    
    # Calculate total batches without loading all data into memory
    total_batches = (dataset_size + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f'\n=== First Pass: Document Statistics ===')
    print(f'Total documents: {dataset_size:,}')
    print(f'Batch size: {BATCH_SIZE:,} documents per batch')
    print(f'Total batches: {total_batches:,}')
    print(f'Number of workers: {NUM_WORKERS}')
    print(f'🚀 Starting parallel processing with {NUM_WORKERS} processes...')
    print(f'💡 Using memory-efficient batch loading (no pre-loading of all data)\n')
    
    # Prepare arguments for parallel processing
    # Pass dataset info and batch indices instead of actual batches
    # This avoids loading all data into memory upfront
    analyzer_params = {
        'lowercase': True,
        'ngram_range': NGRAM_RANGE,
        'token_pattern': r'(?u)\b\w+\b',
        'strip_accents': 'unicode',
    }
    
    # Create batch indices instead of loading all batches
    batch_indices = list(range(total_batches))
    
    # Prepare dataset info for workers (lightweight, pickle-friendly)
    dataset_info = {
        'name': DATASET_NAME,
        'split': DATASET_SPLIT,
        'cache_dir': CACHE_DIR,
        'batch_size': BATCH_SIZE,
    }
    
    # Create args list with dataset info and batch indices (not actual data)
    args_list = [(dataset_info, analyzer_params, batch_idx) for batch_idx in batch_indices]
    
    # Parallel processing with detailed progress tracking
    term_counts = collections.Counter()
    doc_freq = collections.Counter()
    total_docs = 0
    process_ids = set()
    total_elapsed = 0.0
    
    start_time = time.time()
    with Pool(processes=NUM_WORKERS) as pool:
        # Use imap_unordered for better progress visibility
        results = []
        desc_text = f'First pass ({NUM_WORKERS} processes)'
        with tqdm(total=total_batches, desc=desc_text, unit='batch', 
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
            for result in pool.imap_unordered(process_batch_first_pass, args_list):
                batch_term_counts, batch_doc_freq, batch_count, proc_id, elapsed = result
                term_counts.update(batch_term_counts)
                doc_freq.update(batch_doc_freq)
                total_docs += batch_count
                process_ids.add(proc_id)
                total_elapsed += elapsed
                # Update progress bar description with current process count
                current_process_count = len(process_ids)
                pbar.set_description(f'First pass ({current_process_count}/{NUM_WORKERS} processes)')
                pbar.update(1)
    
    total_time = time.time() - start_time
    
    # Print summary
    num_processes_used = len(process_ids)
    print(f'\nFirst pass complete!')
    print(f'  Total documents processed: {total_docs:,}')
    print(f'  📊 Processes used: {num_processes_used} out of {NUM_WORKERS} requested')
    if num_processes_used > 1:
        print(f'  ✓ Parallel processing: {num_processes_used} processes were active')
    else:
        print(f'  ⚠ Single process mode: Only 1 process was used')
    print(f'  Process IDs: {sorted(process_ids)}')
    print(f'  Total processing time: {total_time:.2f} seconds')
    print(f'  Average time per batch: {total_time/total_batches:.3f} seconds')
    print(f'  Processing rate: {total_docs/total_time:.0f} documents/second')
    
    if num_processes_used < NUM_WORKERS:
        print(f'\n  ⚠ WARNING: Only {num_processes_used} process(es) were used, expected {NUM_WORKERS}')
        print(f'  This may indicate that multiprocessing is not working correctly.')
        print(f'  Possible reasons:')
        print(f'    - System has fewer CPU cores than expected')
        print(f'    - Multiprocessing is disabled or not available')
    else:
        print(f'\n  ✓ Multiprocessing confirmed: All {num_processes_used} processes were active')
    
    return term_counts, doc_freq, total_docs


def compute_df_bounds(total_docs: int) -> Tuple[int, int]:
    if MIN_DF < 1:
        min_df = math.ceil(MIN_DF * total_docs)
    else:
        min_df = int(MIN_DF)
    if MAX_DF <= 1:
        max_df = math.floor(MAX_DF * total_docs)
    else:
        max_df = int(MAX_DF)
    max_df = max(max_df, min_df)
    return min_df, max_df


def print_distribution_stats(raw_scores, normalized_scores, feature_names, num_bins=50):
    """Print detailed distribution statistics for raw and normalized scores."""
    print(f'\n{"=" * 70}')
    print(f'DISTRIBUTION ANALYSIS: Raw vs Normalized TF-IDF Scores')
    print(f'{"=" * 70}')
    
    # Raw scores distribution
    print(f'\n📊 Raw TF-IDF Scores Distribution:')
    raw_min, raw_max = raw_scores.min(), raw_scores.max()
    raw_mean, raw_std = raw_scores.mean(), raw_scores.std()
    raw_median = np.median(raw_scores)
    
    print(f'  Range: [{raw_min:.6f}, {raw_max:.6f}]')
    print(f'  Mean: {raw_mean:.6f}')
    print(f'  Median: {raw_median:.6f}')
    print(f'  Std: {raw_std:.6f}')
    print(f'  Coefficient of Variation: {raw_std/raw_mean:.2f}')
    
    # Percentiles for raw scores
    raw_percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    print(f'\n  Percentiles:')
    for p in raw_percentiles:
        val = np.percentile(raw_scores, p)
        print(f'    {p:>3}th: {val:.6f}')
    
    # Histogram for raw scores
    print(f'\n  Histogram (log scale, {num_bins} bins):')
    raw_log = np.log10(raw_scores + 1e-10)  # Add small value to avoid log(0)
    raw_hist, raw_bins = np.histogram(raw_log, bins=num_bins)
    raw_bin_centers = (raw_bins[:-1] + raw_bins[1:]) / 2
    max_count = raw_hist.max()
    for i, (center, count) in enumerate(zip(raw_bin_centers, raw_hist)):
        if i % max(1, num_bins // 20) == 0 or count > 0:  # Show every 5% or non-zero bins
            bar_length = int(50 * count / max_count) if max_count > 0 else 0
            bar = '█' * bar_length
            print(f'    [{10**center:.2e}, {10**(raw_bins[i+1]):.2e}): {bar} {count:,}')
    
    # Normalized scores distribution
    print(f'\n📊 Softmax-Normalized TF-IDF Scores Distribution:')
    norm_min, norm_max = normalized_scores.min(), normalized_scores.max()
    norm_mean, norm_std = normalized_scores.mean(), normalized_scores.std()
    norm_median = np.median(normalized_scores)
    
    print(f'  Range: [{norm_min:.10f}, {norm_max:.10f}]')
    print(f'  Mean: {norm_mean:.10f} (expected: ~{1/len(normalized_scores):.10f})')
    print(f'  Median: {norm_median:.10f}')
    print(f'  Std: {norm_std:.10f}')
    print(f'  Coefficient of Variation: {norm_std/norm_mean:.2f}')
    
    # Percentiles for normalized scores
    print(f'\n  Percentiles:')
    for p in raw_percentiles:
        val = np.percentile(normalized_scores, p)
        print(f'    {p:>3}th: {val:.10f}')
    
    # Histogram for normalized scores
    print(f'\n  Histogram (log scale, {num_bins} bins):')
    norm_log = np.log10(normalized_scores + 1e-15)  # Add very small value
    norm_hist, norm_bins = np.histogram(norm_log, bins=num_bins)
    norm_bin_centers = (norm_bins[:-1] + norm_bins[1:]) / 2
    max_count = norm_hist.max()
    for i, (center, count) in enumerate(zip(norm_bin_centers, norm_hist)):
        if i % max(1, num_bins // 20) == 0 or count > 0:  # Show every 5% or non-zero bins
            bar_length = int(50 * count / max_count) if max_count > 0 else 0
            bar = '█' * bar_length
            print(f'    [{10**center:.2e}, {10**(norm_bins[i+1]):.2e}): {bar} {count:,}')
    
    # Comparison
    print(f'\n📈 Distribution Comparison:')
    print(f'  Raw scores span: {raw_max/raw_min:.2e}x')
    print(f'  Normalized scores span: {norm_max/norm_min:.2e}x')
    print(f'  Raw std/mean ratio: {raw_std/raw_mean:.2f}')
    print(f'  Normalized std/mean ratio: {norm_std/norm_mean:.2f}')
    
    # Top tokens comparison
    print(f'\n🔝 Top 10 Tokens Comparison:')
    raw_top_indices = raw_scores.argsort()[::-1][:10]
    norm_top_indices = normalized_scores.argsort()[::-1][:10]
    
    print(f'  {"Rank":<6} {"Token":<20} {"Raw Score":<15} {"Normalized Score":<20}')
    print(f'  {"-" * 65}')
    for rank in range(10):
        raw_idx = raw_top_indices[rank]
        norm_idx = norm_top_indices[rank]
        raw_token = feature_names[raw_idx]
        norm_token = feature_names[norm_idx]
        print(f'  {rank+1:<6} {raw_token:<20} {raw_scores[raw_idx]:<15.6f} {normalized_scores[norm_idx]:<20.10f}')
        if raw_token != norm_token:
            print(f'         (norm top {rank+1}: {norm_token})')
    
    print(f'\n{"=" * 70}\n')


def print_vocabulary_statistics(term_counts, doc_freq, total_docs):
    """Print statistics to help with parameter selection."""
    min_df, max_df = compute_df_bounds(total_docs)
    all_tokens = len(doc_freq)
    filtered_tokens = sum(1 for df in doc_freq.values() if min_df <= df <= max_df)

    print(f'\nVocabulary Selection Statistics:')
    print(f'  Total unique tokens: {all_tokens:,}')
    print(f'  Tokens after MIN_DF={MIN_DF} and MAX_DF={MAX_DF} filtering: {filtered_tokens:,}')
    print(f'    (MIN_DF threshold: {min_df} docs, MAX_DF threshold: {max_df} docs)')
    print(f'  MAX_FEATURES limit: {MAX_FEATURES:,}')
    print(f'  Final vocabulary size: {min(filtered_tokens, MAX_FEATURES):,}')

    # Show distribution of document frequencies
    df_values = np.array(list(doc_freq.values()))
    print(f'\nDocument Frequency Distribution:')
    print(f'  Min DF: {df_values.min():,}')
    print(f'  25th percentile: {np.percentile(df_values, 25):.0f}')
    print(f'  Median DF: {np.percentile(df_values, 50):.0f}')
    print(f'  75th percentile: {np.percentile(df_values, 75):.0f}')
    print(f'  Max DF: {df_values.max():,}')
    print(f'  Mean DF: {df_values.mean():.1f}')


def select_vocabulary(term_counts, doc_freq, total_docs):
    min_df, max_df = compute_df_bounds(total_docs)
    filtered = [
        (token, term_counts[token])
        for token, df in doc_freq.items()
        if min_df <= df <= max_df
    ]
    filtered.sort(key=lambda x: x[1], reverse=True)
    vocab_tokens = [token for token, _ in filtered[:MAX_FEATURES]]
    vocab = {token: idx for idx, token in enumerate(vocab_tokens)}
    print(f'\nSelected vocabulary size: {len(vocab):,} tokens')
    return vocab


def compute_idf(doc_freq: Dict[str, int], vocab: Dict[str, int], total_docs: int):
    """Compute IDF scores (vectorized for speed)."""
    idf = np.zeros(len(vocab))
    vocab_tokens = list(vocab.keys())
    vocab_indices = np.array([vocab[token] for token in vocab_tokens])
    doc_freqs = np.array([doc_freq[token] for token in vocab_tokens])
    
    # Vectorized IDF computation: log((1 + total_docs) / (1 + df)) + 1
    idf[vocab_indices] = np.log((1 + total_docs) / (1 + doc_freqs)) + 1
    return idf


def process_batch_second_pass(args):
    """Process a batch of texts for second pass (optimized for speed)."""
    dataset_info, analyzer_params, vocab, idf, batch_idx = args
    
    # Get process ID for debugging
    process_id = current_process().pid
    
    # Use cached dataset (loaded once per worker)
    dataset = _get_dataset(dataset_info)
    texts_batch = get_batch_from_dataset(dataset, batch_idx, dataset_info['batch_size'])
    
    # Use cached analyzer (created once per worker)
    analyzer = _get_analyzer(analyzer_params)
    
    # Pre-allocate arrays for better performance
    vocab_size = len(vocab)
    tfidf_sums = np.zeros(vocab_size, dtype=np.float64)
    count = 0
    
    start_time = time.time()
    # Optimized processing loop
    for text in texts_batch:
        count += 1
        tokens = analyzer(text)  # analyzer already returns list
        if not tokens:
            continue
        
        # Filter tokens in vocab and count (optimized)
        token_counts = {}
        vocab_get = vocab.get  # Cache method lookup
        for token in tokens:
            idx = vocab_get(token)
            if idx is not None:
                token_counts[idx] = token_counts.get(idx, 0) + 1
        
        if not token_counts:
            continue
        
        # Vectorized TF-IDF computation (optimized)
        indices = np.fromiter(token_counts.keys(), dtype=np.int32, count=len(token_counts))
        counts_array = np.fromiter(token_counts.values(), dtype=np.int32, count=len(token_counts))
        tfidf_vals = counts_array.astype(np.float64) * idf[indices]
        
        # L2 normalization (optimized)
        norm = np.linalg.norm(tfidf_vals)
        if norm > 0:
            tfidf_sums[indices] += tfidf_vals / norm
    
    elapsed = time.time() - start_time
    
    return tfidf_sums, count, process_id, elapsed


def second_pass(analyzer, vocab, idf, dataset):
    """Compute TF-IDF scores and accumulate mean scores (parallelized and vectorized)."""
    dataset_size = len(dataset)
    
    # Calculate total batches without loading all data into memory
    total_batches = (dataset_size + BATCH_SIZE - 1) // BATCH_SIZE
    
    print(f'\n=== Second Pass: TF-IDF Accumulation ===')
    print(f'Total documents: {dataset_size:,}')
    print(f'Batch size: {BATCH_SIZE:,} documents per batch')
    print(f'Total batches: {total_batches:,}')
    print(f'Number of workers: {NUM_WORKERS}')
    print(f'Vocabulary size: {len(vocab):,}')
    print(f'🚀 Starting parallel processing with {NUM_WORKERS} processes...')
    print(f'💡 Using memory-efficient batch loading (no pre-loading of all data)\n')
    
    # Prepare arguments for parallel processing
    # Pass dataset info and batch indices instead of actual batches
    # This avoids loading all data into memory upfront
    analyzer_params = {
        'lowercase': True,
        'ngram_range': NGRAM_RANGE,
        'token_pattern': r'(?u)\b\w+\b',
        'strip_accents': 'unicode',
    }
    
    # Prepare dataset info for workers (lightweight, pickle-friendly)
    dataset_info = {
        'name': DATASET_NAME,
        'split': DATASET_SPLIT,
        'cache_dir': CACHE_DIR,
        'batch_size': BATCH_SIZE,
    }
    
    # Create batch indices instead of loading all batches
    batch_indices = list(range(total_batches))
    args_list = [(dataset_info, analyzer_params, vocab, idf, batch_idx) for batch_idx in batch_indices]
    
    # Parallel processing with detailed progress tracking
    tfidf_sums = np.zeros(len(vocab))
    total_docs = 0
    process_ids = set()
    total_elapsed = 0.0
    
    start_time = time.time()
    with Pool(processes=NUM_WORKERS) as pool:
        # Use imap_unordered for better progress visibility
        results = []
        desc_text = f'Second pass ({NUM_WORKERS} processes)'
        with tqdm(total=total_batches, desc=desc_text, unit='batch',
                  bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
            for result in pool.imap_unordered(process_batch_second_pass, args_list):
                batch_tfidf_sums, batch_count, proc_id, elapsed = result
                tfidf_sums += batch_tfidf_sums
                total_docs += batch_count
                process_ids.add(proc_id)
                total_elapsed += elapsed
                # Update progress bar description with current process count
                current_process_count = len(process_ids)
                pbar.set_description(f'Second pass ({current_process_count}/{NUM_WORKERS} processes)')
                pbar.update(1)
    
    total_time = time.time() - start_time
    
    # Print summary
    num_processes_used = len(process_ids)
    print(f'\nSecond pass complete!')
    print(f'  Total documents processed: {total_docs:,}')
    print(f'  📊 Processes used: {num_processes_used} out of {NUM_WORKERS} requested')
    if num_processes_used > 1:
        print(f'  ✓ Parallel processing: {num_processes_used} processes were active')
    else:
        print(f'  ⚠ Single process mode: Only 1 process was used')
    print(f'  Process IDs: {sorted(process_ids)}')
    print(f'  Total processing time: {total_time:.2f} seconds')
    print(f'  Average time per batch: {total_time/total_batches:.3f} seconds')
    print(f'  Processing rate: {total_docs/total_time:.0f} documents/second')
    
    if num_processes_used < NUM_WORKERS:
        print(f'\n  ⚠ WARNING: Only {num_processes_used} process(es) were used, expected {NUM_WORKERS}')
        print(f'  This may indicate that multiprocessing is not working correctly.')
        print(f'  Possible reasons:')
        print(f'    - System has fewer CPU cores than expected')
        print(f'    - Multiprocessing is disabled or not available')
    else:
        print(f'\n  ✓ Multiprocessing confirmed: All {num_processes_used} processes were active')

    return tfidf_sums / max(total_docs, 1)


def map_tokens_to_ids(tokens: List[str]) -> dict:
    """Map TF-IDF tokens to GPT-2 tokenizer IDs."""
    tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    token_to_id = {}
    for token in tqdm(tokens, desc='Mapping tokens to IDs'):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id != tokenizer.unk_token_id:
            token_to_id[token] = int(token_id)
    return token_to_id


def score_sample_global(tfidf_stats_path, sample_text, percentile=90, verbose=False):
    """
    Score sample using pre-computed global TF-IDF scores from JSON.
    This matches the approach used in training (adlm_diffusion.py).
    
    Returns:
        dict with keys: percentile, threshold_value, tokens (list), important_count, total_count
    """
    # Load pre-computed TF-IDF statistics
    with open(tfidf_stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)
    
    # Use raw scores for thresholding (percentile_table is based on raw scores)
    token_scores_raw = stats.get('token_scores_raw', {})
    token_scores = stats.get('token_scores', {})  # normalized scores (for reference)
    token_to_id = stats['token_to_id']    # token -> GPT-2 token ID
    percentile_table = stats['percentile_table']
    
    # Determine which scores to use for thresholding
    # Prefer raw_scores if available (better for thresholding)
    # Fall back to normalized scores if raw_scores not available
    if token_scores_raw:
        scores_for_thresholding = token_scores_raw
        score_type = 'raw'
    else:
        scores_for_thresholding = token_scores
        score_type = 'normalized'
        print(f'\n⚠ WARNING: Using normalized scores for thresholding (raw scores not available)')
        print(f'  This may not work well due to narrow distribution range.')
    
    # Get threshold value from percentile_table (based on raw scores)
    threshold_key = str(percentile)
    if threshold_key not in percentile_table:
        # Find closest percentile
        available_percentiles = sorted([float(k) for k in percentile_table.keys()])
        closest = min(available_percentiles, key=lambda x: abs(x - percentile))
        threshold_value = percentile_table[str(closest)]
        actual_percentile = closest
    else:
        threshold_value = percentile_table[threshold_key]
        actual_percentile = percentile
    
    if verbose:
        print(f'\n=== Global TF-IDF Scoring (using {actual_percentile}th percentile) ===')
        print(f'  Score type: {score_type} TF-IDF scores')
        print(f'  Threshold value: {threshold_value:.6f}')
        if score_type == 'normalized':
            print(f'  ⚠ WARNING: Using normalized scores may not work well for thresholding!')
    
    # Tokenize sample text using GPT-2 tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    token_ids = tokenizer.encode(sample_text, add_special_tokens=False)
    
    # Create reverse mapping: token_id -> token_name (for TF-IDF lookup)
    # Note: GPT-2 uses subword tokenization, so one word may map to multiple token IDs
    id_to_token = {v: k for k, v in token_to_id.items()}
    
    if verbose:
        print(f'\nSample text token importance (global TF-IDF scores):')
        print(f'  Text: {sample_text[:80]}...')
        print(f'\n  Token ID | Decoded Token      | TF-IDF Token    | Global TF-IDF | Important?')
        print(f'  {"-" * 75}')
    
    tokens_info = []
    important_count = 0
    
    for token_id in token_ids:
        # Get token string from tokenizer (may be subword like "open" or "ai")
        decoded_token = tokenizer.decode([token_id]).strip()
        
        # Try direct lookup: token_id -> TF-IDF token name
        tfidf_token = id_to_token.get(token_id, None)
        
        # If not found, try to match decoded token with TF-IDF vocabulary
        # (handles case where GPT-2 splits words into subwords)
        if not tfidf_token:
            # Normalize decoded token (lowercase, remove spaces)
            normalized = decoded_token.lower().strip()
            if normalized in scores_for_thresholding:
                tfidf_token = normalized
        
        token_info = {
            'token_id': int(token_id),
            'decoded_token': decoded_token,
            'tfidf_token': tfidf_token if tfidf_token else None,
            'global_tfidf_score': None,
            'is_important': False,
            'in_vocab': False
        }
        
        if tfidf_token and tfidf_token in scores_for_thresholding:
            global_score = scores_for_thresholding[tfidf_token]
            is_important = global_score >= threshold_value
            token_info['global_tfidf_score'] = float(global_score)
            token_info['is_important'] = is_important
            token_info['in_vocab'] = True
            
            if is_important:
                important_count += 1
            
            if verbose:
                status = "YES" if is_important else "no"
                print(f'  {token_id:8d} | {decoded_token:<18s} | {tfidf_token:<15s} | {global_score:13.6f} | {status}')
        else:
            if verbose:
                print(f'  {token_id:8d} | {decoded_token:<18s} | {"N/A":<15s} | {"N/A":<13s} | no (not in vocab)')
        
        tokens_info.append(token_info)
    
    if verbose:
        print(f'\n  Summary: {important_count}/{len(token_ids)} tokens marked as important')
    
    return {
        'percentile': float(actual_percentile),
        'threshold_value': float(threshold_value),
        'tokens': tokens_info,
        'important_count': important_count,
        'total_count': len(token_ids),
        'important_ratio': important_count / len(token_ids) if len(token_ids) > 0 else 0.0
    }


def run_validation(tfidf_stats_path, sample_text, percentiles=[85, 90, 95, 99]):
    """
    Run validation with multiple percentile thresholds and save results to JSON.
    Creates a token-by-percentile matrix showing which tokens are important at each threshold.
    """
    print('\n' + '=' * 70)
    print('VALIDATION: Global TF-IDF Scoring (matches training approach)')
    print('=' * 70)
    
    results = {
        'sample_text': sample_text,
        'validation_timestamp': datetime.now().isoformat(),
        'results_by_percentile': {},
        'token_percentile_matrix': {}
    }
    
    # Collect results for each percentile
    for percentile in percentiles:
        print(f'\nTesting {percentile}th percentile...', end='', flush=True)
        result = score_sample_global(tfidf_stats_path, sample_text, percentile=percentile, verbose=False)
        results['results_by_percentile'][str(percentile)] = result
        print(f' {result["important_count"]}/{result["total_count"]} tokens important ({result["important_ratio"]*100:.1f}%)')
    
    # Build token-by-percentile matrix
    # Get all unique tokens from all results
    all_tokens = {}
    for percentile_str, result in results['results_by_percentile'].items():
        for token_info in result['tokens']:
            token_key = f"{token_info['token_id']}_{token_info['decoded_token']}"
            if token_key not in all_tokens:
                all_tokens[token_key] = {
                    'token_id': token_info['token_id'],
                    'decoded_token': token_info['decoded_token'],
                    'tfidf_token': token_info['tfidf_token'],
                    'global_tfidf_score': token_info['global_tfidf_score'],
                    'in_vocab': token_info['in_vocab'],
                    'important_at_percentile': {}
                }
            all_tokens[token_key]['important_at_percentile'][percentile_str] = token_info['is_important']
    
    # Convert to list sorted by token position in the text
    tokenizer = transformers.AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    token_ids = tokenizer.encode(sample_text, add_special_tokens=False)
    token_matrix = []
    for token_id in token_ids:
        decoded_token = tokenizer.decode([token_id]).strip()
        token_key = f"{token_id}_{decoded_token}"
        if token_key in all_tokens:
            token_matrix.append(all_tokens[token_key])
        else:
            # Token not found in any result (shouldn't happen, but handle gracefully)
            token_matrix.append({
                'token_id': token_id,
                'decoded_token': decoded_token,
                'tfidf_token': None,
                'global_tfidf_score': None,
                'in_vocab': False,
                'important_at_percentile': {str(p): False for p in percentiles}
            })
    
    results['token_percentile_matrix'] = {
        'percentiles': [str(p) for p in sorted(percentiles)],
        'tokens': token_matrix
    }
    
    # Save validation results (JSON)
    os.makedirs(os.path.dirname(VALIDATION_OUTPUT_PATH), exist_ok=True)
    with open(VALIDATION_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f'\nSaved validation results to {VALIDATION_OUTPUT_PATH}')
    
    # Save token-by-percentile matrix as text file
    os.makedirs(os.path.dirname(VALIDATION_MATRIX_PATH), exist_ok=True)
    with open(VALIDATION_MATRIX_PATH, 'w', encoding='utf-8') as f:
        f.write('Token-by-Percentile Matrix\n')
        f.write('=' * 60 + '\n')
        f.write(f'Sample text: {sample_text}\n')
        f.write(f'Generated: {datetime.now().isoformat()}\n\n')
        
        percentile_labels = [f'{p}%' for p in sorted(percentiles)]
        header = ' ' * 20 + ' '.join([f'{p:>6}' for p in percentile_labels])
        f.write(header + '\n')
        f.write('-' * len(header) + '\n')
        
        for token_data in token_matrix:
            token_name = token_data['tfidf_token'] if token_data['tfidf_token'] else token_data['decoded_token']
            token_name = token_name[:20].ljust(20)
            
            marks = []
            for p in sorted(percentiles):
                is_important = token_data['important_at_percentile'].get(str(p), False)
                marks.append('✓' if is_important else ' ')
            
            row = token_name + ' ' + ' '.join([f'{m:>6}' for m in marks])
            f.write(row + '\n')
    
    print(f'Saved token-percentile matrix to {VALIDATION_MATRIX_PATH}')
    
    # Print summary comparison table
    print('\nSummary comparison:')
    print('  Percentile | Threshold Value | Important Tokens | Ratio')
    print('  ' + '-' * 60)
    for percentile in sorted([float(p) for p in results['results_by_percentile'].keys()]):
        p_str = str(int(percentile))
        r = results['results_by_percentile'][p_str]
        print(f'  {percentile:>9.0f}% | {r["threshold_value"]:>15.6f} | {r["important_count"]:>15d}/{r["total_count"]:<3d} | {r["important_ratio"]*100:>5.1f}%')
    
    # Print token-by-percentile matrix (user-friendly format)
    print('\nToken-by-Percentile Matrix:')
    percentile_labels = [f'{p}%' for p in sorted(percentiles)]
    
    # Header row
    header = ' ' * 20 + ' '.join([f'{p:>6}' for p in percentile_labels])
    print(header)
    
    # Token rows
    for token_data in token_matrix:
        # Use TF-IDF token name if available, otherwise decoded token
        token_name = token_data['tfidf_token'] if token_data['tfidf_token'] else token_data['decoded_token']
        token_name = token_name[:20].ljust(20)
        
        marks = []
        for p in sorted(percentiles):
            is_important = token_data['important_at_percentile'].get(str(p), False)
            marks.append('✓' if is_important else ' ')
        
        row = token_name + ' ' + ' '.join([f'{m:>6}' for m in marks])
        print(row)
    
    return results


def compute_tfidf(output_path=None, dataset_limit=None):
    """
    Compute TF-IDF scores from dataset and save to JSON.
    
    Args:
        output_path: Path to save TF-IDF stats JSON (default: OUTPUT_PATH)
        dataset_limit: Limit number of documents to process (default: None = all)
    """
    if output_path is None:
        output_path = OUTPUT_PATH
    
    print('Loading dataset from cache...')
    dataset = load_cached_dataset()
    if dataset_limit:
        dataset = dataset.select(range(dataset_limit))
        print(f'Limited to first {dataset_limit:,} documents')

    print('Preparing analyzer...')
    # Note: TfidfVectorizer is used ONLY to get the analyzer function.
    # We do NOT call fit_transform() which would load all data into memory.
    # Instead, we manually implement 2-pass TF-IDF computation to handle
    # large datasets efficiently.
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=NGRAM_RANGE,
        token_pattern=r'(?u)\b\w+\b',
        strip_accents='unicode',
    )
    analyzer = vectorizer.build_analyzer()  # Get tokenization function only

    print(f'\nPerformance settings:')
    print(f'  Workers: {NUM_WORKERS}')
    print(f'  Batch size: {BATCH_SIZE:,}')
    print(f'  Total documents: {len(dataset):,}')

    print('\n=== First Pass: Document Statistics ===')
    term_counts, doc_freq, total_docs = first_pass(analyzer, dataset)

    # Print statistics to help with parameter tuning
    print_vocabulary_statistics(term_counts, doc_freq, total_docs)

    vocab = select_vocabulary(term_counts, doc_freq, total_docs)
    idf = compute_idf(doc_freq, vocab, total_docs)

    print('\n=== Second Pass: TF-IDF Accumulation ===')
    mean_scores_raw = second_pass(analyzer, vocab, idf, dataset)
    feature_names = np.array(list(vocab.keys()))

    # IDFスコアを辞書形式に変換（token -> IDF）
    # 既存のIDF計算結果をそのまま利用し、1つのファイルにまとめて保存するための準備
    idf_scores = {
        token: float(idf[idx])
        for token, idx in vocab.items()
    }
    
    # Apply softmax normalization to TF-IDF scores
    # Softmax: exp(x - max(x)) / sum(exp(x - max(x)))
    # This ensures numerical stability and converts scores to a probability distribution
    print('\n=== Applying Softmax Normalization ===')
    max_score = np.max(mean_scores_raw)
    exp_scores = np.exp(mean_scores_raw - max_score)
    mean_scores = exp_scores / np.sum(exp_scores)
    
    # Print statistics comparing raw and normalized scores
    print(f'Raw TF-IDF scores statistics:')
    print(f'  Min: {mean_scores_raw.min():.6f}, Max: {mean_scores_raw.max():.6f}')
    print(f'  Mean: {mean_scores_raw.mean():.6f}, Std: {mean_scores_raw.std():.6f}')
    print(f'  Sum: {mean_scores_raw.sum():.6f}')
    print(f'\nSoftmax-normalized scores statistics:')
    print(f'  Min: {mean_scores.min():.10f}, Max: {mean_scores.max():.10f}')
    print(f'  Mean: {mean_scores.mean():.10f}, Std: {mean_scores.std():.10f}')
    print(f'  Sum: {mean_scores.sum():.10f} (should be 1.0)')
    
    # Print distribution details
    print_distribution_stats(mean_scores_raw, mean_scores, feature_names)
    
    top_indices = mean_scores.argsort()[::-1]

    print(f'\nTop {TOP_K_PRINT} tokens by softmax-normalized TF-IDF:')
    for rank, idx in enumerate(top_indices[:TOP_K_PRINT], start=1):
        token = feature_names[idx]
        score_normalized = mean_scores[idx]
        score_raw = mean_scores_raw[idx]
        print(f'{rank:02d}. {token:<20s} normalized: {score_normalized:.10f} (raw: {score_raw:.6f})')

    # Compute percentiles based on RAW scores (before softmax normalization)
    # This ensures meaningful percentile thresholds since softmax-normalized scores
    # are too uniform (all ~1e-5) to be useful for thresholding
    percentile_values = {
        str(p): float(np.percentile(mean_scores_raw, p))
        for p in PERCENTILE_POINTS
    }
    print(f'\nComputed {len(percentile_values)} percentile thresholds (0.01% steps)')
    print('  Sample thresholds (based on raw TF-IDF scores, before softmax):')
    sample_percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    for p in sample_percentiles:
        if str(p) in percentile_values:
            print(f'    {p:>3}th percentile: {percentile_values[str(p)]:.6f}')

    sorted_indices = np.argsort(mean_scores)[::-1]
    token_scores = {
        feature_names[idx]: float(mean_scores[idx])
        for idx in sorted_indices
    }
    token_to_id = map_tokens_to_ids(list(token_scores.keys()))

    # token_id -> IDF のマッピングを構築
    # 学習側（adlm_diffusion.py）でそのまま使用できる形式
    id_to_idf = {}
    for token, token_id in token_to_id.items():
        if token in idf_scores:
            id_to_idf[token_id] = idf_scores[token]

    payload = {
        'dataset': DATASET_NAME,
        'split': DATASET_SPLIT,
        'cache_dir': CACHE_DIR,
        'parameters': {
            'max_features': MAX_FEATURES,
            'ngram_range': NGRAM_RANGE,
            'min_df': MIN_DF,
            'max_df': MAX_DF,
        },
        # IDF（逆文書頻度）情報
        'idf_scores': idf_scores,      # token -> IDF
        'id_to_idf': id_to_idf,        # token_id -> IDF（学習時に使用）
        'token_to_id': token_to_id,    # token -> token_id
        # TF-IDF 全体分布の統計情報（正規化用の平均・分散を含む）
        'statistics': {
            'total_documents': total_docs,
            'vocabulary_size': len(vocab),
            'raw_scores': {
                'min': float(mean_scores_raw.min()),
                'max': float(mean_scores_raw.max()),
                'mean': float(mean_scores_raw.mean()),
                'std': float(mean_scores_raw.std()),
            },
            'normalized_scores': {
                'min': float(mean_scores.min()),
                'max': float(mean_scores.max()),
                'mean': float(mean_scores.mean()),
                'std': float(mean_scores.std()),
                'sum': float(mean_scores.sum()),
            },
        },
        # TF-IDF 正規化情報
        'normalization': {
            'method': 'softmax',
            'description': 'TF-IDF scores are normalized using softmax to convert them into a probability distribution, reducing bias compared to L2 normalization',
        },
        # 全トークンの TF-IDF スコア
        'percentile_table': percentile_values,  # All percentiles 0.01-99.99% (based on raw TF-IDF scores)
        'token_scores': token_scores,  # Softmax-normalized TF-IDF scores (for probability distribution)
        'token_scores_raw': {  # Raw TF-IDF scores (for percentile-based thresholding)
            feature_names[idx]: float(mean_scores_raw[idx])
            for idx in sorted_indices
        },
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=4)
    print(f'\nSaved TF-IDF stats (including IDF and normalization statistics) to {output_path}')
    
    # 1つのファイルに IDF と TF-IDF の統計情報をすべてまとめて保存したので、
    # 追加の軽量ファイル出力は行わない
    return output_path


def validate_tfidf(tfidf_stats_path=None, sample_text=None, percentiles=None):
    """
    Validate TF-IDF scores by testing sample text with multiple percentile thresholds.
    This function can be run independently after TF-IDF computation is complete.
    
    Args:
        tfidf_stats_path: Path to TF-IDF stats JSON (default: OUTPUT_PATH)
        sample_text: Sample text to validate (default: SAMPLE)
        percentiles: List of percentiles to test (default: [85, 90, 95, 99])
    """
    if tfidf_stats_path is None:
        tfidf_stats_path = OUTPUT_PATH
    if sample_text is None:
        sample_text = SAMPLE
    if percentiles is None:
        percentiles = [99, 99.2, 99.4, 99.6, 99.8]
    
    # Check if stats file exists
    if not os.path.exists(tfidf_stats_path):
        raise FileNotFoundError(
            f'TF-IDF stats file not found: {tfidf_stats_path}\n'
            f'Please run TF-IDF computation first using compute_tfidf()')
    
    print(f'Loading TF-IDF stats from: {tfidf_stats_path}')
    run_validation(tfidf_stats_path, sample_text, percentiles)


def estimate_raw_scores_from_normalized(normalized_scores, raw_stats):
    """
    Estimate raw scores from normalized (softmax) scores.
    
    Note: Softmax is not fully invertible, but we can estimate relative values.
    We use the statistics to scale the log-probabilities back to raw score space.
    
    Formula: raw_i ≈ log(normalized_i) + offset
    where offset is chosen to match the statistics (mean, std) of raw scores.
    """
    # Avoid log(0) by adding small epsilon
    epsilon = 1e-15
    log_normalized = np.log(normalized_scores + epsilon)
    
    # Estimate offset to match raw score statistics
    # We use the fact that softmax preserves relative ordering
    # and try to match the mean and std of raw scores
    
    # Method: Scale log-probabilities to match raw score statistics
    # raw_i ≈ scale * (log(p_i) - mean(log(p))) + raw_mean
    
    log_mean = np.mean(log_normalized)
    log_centered = log_normalized - log_mean
    
    # Estimate scale factor to match raw std
    if raw_stats and raw_stats.get('std', 0) > 0:
        log_std = np.std(log_normalized)
        if log_std > 0:
            scale = raw_stats['std'] / log_std
        else:
            scale = 1.0
        raw_mean = raw_stats.get('mean', 0)
    else:
        # Fallback: use percentile table if available
        scale = 1.0
        raw_mean = 0
    
    estimated_raw = scale * log_centered + raw_mean
    
    # Ensure non-negative (raw scores should be >= 0)
    estimated_raw = np.maximum(estimated_raw, 0)
    
    return estimated_raw


def show_distribution_from_json(tfidf_stats_path=None):
    """Load TF-IDF stats from JSON and display distribution analysis."""
    if tfidf_stats_path is None:
        tfidf_stats_path = OUTPUT_PATH
    
    if not os.path.exists(tfidf_stats_path):
        raise FileNotFoundError(
            f'TF-IDF stats file not found: {tfidf_stats_path}\n'
            f'Please run TF-IDF computation first using compute_tfidf()')
    
    print(f'Loading TF-IDF stats from: {tfidf_stats_path}')
    with open(tfidf_stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)
    
    # Extract token scores
    token_scores = stats.get('token_scores', {})
    token_scores_raw = stats.get('token_scores_raw', {})
    
    # Display summary statistics from JSON first
    if 'statistics' in stats:
        stats_info = stats['statistics']
        print(f'\n📋 Summary Statistics from JSON:')
        print(f'  Total documents: {stats_info.get("total_documents", "N/A"):,}')
        print(f'  Vocabulary size: {stats_info.get("vocabulary_size", "N/A"):,}')
        
        raw_stats = None
        if 'raw_scores' in stats_info:
            raw_stats = stats_info['raw_scores']
            print(f'\n  Raw Scores Statistics:')
            print(f'    Min: {raw_stats.get("min", "N/A"):.6f}')
            print(f'    Max: {raw_stats.get("max", "N/A"):.6f}')
            print(f'    Mean: {raw_stats.get("mean", "N/A"):.6f}')
            print(f'    Std: {raw_stats.get("std", "N/A"):.6f}')
            if raw_stats.get("min", 0) > 0:
                span = raw_stats.get("max", 0) / raw_stats.get("min", 1)
                print(f'    Span (max/min): {span:.2e}x')
        
        if 'normalized_scores' in stats_info:
            norm_stats = stats_info['normalized_scores']
            print(f'\n  Normalized Scores Statistics:')
            print(f'    Min: {norm_stats.get("min", "N/A"):.10f}')
            print(f'    Max: {norm_stats.get("max", "N/A"):.10f}')
            print(f'    Mean: {norm_stats.get("mean", "N/A"):.10f}')
            print(f'    Std: {norm_stats.get("std", "N/A"):.10f}')
            print(f'    Sum: {norm_stats.get("sum", "N/A"):.10f}')
    
    # Check if we have raw scores for full distribution analysis
    if not token_scores_raw:
        print(f'\n⚠ NOTE: token_scores_raw not found in JSON file.')
        print(f'  This file may have been generated with an older version.')
        print(f'  Attempting to estimate raw scores from normalized scores...\n')
        
        if token_scores:
            # Show normalized scores distribution
            normalized_scores_array = np.array(list(token_scores.values()))
            feature_names = np.array(list(token_scores.keys()))
            
            # Estimate raw scores from normalized scores
            raw_stats = stats.get('statistics', {}).get('raw_scores', {})
            if raw_stats:
                print(f'📊 Estimating raw scores from normalized scores...')
                print(f'  Using statistics from JSON to scale the distribution')
                estimated_raw_scores = estimate_raw_scores_from_normalized(
                    normalized_scores_array, raw_stats)
                
                # Display both distributions
                print_distribution_stats(estimated_raw_scores, normalized_scores_array, feature_names)
                
                print(f'\n⚠️  NOTE: Estimated Raw Scores')
                print(f'  {"=" * 66}')
                print(f'  The raw scores shown above are ESTIMATED from normalized scores.')
                print(f'  Softmax normalization is not fully invertible, so these are approximations.')
                print(f'  ')
                print(f'  Estimation method:')
                print(f'    - Preserves relative ordering of tokens')
                print(f'    - Scales to match raw score statistics (mean, std) from JSON')
                print(f'    - Formula: raw_i ≈ scale * (log(normalized_i) - mean(log(normalized))) + raw_mean')
                print(f'  ')
                print(f'  For accurate raw scores, recompute TF-IDF with latest version.')
                print(f'  Run: python exp/tf-idf.py (without --dist flag)')
                print(f'\n{"=" * 70}\n')
                return
            
            # Fallback: Show normalized scores distribution only
            print(f'  Showing normalized scores distribution only...\n')
            
            # Create a simplified distribution display for normalized scores only
            print(f'\n{"=" * 70}')
            print(f'DISTRIBUTION ANALYSIS: Normalized TF-IDF Scores (from JSON)')
            print(f'{"=" * 70}')
            
            norm_min, norm_max = normalized_scores_array.min(), normalized_scores_array.max()
            norm_mean, norm_std = normalized_scores_array.mean(), normalized_scores_array.std()
            norm_median = np.median(normalized_scores_array)
            
            print(f'\n📊 Softmax-Normalized TF-IDF Scores Distribution:')
            print(f'  Range: [{norm_min:.10f}, {norm_max:.10f}]')
            print(f'  Mean: {norm_mean:.10f}')
            print(f'  Median: {norm_median:.10f}')
            print(f'  Std: {norm_std:.10f}')
            print(f'  Coefficient of Variation: {norm_std/norm_mean:.2f}')
            
            # Percentiles
            percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
            print(f'\n  Percentiles:')
            for p in percentiles:
                val = np.percentile(normalized_scores_array, p)
                print(f'    {p:>3}th: {val:.10f}')
            
            # Histogram
            print(f'\n  Histogram (log scale, 50 bins):')
            norm_log = np.log10(normalized_scores_array + 1e-15)
            norm_hist, norm_bins = np.histogram(norm_log, bins=50)
            norm_bin_centers = (norm_bins[:-1] + norm_bins[1:]) / 2
            max_count = norm_hist.max()
            for i, (center, count) in enumerate(zip(norm_bin_centers, norm_hist)):
                if i % max(1, 50 // 20) == 0 or count > 0:
                    bar_length = int(50 * count / max_count) if max_count > 0 else 0
                    bar = '█' * bar_length
                    print(f'    [{10**center:.2e}, {10**(norm_bins[i+1]):.2e}): {bar} {count:,}')
            
            # Top tokens
            print(f'\n🔝 Top 10 Tokens:')
            top_indices = normalized_scores_array.argsort()[::-1][:10]
            print(f'  {"Rank":<6} {"Token":<20} {"Normalized Score":<20}')
            print(f'  {"-" * 50}')
            for rank, idx in enumerate(top_indices, 1):
                token = feature_names[idx]
                score = normalized_scores_array[idx]
                print(f'  {rank:<6} {token:<20} {score:<20.10f}')
            
            # Show warning about threshold selection
            print(f'\n⚠️  IMPORTANT: Threshold Selection Warning')
            print(f'  {"=" * 66}')
            print(f'  The normalized scores shown above are NOT suitable for threshold selection!')
            print(f'  ')
            print(f'  Why?')
            print(f'    - Range is too narrow: [{norm_min:.10f}, {norm_max:.10f}]')
            print(f'    - Almost all values are ~{norm_mean:.10f} (coefficient of variation: {norm_std/norm_mean:.2f})')
            print(f'    - 99% of tokens have scores between {norm_min:.10f} and {norm_max:.10f}')
            print(f'    - Cannot distinguish important tokens from unimportant ones')
            print(f'  ')
            print(f'  ✅ Solution: Use RAW scores for threshold selection')
            print(f'    - Raw scores have much wider range: [{raw_stats.get("min", "N/A"):.6f}, {raw_stats.get("max", "N/A"):.6f}]')
            print(f'    - Raw scores span: {raw_stats.get("max", 0)/raw_stats.get("min", 1) if raw_stats.get("min", 0) > 0 else "N/A":.2e}x')
            print(f'    - Percentile table in JSON is based on RAW scores (good for thresholding)')
            print(f'  ')
            print(f'  📊 To see raw scores distribution:')
            print(f'     Run: python exp/tf-idf.py (without --dist flag) to recompute with latest version')
            print(f'     This will save token_scores_raw in the JSON file')
            print(f'\n{"=" * 70}\n')
        return
    
    # Full distribution analysis with both raw and normalized scores
    raw_scores_array = np.array(list(token_scores_raw.values()))
    normalized_scores_array = np.array(list(token_scores.values()))
    feature_names = np.array(list(token_scores.keys()))
    
    # Display distribution
    print_distribution_stats(raw_scores_array, normalized_scores_array, feature_names)


def main():
    """Main entry point. Use --validate-only to skip computation and only validate."""
    import sys
    
    if '--validate-only' in sys.argv or '-v' in sys.argv:
        # Validation only mode
        print('=' * 70)
        print('VALIDATION MODE: Using existing TF-IDF stats')
        print('=' * 70)
        validate_tfidf()
    elif '--show-distribution' in sys.argv or '--dist' in sys.argv:
        # Show distribution from JSON
        print('=' * 70)
        print('DISTRIBUTION ANALYSIS MODE: Loading from JSON')
        print('=' * 70)
        show_distribution_from_json()
    else:
        # Compute TF-IDF and optionally validate
        compute_tfidf()
        print('\n' + '=' * 70)
        print('TF-IDF computation complete.')
        print('To show distribution from JSON, run:')
        print(f'  python {__file__} --show-distribution')
        print('To validate only, run:')
        print(f'  python {__file__} --validate-only')
        print('=' * 70)


if __name__ == '__main__':
    main()
