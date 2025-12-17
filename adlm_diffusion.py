"""Lightweight Lightning diffusion module for language modeling
with multiple parameterizations, samplers, and evaluations.
Developed upon https://github.com/kuleshov-group/remdm/blob/main/diffusion.py.
"""

import collections
import itertools
import json
import math
import os
import typing
from dataclasses import dataclass

import hydra.utils
import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics
import transformers
from torch import Tensor
from tqdm import tqdm

import dataloader
import models
import noise_schedule
import utils

import pdb

LOG2 = math.log(2)


def _sample_categorical(categorical_probs):
  categorical_probs = categorical_probs.to(torch.float64)
  gumbel_norm = (
    1e-10
    - (torch.rand_like(categorical_probs) + 1e-10).log())
  return (categorical_probs / gumbel_norm).argmax(dim=-1)


def _unsqueeze(x, reference):
  return x.view(
    * x.shape,
    * ((1,) * (len(reference.shape) - len(x.shape))))


@dataclass
class Loss:
  loss: torch.FloatTensor
  nlls: torch.FloatTensor
  token_mask: torch.FloatTensor


class NLL(torchmetrics.aggregation.MeanMetric):
  pass


class BPD(NLL):
  def compute(self) -> Tensor:
    """Computes the bits per dimension.

    Returns:
      bpd
    """
    return self.mean_value / self.weight / LOG2


class Perplexity(NLL):
  def compute(self) -> Tensor:
    """Computes the Perplexity.

    Returns:
     Perplexity
    """
    return torch.exp(self.mean_value / self.weight)


class Diffusion(L.LightningModule):
  def __init__(
    self,
    config,
    tokenizer: transformers.PreTrainedTokenizer):
    super().__init__()
    self.save_hyperparameters()
    self.config = config

    self.tokenizer = tokenizer
    self.vocab_size = self.tokenizer.vocab_size
    self.sampler = self.config.sampling.predictor
    self.gen_ppl_eval_model_name_or_path = self.config.eval.\
      gen_ppl_eval_model_name_or_path
    self.antithetic_sampling = self.config.training.antithetic_sampling
    self.importance_sampling = self.config.training.importance_sampling
    self.change_of_variables = self.config.training.change_of_variables
    if (not hasattr(self.tokenizer, 'mask_token')
        or self.tokenizer.mask_token is None):
      self.mask_index = self.vocab_size
      self.vocab_size += 1
    else:
      self.mask_index = self.tokenizer.mask_token_id
    self.parameterization = self.config.parameterization
    if self.config.backbone == 'dit':
      self.backbone = models.dit.DIT(
        self.config, vocab_size=self.vocab_size)
    elif self.config.backbone == 'dimamba':
      self.backbone = models.dimamba.DiMamba(
        self.config,
        vocab_size=self.vocab_size,
        pad_token_id=self.tokenizer.pad_token_id)
    elif self.config.backbone == 'ar':
      self.backbone = models.autoregressive.AR(
        self.config,
        vocab_size=self.vocab_size,
        mask_index=self.mask_index)
    elif self.config.backbone == 'hf_dit':
      self.backbone = transformers.AutoModelForMaskedLM.from_pretrained(
        config.eval.checkpoint_path, trust_remote_code=True)
    else:
      raise ValueError(
        f'Unknown backbone: {self.config.backbone}')
    self.denoiser = models.denoiser.DIT(
            self.config, vocab_size=self.vocab_size
            )
    self.T = self.config.T
    self.subs_masking = self.config.subs_masking

    self.softplus = torch.nn.Softplus()
    # metrics are automatically reset at end of epoch
    metrics = torchmetrics.MetricCollection({
      'nll': NLL(),
      'bpd': BPD(),
      'ppl': Perplexity(),
    })
    metrics.set_dtype(torch.float64)
    self.train_metrics = metrics.clone(prefix='train/')
    self.valid_metrics = metrics.clone(prefix='val/')
    self.test_metrics = metrics.clone(prefix='test/')

    # generative perplexity
    self.gen_ppl_metric = Perplexity()
    self.eval_model_tokenizer = transformers.AutoTokenizer.\
      from_pretrained(self.gen_ppl_eval_model_name_or_path)
    if self.eval_model_tokenizer.pad_token is None:
      self.eval_model_tokenizer.pad_token =\
          self.eval_model_tokenizer.eos_token
      self.eval_model_tokenizer.pad_token_id =\
          self.eval_model_tokenizer.eos_token_id

    self.noise = noise_schedule.get_noise(self.config,
                                          dtype=self.dtype)
    if self.config.training.ema > 0:
      self.ema = models.ema.ExponentialMovingAverage(
        itertools.chain(self.backbone.parameters(),
                        self.noise.parameters(),
                        self.denoiser.parameters()),
        decay=self.config.training.ema)
    else:
      self.ema = None
    
    self.lr = self.config.optim.lr
    self.sampling_eps = self.config.training.sampling_eps
    self.time_conditioning = self.config.time_conditioning
    self.neg_infinity = -1000000.0
    self.fast_forward_epochs = None
    self.fast_forward_batches = None
    
    # TF-IDF関連の初期化
    self._init_tfidf()
    
    self._validate_configuration()

  def load_state_dict(self, state_dict, strict: bool = True):
    """Load weights, remapping legacy `replica` keys if necessary."""
    if any(key.startswith('replica.') for key in state_dict.keys()):
      remapped_state_dict = {}
      for key, value in state_dict.items():
        if key.startswith('replica.'):
          new_key = key.replace('replica.', 'denoiser.', 1)
          remapped_state_dict[new_key] = value
        else:
          remapped_state_dict[key] = value
      state_dict = remapped_state_dict
    return super().load_state_dict(state_dict, strict=strict)

  def _init_tfidf(self):
    """TF-IDF関連の初期化"""
    self.use_tfidf_threshold = getattr(self.config, 'use_tfidf_threshold', False)
    # TF-IDF正規化の設定
    self.normalize_tfidf = getattr(self.config, 'normalize_tfidf', True)
    self.tfidf_norm_method = getattr(self.config, 'tfidf_norm_method', 'zscore')
    self.tfidf_mean = 0.0
    self.tfidf_std = 1.0
    
    if self.use_tfidf_threshold and self.config.enable_anchor_loss:
      # IDFおよびTF-IDF統計情報をロード
      idf_path = getattr(self.config, 'idf_path', None)
      if idf_path is None:
        # デフォルトパス（TF-IDF統計を含むファイルを想定）
        idf_path = os.path.join(
          os.path.dirname(os.path.dirname(__file__)),
          'outputs/tf-idf/tf-idf_stats.json'
        )
      
      if os.path.exists(idf_path):
        with open(idf_path, 'r', encoding='utf-8') as f:
          idf_data = json.load(f)
        # token_id -> IDF マッピング
        if 'id_to_idf' in idf_data:
          self.id_to_idf = {int(k): float(v) for k, v in idf_data['id_to_idf'].items()}
        else:
          # 従来のIDF専用ファイル形式にもフォールバック
          self.id_to_idf = {int(k): float(v) for k, v in idf_data.get('id_to_idf', {}).items()}
        # token -> token_id マッピング（存在すれば保持）
        self.token_to_id = idf_data.get('token_to_id', {})
        print(f'Loaded IDF scores from {idf_path}')
        print(f'  Vocabulary size: {len(self.id_to_idf):,}')

        # TF-IDF分布の統計量（あれば正規化に使用）
        stats = idf_data.get('statistics', {})
        raw_stats = stats.get('raw_scores', {})
        self.tfidf_mean = float(raw_stats.get('mean', 0.0))
        self.tfidf_std = float(raw_stats.get('std', 1.0)) if float(raw_stats.get('std', 0.0)) > 0 else 1.0
        print(f'Loaded TF-IDF stats: mean={self.tfidf_mean:.6f}, std={self.tfidf_std:.6f}')
      else:
        print(f'Warning: IDF file not found at {idf_path}')
        raise FileNotFoundError(f'IDF file not found at {idf_path}')
      
      # 閾値を学習可能パラメータとして定義
      if self.use_tfidf_threshold:
        initial_threshold = getattr(self.config, 'tfidf_threshold_init', 1.0)
        # 初期値をsoftplusで正の値に制約
        self.tfidf_threshold = nn.Parameter(
          torch.tensor(initial_threshold, dtype=torch.float32)
        )
        # マスク生成の温度パラメータ（soft mask用）
        self.tfidf_temperature = getattr(self.config, 'tfidf_temperature', 10.0)
        print(f'Initialized TF-IDF threshold: {initial_threshold:.6f}')
    else:
      self.use_tfidf_threshold = False
      self.id_to_idf = {}
      self.token_to_id = {}
      self.tfidf_threshold = None
      self.tfidf_temperature = 10.0

  def _validate_configuration(self):
    assert not (self.change_of_variables
                and self.importance_sampling)
    if self.parameterization == 'sedd':
      assert not self.importance_sampling
      assert not self.change_of_variables
    if self.parameterization == 'd3pm':
      assert self.T > 0
    if self.T > 0:
      assert self.parameterization in {'d3pm', 'subs'}
    if self.subs_masking:
      assert self.parameterization == 'd3pm'

  def on_load_checkpoint(self, checkpoint):
    if self.ema:
      self.ema.load_state_dict(checkpoint['ema'])
    # Copied from:
    # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py#L41
    self.fast_forward_epochs = checkpoint['loops'][
      'fit_loop']['epoch_progress']['current']['completed']
    self.fast_forward_batches = checkpoint['loops'][
      'fit_loop']['epoch_loop.batch_progress'][
        'current']['completed']

  def on_save_checkpoint(self, checkpoint):
    if self.ema:
      checkpoint['ema'] = self.ema.state_dict()
    # Copied from:
    # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/tasks/seq.py
    # ['epoch_loop.batch_progress']['total']['completed'] is 1 iteration
    # behind, so we're using the optimizer's progress.
    checkpoint['loops']['fit_loop'][
      'epoch_loop.batch_progress']['total'][
        'completed'] = checkpoint['loops']['fit_loop'][
          'epoch_loop.automatic_optimization.optim_progress'][
            'optimizer']['step']['total'][
              'completed'] * self.trainer.accumulate_grad_batches
    checkpoint['loops']['fit_loop'][
      'epoch_loop.batch_progress']['current'][
        'completed'] = checkpoint['loops']['fit_loop'][
          'epoch_loop.automatic_optimization.optim_progress'][
            'optimizer']['step']['current'][
              'completed'] * self.trainer.accumulate_grad_batches
    # _batches_that_stepped tracks the number of global steps, not the number
    # of local steps, so we don't multiply with self.trainer.accumulate_grad_batches here.
    checkpoint['loops']['fit_loop'][
      'epoch_loop.state_dict'][
        '_batches_that_stepped'] = checkpoint['loops']['fit_loop'][
          'epoch_loop.automatic_optimization.optim_progress'][
            'optimizer']['step']['total']['completed']
    if 'sampler' not in checkpoint.keys():
      checkpoint['sampler'] = {}
    if hasattr(self.trainer.train_dataloader.sampler,
               'state_dict'):
      sampler_state_dict = self.trainer.\
        train_dataloader.sampler.state_dict()
      checkpoint['sampler'][
        'random_state'] = sampler_state_dict.get(
          'random_state', None)
    else:
      checkpoint['sampler']['random_state'] = None

  def on_train_start(self):
    if self.ema:
      self.ema.move_shadow_params_to_device(self.device)
    # Adapted from:
    # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py
    distributed = (
      self.trainer._accelerator_connector.use_distributed_sampler
      and self.trainer._accelerator_connector.is_distributed)
    
    # Check if dataset is streaming (IterableDataset)
    is_streaming = self.config.data.streaming
    
    updated_dls = []
    for dl in self.trainer.fit_loop._combined_loader.flattened:
      # For streaming datasets (IterableDataset), don't use samplers
      if is_streaming:
        updated_dls.append(
          torch.utils.data.DataLoader(
            dl.dataset,
            batch_size=self.config.loader.batch_size,
            num_workers=self.config.loader.num_workers,
            pin_memory=self.config.loader.pin_memory,
            shuffle=False,
            persistent_workers=True))
      else:
        # For non-streaming datasets, use fault-tolerant samplers
        if distributed:
          sampler_cls = dataloader.FaultTolerantDistributedSampler
        else:
          sampler_cls = dataloader.RandomFaultTolerantSampler
        
        if hasattr(dl.sampler, 'shuffle'):
          dl_sampler = sampler_cls(
            dl.dataset, shuffle=dl.sampler.shuffle)
        else:
          dl_sampler = sampler_cls(dl.dataset)
        
        if (distributed
            and self.fast_forward_epochs is not None
            and self.fast_forward_batches is not None):
          dl_sampler.load_state_dict({
            'epoch': self.fast_forward_epochs,
            'counter': (self.fast_forward_batches
                        * self.config.loader.batch_size)})
        
        updated_dls.append(
          torch.utils.data.DataLoader(
            dl.dataset,
            batch_size=self.config.loader.batch_size,
            num_workers=self.config.loader.num_workers,
            pin_memory=self.config.loader.pin_memory,
            sampler=dl_sampler,
            shuffle=False,
            persistent_workers=True))
    self.trainer.fit_loop._combined_loader.flattened = updated_dls

  def optimizer_step(self, *args, **kwargs):
    super().optimizer_step(*args, **kwargs)
    if self.ema:
      self.ema.update(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))

  def _subs_parameterization(self, logits, xt):
    # log prob at the mask index = - infinity
    logits[:, :, self.mask_index] += self.neg_infinity
    
    # Normalize the logits such that x.exp() is
    # a probability distribution over vocab_size.
    logits = logits - torch.logsumexp(logits, dim=-1,
                                      keepdim=True)

    # Apply updates directly in the logits matrix.
    # For the logits of the unmasked tokens, set all values
    # to -infinity except for the indices corresponding to
    # the unmasked tokens.
    unmasked_indices = (xt != self.mask_index)
    logits[unmasked_indices] = self.neg_infinity
    logits[unmasked_indices, xt[unmasked_indices]] = 0
    return logits

  def _d3pm_parameterization(self, logits):
    if self.subs_masking:
      logits[:, :, self.mask_index] += self.neg_infinity
    logits = logits - torch.logsumexp(logits, dim=-1,
                                      keepdim=True)
    return logits

  def _sedd_parameterization(self, logits, xt, sigma):
    esigm1_log = torch.where(
      sigma < 0.5,
      torch.expm1(sigma),
      sigma.exp() - 1).log().to(logits.dtype)
    # logits shape
    # (batch_size, diffusion_model_input_length, vocab_size)
    logits = logits - esigm1_log[:, None, None] - np.log(
      logits.shape[-1] - 1)
    # The below scatter operation sets the log score
    # for the input word to 0.
    logits = torch.scatter(logits, -1, xt[..., None],
                           torch.zeros_like(logits[..., :1]))
    return logits

  def _process_sigma(self, sigma):
    if sigma is None:
      assert self.parameterization == 'ar'
      return sigma
    if sigma.ndim > 1:
      sigma = sigma.squeeze(-1)
    if not self.time_conditioning:
      sigma = torch.zeros_like(sigma)
    assert sigma.ndim == 1, sigma.shape
    return sigma

  def forward(self, x, sigma):
    """Run the forward diffusion step to obtain denoised logits from noisy inputs.
    Args:
      x (torch.Tensor): Input tensor containing partially masked tokens.
      sigma (Union[torch.Tensor, float]): Noise level(s) associated with the current diffusion step.
    Returns:
      Union[
        torch.Tensor,
        Tuple[torch.Tensor, torch.Tensor],
      ]: The predicted logits in the default parameterization, or:
        - (logits, base_logits) when using ADLM with 'subs' parameterization,
        - logits transformed according to the 'sedd' parameterization,
        - logits transformed according to the 'd3pm' parameterization,
        depending on the configured parameterization mode.
    
    """
    sigma = self._process_sigma(sigma)
    with torch.amp.autocast('cuda', dtype=torch.float32):
      # Apply anchor transformer to get base logits
      base_logits = self.backbone(x, sigma)
      # Apply denoiser transformer to get denoised logits
      logits = self.denoiser(base_logits, sigma)

    if self.parameterization == 'subs':
      logits = self._subs_parameterization(logits=logits,
              xt=x)
      return logits, base_logits 
    elif self.parameterization == 'sedd':
      return self._sedd_parameterization(logits=logits,
                                         xt=x,
                                         sigma=sigma)
    elif self.parameterization == 'd3pm':
      return self._d3pm_parameterization(logits=logits)
    return logits

  def _d3pm_loss(self, model_output, xt, x0, t):
    dt = 1 / self.T

    if torch.is_tensor(t):
      t = t[:, None]
      assert t.ndim == 2
      t = t.clamp(0., 1. - 1e-4)
    alpha_t = 1 - t + torch.zeros_like(xt)
    alpha_s = 1 - (t - dt) + torch.zeros_like(xt)

    log_x_theta_at_x0 = torch.gather(
      model_output, -1, x0[:, :, None]).squeeze(-1)
    log_x_theta_at_m = model_output[:, :, self.mask_index]
    x_theta_at_m = log_x_theta_at_m.exp()
    
    term_1_coef = dt / t
    term_1_log_nr = torch.log(alpha_t * x_theta_at_m / t + 1)
    term_1_log_dr = log_x_theta_at_x0
    
    term_2_coef = 1 - dt / t
    term_2_log_nr = term_1_log_nr
    term_2_log_dr = torch.log(alpha_s * x_theta_at_m / (t - dt) + 1)

    L_vb_masked = (
      term_1_coef * (term_1_log_nr - term_1_log_dr)
      + term_2_coef * (term_2_log_nr - term_2_log_dr))

    L_vb = L_vb_masked * (xt == self.mask_index)

    return self.T * L_vb

  def _compute_loss(self, batch, prefix):
    if 'attention_mask' in batch:
      attention_mask = batch['attention_mask']
    else:
      attention_mask = None
    losses = self._loss(batch['input_ids'], attention_mask, prefix)
    loss = losses.loss

    if prefix == 'train':
      self.train_metrics.update(losses.nlls, losses.token_mask)
      metrics = self.train_metrics
    elif prefix == 'val':
      self.valid_metrics.update(losses.nlls, losses.token_mask)
      metrics = self.valid_metrics
    elif prefix == 'test':
      self.test_metrics.update(losses.nlls, losses.token_mask)
      metrics = self.test_metrics
    else:
      raise ValueError(f'Invalid prefix: {prefix}')

    self.log_dict(metrics,
                  on_step=False,
                  on_epoch=True,
                  sync_dist=True)
    return loss

  def on_train_epoch_start(self):
    self.backbone.train()
    self.noise.train()
    self.denoiser.train()

  def training_step(self, batch, batch_idx):
    loss = self._compute_loss(batch, prefix='train')
    self.log(name='trainer/loss',
             value=loss.item(),
             on_step=True,
             on_epoch=False,
             sync_dist=True)
    return loss

  def on_validation_epoch_start(self):
    if self.ema:
      self.ema.store(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
      self.ema.copy_to(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
    self.backbone.eval()
    self.noise.eval()
    self.denoiser.eval()
    assert self.valid_metrics.nll.mean_value == 0
    assert self.valid_metrics.nll.weight == 0

  def validation_step(self, batch, batch_idx):
    return self._compute_loss(batch, prefix='val')

  def on_validation_epoch_end(self):
    if ((self.config.eval.compute_perplexity_on_sanity
         or not self.trainer.sanity_checking)
         and self.config.eval.generate_samples
         and not self.parameterization == 'ar'):
      samples, text_samples = None, None
      for _ in range(
        self.config.sampling.num_sample_batches):
        samples = self._sample()
        # Decode the samples to be re-tokenized by eval model
        text_samples = self.tokenizer.batch_decode(samples)
        if self.config.eval.compute_generative_perplexity:
          self.compute_generative_perplexity(text_samples)
      if self.trainer.global_rank == 0 and hasattr(
        self.trainer.logger, 'log_table'):
        # Log the last generated samples
        text_samples = text_samples[
          : self.config.sampling.num_sample_log]
        self.trainer.logger.log_table(
          key=f'samples@global_step{self.global_step}',
          columns=['Generated Samples'],
          data=[[s] for s in text_samples])
      if self.config.eval.compute_generative_perplexity:
        self.log('val/gen_ppl',
                 self.gen_ppl_metric,
                 on_epoch=True,
                 on_step=False,
                 sync_dist=True)
    if self.ema:
      self.ema.restore(
        itertools.chain(self.backbone.parameters(),
                        self.noise.parameters(),
                        self.denoiser.parameters()))

  def configure_optimizers(self):
    # 基本パラメータ
    params = itertools.chain(
      self.backbone.parameters(),
      self.noise.parameters(),
      self.denoiser.parameters()
    )
    
    # TF-IDF閾値を最適化対象に追加
    if self.use_tfidf_threshold and self.tfidf_threshold is not None:
      params = itertools.chain(params, [self.tfidf_threshold])
    
    optimizer = torch.optim.AdamW(
      params,
      lr=self.config.optim.lr,
      betas=(self.config.optim.beta1,
             self.config.optim.beta2),
      eps=self.config.optim.eps,
      weight_decay=self.config.optim.weight_decay)
    
    # 閾値用の学習率を小さく設定（オプション）
    if self.use_tfidf_threshold and self.tfidf_threshold is not None:
      threshold_lr = getattr(self.config.optim, 'threshold_lr', None)
      if threshold_lr is not None:
        # パラメータグループを分離して学習率を設定
        optimizer = torch.optim.AdamW(
          [
            {'params': itertools.chain(
              self.backbone.parameters(),
              self.noise.parameters(),
              self.denoiser.parameters()
            )},
            {'params': [self.tfidf_threshold], 'lr': threshold_lr}
          ],
          lr=self.config.optim.lr,
          betas=(self.config.optim.beta1,
                 self.config.optim.beta2),
          eps=self.config.optim.eps,
          weight_decay=self.config.optim.weight_decay)

    scheduler = hydra.utils.instantiate(
      self.config.lr_scheduler, optimizer=optimizer)
    scheduler_dict = {
      'scheduler': scheduler,
      'interval': 'step',
      'monitor': 'val/loss',
      'name': 'trainer/lr',
    }
    return [optimizer], [scheduler_dict]

  @torch.no_grad()
  def eval_retokenize(self, text_samples, max_length):
    """Retokenizes samples for the eval model.
    
    Args:
        text_samples: List of sentences generated by the model.
    Returns:
        samples: Samples re-tokenized for the eval model
        attn_mask: Attention mask for the eval model
        eval_context_size: Size of the context for the eval model
    """
    if 'llama2' in self.gen_ppl_eval_model_name_or_path:
      tokenizer_kwargs = {
        'text_samples': text_samples,
        'return_tensors': 'pt',
        'return_token_type_ids': False,
        'return_attention_mask': True,
        'truncation': True,
        'padding': True,
        'max_length': max_length,
      }
      eval_context_size = 4096
    else:
      tokenizer_kwargs = {
        'return_tensors': 'pt',
        'return_token_type_ids': False,
        'return_attention_mask': True,
        'truncation': True,
        'padding': True,
        'max_length': max_length,
      }
      eval_context_size = 1024
    samples = self.eval_model_tokenizer(
      text_samples, ** tokenizer_kwargs)
    attn_mask = samples['attention_mask']
    samples = samples['input_ids']
    if 'llama2' not in self.gen_ppl_eval_model_name_or_path:
      attn_mask = attn_mask.to(self.device)
      samples = samples.to(self.device)      
    return samples, attn_mask, eval_context_size

  @torch.no_grad()
  def compute_generative_perplexity(
    self,
    text_samples: typing.List[str],
    retokenize: bool = True,
    max_length: typing.Optional[int] = None) -> None:
    """Compute the generative perplexity of the model.

    Args:
        text_samples: List of sentences generated by the model.
    
    Returns:
        Perplexity of the generated text under a different
        pre-trained AR model (e.g., GPT2).
    """
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    eval_model = transformers.AutoModelForCausalLM.from_pretrained(
      self.gen_ppl_eval_model_name_or_path).eval()
    if max_length is None:
      max_length = self.config.model.length
    if 'llama2' not in self.gen_ppl_eval_model_name_or_path:
      eval_model = eval_model.to(self.device)
    # Re-tokenize using eval model's tokenizer
    if retokenize:
      (samples, attn_mask,
       eval_context_size) = self.eval_retokenize(
         text_samples, max_length=max_length)
    else:
      samples = text_samples
      attn_mask = torch.ones(samples.shape).to(self.device)
      eval_context_size = samples.shape[-1]
    batch_size = min(
      self.config.eval.perplexity_batch_size,
      samples.shape[0])
    num_batches = samples.shape[0] // batch_size
    for i in range(num_batches):
      _samples = torch.split(
        samples[i * batch_size: (i + 1) * batch_size],
        eval_context_size,
        dim=-1)
      _attn_mask = torch.split(
        attn_mask[i * batch_size: (i + 1) * batch_size],
        eval_context_size,
        dim=-1)
      for (sample_chunk, attn_mask_chunk) in zip(
        _samples, _attn_mask):
        logits = eval_model(
          sample_chunk, attention_mask=attn_mask_chunk)[0]
        logits = logits.transpose(-1, -2)
        
        nlls = F.cross_entropy(logits[..., :-1],
                               sample_chunk[..., 1:],
                               reduction='none')
        first_eos = (sample_chunk == self.eval_model_tokenizer\
                     .eos_token_id).cumsum(-1) == 1
        token_mask = (
          sample_chunk
          != self.eval_model_tokenizer.eos_token_id)
        self.gen_ppl_metric.update(
          nlls, first_eos[..., 1:] + token_mask[..., 1:])

  def q_xt(self, x, move_chance):
    """Computes the noisy sample xt.

    Args:
      x: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length), input. 
      move_chance: float torch.Tensor with shape (batch_size, 1).
    """
    move_indices = torch.rand(
      * x.shape, device=x.device) < move_chance
    xt = torch.where(move_indices, self.mask_index, x)
    return xt

  def _sample_prior(self, *batch_dims):
    return self.mask_index * torch.ones(
      * batch_dims, dtype=torch.int64)
  
  def _dfm_caching_update(self, x, t, p_x0=None):
    assert self.config.noise.type == 'loglinear'
    sigma_t, _ = self.noise(t)
    if t.ndim > 1:
      t = t.squeeze(-1)
    assert t.ndim == 1
    timestep = t[0].item()
    # Hard-coded corrector schecule, see Appendix D in https://proceedings.neurips.cc/paper_files/paper/2024/file/f0d629a734b56a642701bba7bc8bb3ed-Paper-Conference.pdf
    at = 10 * timestep ** 0.25 * (1 - timestep) ** 0.25 + 1
    bt = at - 1
    if timestep == 1:
      dt = 1 / self.config.sampling.steps
    else:
      dt = min(1 / self.config.sampling.steps, 1 / (at / timestep  + bt / (1 - timestep)))
    move_chance_t = t[:, None, None]
    move_chance_s = (t - dt)[:, None, None]
    assert move_chance_t.ndim == 3
    if p_x0 is None:
      log_p_x0 = self.forward(x, sigma_t)
      if self.config.sampling.nucleus_p < 1:
        p_x0 = log_p_x0.exp()
        sorted_probs, sorted_indices = torch.sort(p_x0, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        top_p_mask = cumulative_probs <= self.config.sampling.nucleus_p
        top_p_mask[..., 0] = True
        nucleus_probs = sorted_probs * top_p_mask
        nucleus_probs /= nucleus_probs.sum(dim=-1, keepdim=True)
        p_x0 = torch.zeros_like(p_x0).scatter_(-1, sorted_indices, nucleus_probs)
    
    assert move_chance_t.ndim == p_x0.ndim

    if timestep == 1:
      q_xs = p_x0 * (move_chance_t - move_chance_s)
      q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
      _x = _sample_categorical(q_xs)
    
      copy_flag = (x != self.mask_index).to(x.dtype)
      xs = copy_flag * x + (1 - copy_flag) * _x
      if torch.allclose(xs, x) and not self.time_conditioning:
        p_x0_cache = p_x0
      else:
        p_x0_cache = None
      return p_x0_cache, xs, timestep - dt

    alpha_t = 1 - move_chance_t[0].item()
    alpha_s = 1 - move_chance_s[0].item()
    coef1 = at * (alpha_s - alpha_t) / (1 - alpha_t)
    q_xs = p_x0 * coef1
    q_xs[..., self.mask_index] = 1 - coef1
    coef2 = 1 - bt * (alpha_s / alpha_t - 1)
    q_xs2 = p_x0 * coef2
    q_xs2[..., self.mask_index] = 1 - coef2
    masked_flag = (x == self.mask_index).to(torch.bool)
    q_xs = torch.where(masked_flag.unsqueeze(-1), q_xs, q_xs2)
    xs = _sample_categorical(q_xs)
  
    if torch.allclose(xs, x) and not self.time_conditioning:
      p_x0_cache = p_x0
    else:
      p_x0_cache = None

    return p_x0_cache, xs, timestep - dt

  def _ddpm_caching_update(self, x, t, dt, p_x0=None, conf=None):
    assert self.config.noise.type == 'loglinear'
    sigma_t, _ = self.noise(t)
    if t.ndim > 1:
      t = t.squeeze(-1)
    assert t.ndim == 1
    move_chance_t = t[:, None, None]
    move_chance_s = (t - dt)[:, None, None]
    assert move_chance_t.ndim == 3, move_chance_t.shape
    if p_x0 is None:
      logits, base_logits = self.forward(x, sigma_t)
      p_x0 = logits.exp()
      if self.config.sampling.nucleus_p < 1:
        sorted_probs, sorted_indices = torch.sort(p_x0, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        top_p_mask = cumulative_probs <= self.config.sampling.nucleus_p
        top_p_mask[..., 0] = True
        nucleus_probs = sorted_probs * top_p_mask
        nucleus_probs /= nucleus_probs.sum(dim=-1, keepdim=True)
        p_x0 = torch.zeros_like(p_x0).scatter_(-1, sorted_indices, nucleus_probs)
    
    assert move_chance_t.ndim == p_x0.ndim

    if self.config.sampling.sampler == 'mdlm':
      q_xs = p_x0 * (move_chance_t - move_chance_s)
      q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
      _x = _sample_categorical(q_xs)
      copy_flag = (x != self.mask_index).to(x.dtype)
      xs = copy_flag * x + (1 - copy_flag) * _x
    elif self.config.sampling.sampler == 'forward-backward':
      alpha_t = (1 - move_chance_t)[0].item()
      alpha_s = (1 - move_chance_s)[0].item()
      if alpha_t > 0:
        sigma = (alpha_s - alpha_t) / alpha_t
      else:
        sigma = 1
      q_xs = p_x0 * (1 - sigma)
      q_xs[..., self.mask_index] = sigma
      q_xs_2 = p_x0 * ((alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t))
      q_xs_2[..., self.mask_index] = (1 - alpha_s - sigma * alpha_t) / (1 - alpha_t)
      copy_flag = (x != self.mask_index).to(torch.bool)
      q_xs = torch.where(copy_flag.unsqueeze(-1), q_xs, q_xs_2)
      xs = _sample_categorical(q_xs)
    elif self.config.sampling.sampler == 'remdm-cap':
      alpha_t = (1 - move_chance_t)[0].item()
      alpha_s = (1 - move_chance_s)[0].item()
      if alpha_t > 0:
        sigma = min(self.config.sampling.eta, (1 - alpha_s) / alpha_t)
      else:
        sigma = self.config.sampling.eta
      q_xs = p_x0 * (1 - sigma)
      q_xs[..., self.mask_index] = sigma
      q_xs_2 = p_x0 * ((alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t))
      q_xs_2[..., self.mask_index] = (1 - alpha_s - sigma * alpha_t) / (1 - alpha_t)
      copy_flag = (x != self.mask_index).to(torch.bool)
      q_xs = torch.where(copy_flag.unsqueeze(-1), q_xs, q_xs_2)
      xs = _sample_categorical(q_xs)
    elif self.config.sampling.sampler == 'remdm-rescale':
      alpha_t = (1 - move_chance_t)[0].item()
      alpha_s = (1 - move_chance_s)[0].item()
      if alpha_t > 0:
        sigma_max = min(1, (1 - alpha_s) / alpha_t)
      else:
        sigma_max = 1
      sigma = self.config.sampling.eta * sigma_max
      q_xs = p_x0 * (1 - sigma)
      q_xs[..., self.mask_index] = sigma
      q_xs_2 = p_x0 * ((alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t))
      q_xs_2[..., self.mask_index] = (1 - alpha_s - sigma * alpha_t) / (1 - alpha_t)
      copy_flag = (x != self.mask_index).to(torch.bool)
      q_xs = torch.where(copy_flag.unsqueeze(-1), q_xs, q_xs_2)
      xs = _sample_categorical(q_xs)
    elif self.config.sampling.sampler == 'remdm-conf':
      alpha_t = (1 - move_chance_t)[0].item()
      alpha_s = (1 - move_chance_s)[0].item()
      if alpha_t > 0:
        sigma_max = min(1, (1 - alpha_s) / alpha_t)
      else:
        sigma_max = 1
      eta = conf.softmax(dim=-1)
      masked_flag = (x == self.mask_index).to(torch.bool)
      eta[masked_flag] = 0
      sigma = eta * sigma_max
      q_xs = p_x0 * (1 - sigma[:, :, None])
      q_xs[..., self.mask_index] = sigma
      q_xs_2 = p_x0 * ((alpha_s - (1 - sigma[:, :, None]) * alpha_t) / (1 - alpha_t))
      q_xs_2[..., self.mask_index] = (1 - alpha_s - sigma * alpha_t) / (1 - alpha_t)
      copy_flag = (x != self.mask_index).to(torch.bool)
      q_xs = torch.where(copy_flag.unsqueeze(-1), q_xs, q_xs_2)
      xs = _sample_categorical(q_xs)
      # update conf
      unmask_mask = (x == self.mask_index) & (xs != self.mask_index)
      batch_indices = torch.arange(xs.shape[0])[:, None]
      feature_indices = torch.arange(xs.shape[1])
      conf_values = - p_x0[batch_indices, feature_indices, xs]
      conf[unmask_mask] = conf_values[unmask_mask]
      remask_mask = (x != self.mask_index) & (xs == self.mask_index)
      conf[remask_mask] = -torch.inf
    elif self.config.sampling.sampler == 'remdm-loop':
      time = t[0].item()
      # compute alpha_t and alpha_s
      if time > self.config.sampling.t_on:
        move_chance_t = (1 - (1 - t) * self.config.sampling.alpha_on / (1 - self.config.sampling.t_on))[:, None, None]
        move_chance_s = (1 - (1 - t + dt) * self.config.sampling.alpha_on / (1 - self.config.sampling.t_on))[:, None, None]
      elif time <= self.config.sampling.t_off:
        move_chance_t = (t * (1 - self.config.sampling.alpha_on) / self.config.sampling.t_off)[:, None, None]
        move_chance_s = ((t - dt) * (1 - self.config.sampling.alpha_on) / self.config.sampling.t_off)[:, None, None]
      else:
        move_chance_t, move_chance_s = None, None
      # use MDLM
      if time > self.config.sampling.t_on or time <= self.config.sampling.t_off:
        q_xs = p_x0 * (move_chance_t - move_chance_s)
        q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
        _x = _sample_categorical(q_xs)
        copy_flag = (x != self.mask_index).to(x.dtype)
        xs = copy_flag * x + (1 - copy_flag) * _x
      else: # use ReMDM
        sigma = self.config.sampling.eta
        q_xs = p_x0 * (1 - sigma)
        q_xs[..., self.mask_index] = sigma
        q_xs_2 = p_x0 * ((self.config.sampling.alpha_on - (1 - sigma) * self.config.sampling.alpha_on) / (1 - self.config.sampling.alpha_on))
        q_xs_2[..., self.mask_index] = (1 - self.config.sampling.alpha_on - self.config.sampling.alpha_on * sigma) / (1 - self.config.sampling.alpha_on)
        copy_flag = (x != self.mask_index).to(torch.bool)
        q_xs = torch.where(copy_flag.unsqueeze(-1), q_xs, q_xs_2)
        xs = _sample_categorical(q_xs)

    if torch.allclose(xs, x) and not self.time_conditioning:
      p_x0_cache = p_x0
    else:
      p_x0_cache = None

    return p_x0_cache, xs, conf

  def _ddpm_update(self, x, t, dt):
    sigma_t, _ = self.noise(t)
    sigma_s, _ = self.noise(t - dt)
    if sigma_t.ndim > 1:
      sigma_t = sigma_t.squeeze(-1)
    if sigma_s.ndim > 1:
      sigma_s = sigma_s.squeeze(-1)
    assert sigma_t.ndim == 1, sigma_t.shape
    assert sigma_s.ndim == 1, sigma_s.shape
    move_chance_t = 1 - torch.exp(-sigma_t)
    move_chance_s = 1 - torch.exp(-sigma_s)
    move_chance_t = move_chance_t[:, None, None]
    move_chance_s = move_chance_s[:, None, None]
    unet_conditioning = sigma_t
    log_p_x0, logt_p_base_x0 = self.forward(x, unet_conditioning)
    assert move_chance_t.ndim == log_p_x0.ndim
    # Technically, this isn't q_xs since there's a division
    # term that is missing. This division term doesn't affect
    # the samples.
    q_xs = log_p_x0.exp() * (move_chance_t
                             - move_chance_s)
    q_xs[:, :, self.mask_index] = move_chance_s[:, :, 0]
    _x = _sample_categorical(q_xs)

    copy_flag = (x != self.mask_index).to(x.dtype)
    return copy_flag * x + (1 - copy_flag) * _x

  def _ar_sampler(self, bsz):
    # precompute token buffer
    num_pred_tokens = self.config.model.length - 2
    x = torch.zeros(
      (bsz, num_pred_tokens + 2),
      dtype=torch.long,
      device=self.device)
    x[:, 0] = self.tokenizer.bos_token_id
    # precompute noise
    noise = (torch.distributions.Gumbel(0, 1)
             .sample((bsz, num_pred_tokens, self.vocab_size))
             .to(self.device)).to(torch.float64)
    for i in tqdm(range(num_pred_tokens)):
      next_logits = self.forward(x[:, :i + 1], None)[:, -1]
      if self.config.sampling.nucleus_p < 1:
        p_x0 = next_logits.exp()
        sorted_probs, sorted_indices = torch.sort(p_x0, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        top_p_mask = cumulative_probs <= self.config.sampling.nucleus_p
        top_p_mask[..., 0] = True
        nucleus_probs = sorted_probs * top_p_mask
        nucleus_probs /= nucleus_probs.sum(dim=-1, keepdim=True)
        p_x0 = torch.zeros_like(p_x0).scatter_(-1, sorted_indices, nucleus_probs)
        next_logits = p_x0.log()
      y = (next_logits + noise[:, i]).argmax(-1)
      x[:, i + 1] = y
    x[:, self.config.model.length - 1] = self.tokenizer.bos_token_id
    return x

  @torch.no_grad()
  def _sample(self, num_steps=None, eps=1e-5):
    """Generate samples from the model."""
    batch_size_per_gpu = self.config.loader.eval_batch_size
    if self.parameterization == 'ar':
      return self._ar_sampler(batch_size_per_gpu)
    # Lightning auto-casting is not working in this method for some reason
    if num_steps is None:
      num_steps = self.config.sampling.steps
    x = self._sample_prior(
      batch_size_per_gpu,
      self.config.model.length).to(self.device)
    timesteps = torch.linspace(
      1, eps, num_steps + 1, device=self.device)
    dt = (1 - eps) / num_steps
    p_x0_cache = None

    min_t = timesteps[-1].item()
    confident_score = - torch.ones_like(x, device=self.device).to(torch.bfloat16) * torch.inf
    if self.config.sampling.dfm:
      timestep = 1
      while timestep > dt:
        t = timestep * torch.ones(x.shape[0], 1, device=self.device)
        p_x0_cache, x_next, timestep = self._dfm_caching_update(x, t, p_x0=p_x0_cache)
        x = x_next
      min_t = timestep
    else:
      for i in tqdm(range(num_steps)):
        t = timesteps[i] * torch.ones(
          x.shape[0], 1, device=self.device)
        if self.sampler == 'ddpm':
          x = self._ddpm_update(x, t, dt)
        elif self.sampler == 'ddpm_cache':
          p_x0_cache, x_next, confident_score = self._ddpm_caching_update(
            x, t, dt, p_x0=p_x0_cache, conf=confident_score)
          x = x_next
        else:
          x = self._analytic_update(x, t, dt)

    if self.config.sampling.noise_removal:
      t = min_t * torch.ones(x.shape[0], 1,
                                     device=self.device)
      if self.sampler == 'analytic':
        x = self._denoiser_update(x, t)
      else:
        unet_conditioning = self.noise(t)[0]
        x = self.forward(x, unet_conditioning)[0].argmax(dim=-1)
    return x

  def restore_model_and_sample(self, num_steps, eps=1e-5):
    """Generate samples from the model."""
    # Lightning auto-casting is not working in this method for some reason
    if self.ema:
      self.ema.store(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
      self.ema.copy_to(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
    self.backbone.eval()
    self.noise.eval()
    self.denoiser.eval()
    samples = self._sample(num_steps=num_steps, eps=eps)
    if self.ema:
      self.ema.restore(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
    self.backbone.train()
    self.noise.train()
    self.denoiser.train()
    return samples

  def get_score(self, x, sigma):
    model_output, anchor_output = self.forward(x, sigma)
    if self.parameterization == 'subs':
      # score(x, t) = p_t(y) / p_t(x)
      # => log score(x, t) = log p_t(y) - log p_t(x)
      
      # case 1: x = masked
      #   (i) y = unmasked
      #     log score(x, t) = log p_\theta(x)|_y + log k
      #     where k = exp(- sigma) / (1 - exp(- sigma))
      #   (ii) y = masked
      #     log score(x, t) = 0

      # case 2: x = unmasked
      #   (i) y != masked, y != x
      #     log score(x_i, t) = - inf
      #   (ii) y = x 
      #     log score(x_i, t) = 0
      #   (iii) y = masked token
      #     log score(x_i, t) = - log k
      #     where k = exp(- sigma) / (1 - exp(- sigma))
      
      log_k = - torch.log(torch.expm1(sigma)).squeeze(-1)
      assert log_k.ndim == 1
      
      masked_score = model_output + log_k[:, None, None]
      masked_score[:, :, self.mask_index] = 0

      unmasked_score = self.neg_infinity * torch.ones_like(
        model_output)
      unmasked_score = torch.scatter(
        unmasked_score,
        -1,
        x[..., None],
        torch.zeros_like(unmasked_score[..., :1]))
      unmasked_score[:, :, self.mask_index] = - (
        log_k[:, None] * torch.ones_like(x))
      
      masked_indices = (x == self.mask_index).to(
        model_output.dtype)[:, :, None]
      model_output = (
        masked_score * masked_indices
        + unmasked_score * (1 - masked_indices))
    return model_output.exp()

  def _staggered_score(self, score, dsigma):
    score = score.clone()
    extra_const = (1 - dsigma.exp()) * score.sum(dim=-1)
    score *= dsigma.exp()[:, None]
    score[..., self.mask_index] += extra_const
    return score

  def _analytic_update(self, x, t, step_size):
    curr_sigma, _ = self.noise(t)
    next_sigma, _ = self.noise(t - step_size)
    dsigma = curr_sigma - next_sigma
    score = self.get_score(x, curr_sigma)
    stag_score = self._staggered_score(score, dsigma)
    probs = stag_score * self._transp_transition(x, dsigma)
    return _sample_categorical(probs)

  def _denoiser_update(self, x, t):
    sigma, _ = self.noise(t)
    score = self.get_score(x, sigma)
    stag_score = self._staggered_score(score, sigma)
    probs = stag_score * self._transp_transition(x, sigma)
    probs[..., self.mask_index] = 0
    samples = _sample_categorical(probs)
    return samples

  def _transp_transition(self, i, sigma):
    sigma = _unsqueeze(sigma, reference=i[..., None])
    edge = torch.exp(-sigma) * F.one_hot(
      i, num_classes=self.vocab_size)
    edge += torch.where(i == self.mask_index,
                        1 - torch.exp(-sigma).squeeze(-1),
                        0)[..., None]
    return edge

  def _sample_t(self, n, device):
    _eps_t = torch.rand(n, device=device)
    if self.antithetic_sampling:
      offset = torch.arange(n, device=device) / n
      _eps_t = (_eps_t / n + offset) % 1
    t = (1 - self.sampling_eps) * _eps_t + self.sampling_eps
    if self.importance_sampling:
      return self.noise.importance_sampling_transformation(t)
    return t

  def _maybe_sub_sample(self, x0, attention_mask):
    seqlen = x0.shape[1]
    if seqlen > self.config.model.length:
      assert seqlen == 2 * self.config.model.length
      # cropping is needed for text8-crop dataset
      # try the same starting point for now
      start = np.random.choice(self.config.model.length)
      end = start + self.config.model.length
      input_tokens = x0[:, start: end]
      output_tokens = x0[:, start + 1: end + 1]
      new_attention_mask = attention_mask[:, start: end]

      # Helps with validation PPL, since the val
      # examples will all start and end with BOS/EOS
      input_tokens[:, 0] = self.tokenizer.bos_token_id
      output_tokens[:, -1] = self.tokenizer.eos_token_id
    elif self.parameterization == 'ar':
      input_tokens = x0[:, :-1]
      output_tokens = x0[:, 1:]
      new_attention_mask = attention_mask[:, 1:]
    else:
      input_tokens = x0
      output_tokens = None
      new_attention_mask = attention_mask
    return input_tokens, output_tokens, new_attention_mask

  def _reconstruction_loss(self, x0):
    t0 = torch.zeros(x0.shape[0], dtype=self.dtype,
                     device=self.device)
    assert self.config.noise.type == 'loglinear'
    # The above assert is for d3pm parameterization
    unet_conditioning = self.noise(t0)[0][:, None]
    model_output_t0, anchor_output_t0 = self.forward(x0, unet_conditioning)
    return - torch.gather(input=model_output_t0,
                          dim=-1,
                          index=x0[:, :, None]).squeeze(-1)

  def _forward_pass_diffusion(self, x0, prefix):
    """Run one forward diffusion step and compute the training loss or score term.
    Args:
        x0 (torch.Tensor): Discrete token tensor of shape (batch, seq_len) used as the
            ground-truth sequence for supervision.
        prefix (str): Identifier for the current phase (e.g., ``"train"``) used to
            control anchor loss logging.
    Returns:
        torch.Tensor: Scalar loss per element in the batch, combining diffusion,
        reconstruction, and anchor components depending on the current
        parameterization and training configuration.
    """
    t = self._sample_t(x0.shape[0], x0.device)
    if self.T > 0:
      t = (t * self.T).to(torch.int)
      t = t / self.T
      # t \in {1/T, 2/T, ..., 1}
      t += (1 / self.T)

    if self.change_of_variables:
      unet_conditioning = t[:, None]
      f_T = torch.log1p(- torch.exp(- self.noise.sigma_max))
      f_0 = torch.log1p(- torch.exp(- self.noise.sigma_min))
      move_chance = torch.exp(f_0 + t * (f_T - f_0))
      move_chance = move_chance[:, None]
    else:
      sigma, dsigma = self.noise(t)
      unet_conditioning = sigma[:, None]
      move_chance = 1 - torch.exp(-sigma[:, None])

    xt = self.q_xt(x0, move_chance)
    model_output, anchor_output = self.forward(xt, unet_conditioning)
    utils.print_nans(model_output, 'model_output')

    if self.parameterization == 'sedd':
      return dsigma[:, None] * self._score_entropy(
        model_output, sigma[:, None], xt, x0)
    
    if self.T > 0:
      diffusion_loss = self._d3pm_loss(
        model_output=model_output, xt=xt, x0=x0, t=t)
      if self.parameterization == 'd3pm':
        reconstruction_loss = self._reconstruction_loss(x0)
      elif self.parameterization == 'subs':
        reconstruction_loss = 0
      return reconstruction_loss + diffusion_loss
    
    # SUBS parameterization, continuous time.
    log_p_theta = torch.gather(
      input=model_output,
      dim=-1,
      index=x0[:, :, None]).squeeze(-1)

    # compute CE loss for anchor tokens
    if self.config.enable_anchor_loss and prefix == 'train':
      # Normalize the logits such that logits.exp() is
      # a probability distribution over vocab_size.
      anchor_output_normalized = (
        anchor_output - torch.logsumexp(anchor_output, dim=-1,
                                        keepdim=True))

      # considers all tokens as important
      log_p_phi = torch.gather(
        input=anchor_output_normalized,
        dim=-1,
        index=x0[:, :, None]).squeeze(-1)
      
      # create mask to only compute loss on anchor tokens
      if self.use_tfidf_threshold:
        # TF-IDFベースのマスク生成
        anchor_masks = [
          self.create_sequence_mask(x0[i], self.config.threshold)
          for i in range(x0.shape[0])
        ]
        anchor_mask = torch.stack(anchor_masks).to(x0.device)
      else:
        # 元の頻度ベースのマスク生成
        anchor_masks = [
          self.create_sequence_mask(x0[i], self.config.threshold)
          for i in range(x0.shape[0])
        ]
        anchor_mask = torch.stack(anchor_masks).to(x0.device)

      # compute scaling factor for anchor loss
      progress = self.global_step / self.config.trainer.max_steps
      base_scaling_factor = min(
        self.config.base_scaling_factor1,
        progress * self.config.base_scaling_factor2)

      # compute total loss
      log_p_theta = log_p_theta + base_scaling_factor * log_p_phi * anchor_mask
      
      if (self.global_step+1) % self.config.trainer.log_every_n_steps == 0:
          self.log(name='trainer/base_scaler',
                  value=base_scaling_factor,
                  on_step=True,
                  on_epoch=False,
                  sync_dist=True)
          # TF-IDF閾値をログ
          if self.use_tfidf_threshold and self.tfidf_threshold is not None:
            # 閾値を正の値に制約（softplus）
            threshold_value = F.softplus(self.tfidf_threshold)
            self.log(name='trainer/tfidf_threshold',
                    value=threshold_value.item(),
                    on_step=True,
                    on_epoch=False,
                    sync_dist=True)
    
    if self.change_of_variables or self.importance_sampling:
      return log_p_theta * torch.log1p(
        - torch.exp(- self.noise.sigma_min))
    
    return - log_p_theta * (
      dsigma / torch.expm1(sigma))[:, None]
  
  def compute_tfidf_scores(self, sequence):
    """
    Compute TF-IDF scores for a sequence.
    
    Args:
        sequence: torch.Tensor of shape (seq_length,) with token IDs
    
    Returns:
        tfidf_scores: torch.Tensor of shape (seq_length,) with TF-IDF scores
    """
    if not self.use_tfidf_threshold or len(self.id_to_idf) == 0:
      return None
    
    sequence_list = sequence.tolist()
    seq_length = len(sequence_list)
    
    # TF (Term Frequency)を計算: シーケンス内での出現頻度
    token_counts = collections.Counter(sequence_list)
    total_tokens = sum(token_counts.values())
    
    # TF-IDFスコアを計算
    tfidf_scores = []
    for token_id in sequence_list:
      # TF = (token_count in sequence) / (total tokens in sequence)
      tf = token_counts[token_id] / total_tokens if total_tokens > 0 else 0.0
      
      # IDF = 事前計算済みのIDFスコア（なければ0）
      idf = self.id_to_idf.get(token_id, 0.0)
      
      # TF-IDF = TF * IDF
      tfidf = tf * idf
      tfidf_scores.append(tfidf)
    
    tfidf_scores = torch.tensor(tfidf_scores, dtype=torch.float32, device=sequence.device)
    
    # データセット全体の統計量に基づく正規化（デフォルト: z-score）
    if self.normalize_tfidf and self.tfidf_norm_method == 'zscore':
      tfidf_scores = (tfidf_scores - self.tfidf_mean) / (self.tfidf_std + 1e-8)
    
    return tfidf_scores

  def create_sequence_mask(self, sequence, threshold):
    """
    Create a binary mask for the sequence.
    
    If use_tfidf_threshold is True, uses TF-IDF scores with learnable threshold.
    Otherwise, uses frequency-based threshold (original implementation).
    
    Args:
        sequence: torch.Tensor of shape (seq_length,)
        threshold: int or float, threshold value (frequency or TF-IDF)
    
    Returns:
        mask: torch.Tensor of shape (seq_length,), binary mask
            - 1 for important tokens (anchor tokens)
            - 0 for non-important tokens
    """
    if self.use_tfidf_threshold and self.tfidf_threshold is not None:
      # TF-IDFベースのマスク生成（微分可能）
      tfidf_scores = self.compute_tfidf_scores(sequence)
      
      if tfidf_scores is not None:
        # 閾値を正の値に制約（softplus）
        threshold_value = F.softplus(self.tfidf_threshold)
        
        # Soft mask: 微分可能なマスク生成
        # sigmoid((tfidf_scores - threshold) * temperature)
        # 温度が高いほどhard maskに近づく
        mask_soft = torch.sigmoid(
          (tfidf_scores - threshold_value) * self.tfidf_temperature
        )
        
        # Straight-through estimator: forwardはhard, backwardはsoft
        mask_hard = (tfidf_scores >= threshold_value).float()
        mask = mask_hard + (mask_soft - mask_soft.detach())
        
        return mask.to(sequence.device)
    
    # 元の実装: 頻度ベースの閾値
    token_counts = collections.Counter(sequence.tolist())
    return torch.tensor(
      [0 if token_counts[token.item()] > threshold else 1 for token in sequence],
      dtype=torch.long,
      device=sequence.device
    )

  def _loss(self, x0, attention_mask, prefix):
    (input_tokens, output_tokens,
     attention_mask) = self._maybe_sub_sample(
       x0, attention_mask)

    if self.parameterization == 'ar':
      logprobs = self.backbone(input_tokens, None)
      loss = - logprobs.gather(
        -1, output_tokens[:, :, None])[:, :, 0]
    else:
      loss = self._forward_pass_diffusion(input_tokens, prefix)
    
    nlls = loss * attention_mask
    count = attention_mask.sum()

    batch_nll = nlls.sum()
    token_nll = batch_nll / count

    return Loss(loss=token_nll,
                nlls=nlls,
                token_mask=attention_mask)

  def _score_entropy(self, log_score, sigma, xt, x0):
    """Computes the SEDD loss.

    Args:
      log_score: float torch.Tensor with shape (batch_size,
          diffusion_model_input_length, vocab_size),
          log score, output of the denoising network.
      xt: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length), input.
      x0: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length), input.
      sigma: float torch.Tensor with shape (batch_size, 1).

    Returns:
      loss with shape (batch_size, diffusion_model_input_length)
    """
    masked_indices = xt == self.mask_index

    expsig_minus_1 = torch.expm1(sigma).expand_as(xt)
    q_ratio = 1 / expsig_minus_1[masked_indices]

    words_that_were_masked = x0[masked_indices]

    neg_term = q_ratio * torch.gather(
      log_score[masked_indices],
      -1,
      words_that_were_masked[..., None]).squeeze(-1)
    score = log_score[masked_indices].exp()
    if self.mask_index == self.vocab_size - 1:
      pos_term = score[:, :-1].sum(dim=-1)
    else:
      pos_term = score[:, : self.mask_index].sum(
        dim=-1) + score[:, self.mask_index + 1:].sum(dim=-1)
    const = q_ratio * (q_ratio.log() - 1)

    entropy = torch.zeros(* xt.shape, device=xt.device)
    entropy[masked_indices] += pos_term - neg_term + const
    return entropy

  @torch.no_grad
  def sample_subs_guidance(
    self, n_samples, stride_length, num_strides, dt=0.001):
    ones = torch.ones(n_samples, dtype=self.dtype,
                      device=self.device)

    num_steps = int(1 / dt)
    sampling_steps = 0
    intermediate_tokens = []
    target = None
    for _ in range(num_strides + 1):
      p_x0_cache = None
      x = self._sample_prior(
        n_samples,
        self.config.model.length).to(self.device)
      if target is not None:
        x[:, : -stride_length] = target
      for i in range(num_steps + 1):
        p_x0_cache, x_next = self._ddpm_caching_update(
          x=x, t=(1 - i * dt) * ones, dt=dt, p_x0=p_x0_cache)
        if (not torch.allclose(x_next, x)
            or self.time_conditioning):
          p_x0_cache = None
          sampling_steps += 1
        x = x_next
      x = self.forward(x, 0 * ones)[0].argmax(dim=-1)
      intermediate_tokens.append(
        x[:, :stride_length].cpu().numpy())
      target = x[:, stride_length:]
    
    intermediate_tokens.append(target.cpu().numpy())
    intermediate_text_samples = []
    sequence_lengths = ((
      np.concatenate(intermediate_tokens, axis=1)[:, 1:]
      == self.tokenizer.eos_token_id).cumsum(-1) == 0).sum(-1)
    for i in range(2, len(intermediate_tokens) + 1):
      intermediate_text_samples.append(
        self.tokenizer.batch_decode(
          np.concatenate(intermediate_tokens[:i], axis=1)))
    return (sampling_steps, intermediate_text_samples,
            sequence_lengths)

  def restore_model_and_semi_ar_sample(
      self, stride_length, num_strides, dt=0.001):
    """Generate samples from the model."""
    # Lightning auto-casting is not working in this method for some reason
    if self.ema:
      self.ema.store(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
      self.ema.copy_to(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
    self.backbone.eval()
    self.noise.eval()
    self.denoiser.eval()
    (sampling_steps, samples,
     sequence_lengths) = self.sample_subs_guidance(
      n_samples=self.config.loader.eval_batch_size,
      stride_length=stride_length,
      num_strides=num_strides, 
      dt=dt)
    if self.ema:
      self.ema.restore(itertools.chain(
        self.backbone.parameters(),
        self.noise.parameters(),
        self.denoiser.parameters()))
    self.backbone.train()
    self.noise.train()
    self.denoiser.train()
    return sampling_steps, samples, sequence_lengths