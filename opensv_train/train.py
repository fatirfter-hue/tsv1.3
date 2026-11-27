from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import find_language
from .data import Phrase
from .duration import interval_log_fractions
from .harmonicity import BANDS, MODULATION_BANDS, contrast_error, envelope_modulation, harmonic_contrast
from .losses import SpectralLoss
from .metrics import acoustic_metrics, group_of
from .voice import Voice
from .feature_extractor import VocoderFeatureExtractor
from .discriminator import Discriminator, discriminator_loss, generator_adversarial_loss
from .formant_loss import FormantLoss
from .harmonic_loss import HarmonicNoiseLoss
from .harmonic_consistency_loss import HarmonicConsistencyLoss
from .vocoder_analysis import phrase_target_key

MODELS = ("acoustic", "duration", "pitch", "vocoder")


@dataclass
class TrainConfig:
    models: tuple[str, ...] = ("acoustic",)
    params: str = "all"
    steps: int = 2000
    seconds: int | None = None  # Time-based training (port from OpenSV 0.2.0): train for N seconds instead of N steps
    learning_rate: float | None = None
    warmup: int = 0
    lr_end: float | None = None
    anchor: float = 1.0
    segment_frames: int = 160
    margin_frames: int = 12
    voicing_weight: float = 0.1
    consonant_weight: float = 1.0
    fixed_noise: bool = False
    evaluate_every: int = 250
    log_every: int = 25
    gradient_clip: float = 1.0
    batch: int = 1
    seed: int = 0
    device: str = "cpu"
    speaker_balance: float = 0.5
    rap_languages: list[str] = field(default_factory=list)
    # Variance feature extraction settings (ported from DiffSinger)
    use_variance_features: bool = False
    hnsep_algorithm: str = "vr"
    hnsep_model_path: str | None = None
    use_energy: bool = True
    use_breathiness: bool = True
    use_voicing: bool = True
    use_tension: bool = True
    # Adversarial training (option 4)
    use_adversarial: bool = False
    adversarial_weight: float = 0.1
    adversarial_warmup: int = 100
    spectral_detail: bool = False
    feature_adversarial_weight: float = .01
    feature_matching_weight: float = .05
    feature_critic_warmup: int = 300
    # Formant-preserving loss (option 5)
    use_formant_loss: bool = False
    formant_weight: float = 1.0
    use_harmonic_loss: bool = False
    harmonic_weight: float = 1.0
    use_harmonic_consistency: bool = False
    harmonic_consistency_weight: float = 1.0
    feature_level: bool = False  # Feature-level training (port from OpenSV 0.2.0): train on pre-extracted frames instead of rendered audio
    feature_audio_weight: float = 1.0
    feature_guide_weight: float = 0.1
    audio_objective: str = 'reconstruction'
    modulation_weight: float = 0.0
    capture_cache: str | None = None
    capture_iterations: int = 150
    capture_learning_rate: float = .01
    capture_only: bool = False
    optimizer: str = "auto"
    noise_augmentation: float = 0.0  # Add Gaussian noise to target audio during training (0.0-0.05)
    dropout_aperiodic: float = 0.0  # Dropout on aperiodic (high-freq/unvoiced) components (from Robust MelGAN)


def parameter_groups(voice: Voice, models, params: str) -> dict[str, list[torch.nn.Parameter]]:
    vectors = {
        "duration": lambda: [voice.duration.voice],
        "pitch": lambda: [voice.pitch.speaker],
        "acoustic": lambda: [voice.acoustic.speaker, voice.acoustic.default_style, *voice.acoustic.mode_styles],
        "vocoder": lambda: [],
    }
    speaker_vectors = {
        "duration": lambda speaker: [speaker.duration_voice],
        "pitch": lambda speaker: [speaker.pitch_speaker],
        "acoustic": lambda speaker: [speaker.acoustic_speaker, speaker.default_style, *speaker.mode_styles],
        "vocoder": lambda speaker: [],
    }
    groups: dict[str, list[torch.nn.Parameter]] = {}
    for name in models:
        key = "acoustic" if name in ("acoustic", "vocoder") else name
        if params == 'heads':
            if name != 'acoustic':
                raise ValueError('Sound heads training requires the acoustic model only')
            chosen = [*[_tensor(value) for value in vectors[name]()], *voice.acoustic.spectral_head.parameters(), *voice.acoustic.auxiliary_head.parameters()]
        else:
            chosen = [_tensor(value) for value in vectors[name]()] if params == "embeddings" else list(voice.models[name].parameters())
        for speaker in voice.speakers.values():
            chosen += speaker_vectors[name](speaker)
        groups.setdefault(key, []).extend(chosen)
    return {key: list({id(parameter): parameter for parameter in group}.values()) for key, group in groups.items() if group}


def _tensor(value) -> torch.nn.Parameter:
    return value if isinstance(value, torch.nn.Parameter) else value.value


class Trainer:
    def __init__(self, voice: Voice, train: list[Phrase], validation: list[Phrase], config: TrainConfig, log=print, on_best=None, on_final=None, journal=None, on_checkpoint=None):
        self.voice = voice
        self.on_best = on_best
        self.on_final = on_final
        self.journal = journal
        self.on_checkpoint = on_checkpoint
        self.train_phrases = train
        self.validation_phrases = validation
        self.config = config
        if config.spectral_detail:
            if not config.feature_level or config.models != ('acoustic',) or config.params != 'all':
                raise ValueError('Spectral detail requires clean features, acoustic only, and all parameters')
            if config.use_adversarial or config.modulation_weight:
                raise ValueError('Use spectral detail separately from audio adversarial or pulse feedback')
            if config.feature_critic_warmup < 0 or min(config.feature_adversarial_weight, config.feature_matching_weight) < 0:
                raise ValueError('Spectral feedback preparation and weights must be nonnegative')
            if config.fixed_noise:
                raise ValueError('Spectral detail needs varied acoustic latent noise during training')
        if config.audio_objective not in ('reconstruction', 'legacy'):
            raise ValueError('Unknown audio objective')
        if config.modulation_weight < 0 or config.modulation_weight and config.audio_objective == 'legacy':
            raise ValueError('Pulse matching requires a nonnegative weight and the reconstruction objective')
        if config.modulation_weight and not {'acoustic', 'vocoder'}.intersection(config.models):
            raise ValueError('Pulse matching requires acoustic or vocoder training')
        if config.adversarial_warmup < 0 or config.adversarial_weight < 0:
            raise ValueError('Adversarial preparation and weight must be nonnegative')
        if config.use_adversarial and not {'acoustic', 'vocoder'}.intersection(config.models):
            raise ValueError('Adversarial feedback requires acoustic or vocoder training')
        if config.feature_level:
            if "acoustic" not in config.models or "vocoder" in config.models:
                raise ValueError("Clean-feature training needs the acoustic model and a fixed vocoder")
            if any((config.use_formant_loss, config.use_harmonic_loss,
                    config.use_harmonic_consistency, config.use_variance_features,
                    config.noise_augmentation, config.dropout_aperiodic)):
                raise ValueError("Clean-feature training cannot use the separate experimental audio-loss options")
            if config.capture_iterations < 1 or config.capture_learning_rate <= 0:
                raise ValueError("Capture iterations and learning rate must be positive")
            if config.feature_audio_weight < 0 or config.feature_guide_weight < 0:
                raise ValueError("Clean-feature audio and guide weights must be nonnegative")
            if config.use_adversarial and not config.feature_audio_weight:
                raise ValueError('Adversarial feedback needs the clean-feature audio objective')
            if config.modulation_weight and not config.feature_audio_weight:
                raise ValueError('Pulse matching needs the clean-feature audio objective')
            if config.segment_frames < 1:
                raise ValueError("Training segments must contain at least one frame")
        elif config.capture_only:
            raise ValueError("Capture-only needs --clean-features")
        self.log = log
        self.device = torch.device(config.device)
        torch.backends.cudnn.allow_tf32 = False
        voice.to(self.device)
        if voice.speakers:
            voice.use(next(iter(voice.speakers)))
        for parameter in voice.parameters():
            parameter.requires_grad_(False)
        self.groups = parameter_groups(voice, config.models, config.params)
        self.parameters = [parameter for group in self.groups.values() for parameter in group]
        for parameter in self.parameters:
            parameter.requires_grad_(True)
        self.anchors = [parameter.detach().clone() for parameter in self.parameters]
        self.anchor_weights = [1.0 / float(anchor.pow(2).mean().clamp(min=1e-8)) / anchor.numel() / len(self.anchors) for anchor in self.anchors]
        clean_rate = 2e-5 if config.spectral_detail else 1e-5 if config.feature_audio_weight else 5e-5
        default_rate = 3e-3 if config.params == "embeddings" else 2e-5 if "vocoder" in config.models else clean_rate if config.feature_level else 1.5e-4
        self.rate = config.learning_rate or default_rate
        self.rate_end = config.lr_end if config.lr_end is not None else self.rate / 10 if config.params == "all" else self.rate
        optimizer = ("adam" if config.feature_level else "sgd") if config.optimizer == "auto" else config.optimizer
        if optimizer not in ("adam", "sgd"):
            raise ValueError(f"Unknown optimizer: {optimizer}")
        self.optimizer = (torch.optim.Adam(self.parameters, lr=self.rate) if optimizer == "adam" else
                          torch.optim.SGD(self.parameters, lr=self.rate, momentum=0.9, weight_decay=1e-4))
        # The old objective contains an untrained random critic and phase
        # penalties. Retain it only for explicit old-run reproduction.
        self.spectral = SpectralLoss().to(self.device) if config.audio_objective == 'legacy' else None
        self.random = random.Random(config.seed)
        # Initialize feature extractor if variance features are enabled
        self.target_frames = {}
        self.feature_extractor = None
        if config.use_variance_features:
            self.feature_extractor = VocoderFeatureExtractor(
                sample_rate=48000,
                hop_size=240,
                win_size=960,
                fft_size=960,
                num_mel_bins=128,
                hnsep_algorithm=config.hnsep_algorithm,
                hnsep_model_path=config.hnsep_model_path,
                use_energy=config.use_energy,
                use_breathiness=config.use_breathiness,
                use_voicing=config.use_voicing,
                use_tension=config.use_tension,
                device=str(self.device)
            )
        # Initialize discriminator for adversarial training
        self.discriminator = None
        self.discriminator_optimizer = None
        self.discriminator_batches = []
        self.feature_discriminator = None
        self.feature_discriminator_optimizer = None
        self.feature_discriminator_batches = []
        if config.spectral_detail:
            from .feature_discriminator import FeatureDiscriminator
            devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == 'cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(config.seed)
                self.feature_discriminator = FeatureDiscriminator().to(self.device)
            self.feature_discriminator_optimizer = torch.optim.Adam(self.feature_discriminator.parameters(), lr=2e-4, betas=(.5, .9))
        if config.use_adversarial:
            devices=[self.device.index or torch.cuda.current_device()] if self.device.type=='cuda' else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(config.seed)
                self.discriminator = Discriminator(sample_rate=48000, hop=240).to(self.device)
            self.discriminator_optimizer = torch.optim.Adam(
                self.discriminator.parameters(), lr=1e-4
            )
        # Initialize formant loss
        self.formant_loss_fn = None
        if config.use_formant_loss:
            self.formant_loss_fn = FormantLoss(
                sample_rate=48000, hop=240, weight=config.formant_weight
            ).to(self.device)
        # Initialize harmonic noise loss
        self.harmonic_loss_fn = None
        if config.use_harmonic_loss:
            self.harmonic_loss_fn = HarmonicNoiseLoss(
                samplerate=48000, algorithm=config.hnsep_algorithm,
                model_path=config.hnsep_model_path, weight=1.0
            ).to(self.device)
        # Initialize harmonic consistency loss
        self.harmonic_consistency_fn = None
        if config.use_harmonic_consistency:
            self.harmonic_consistency_fn = HarmonicConsistencyLoss(
                sample_rate=48000, weight=config.harmonic_consistency_weight
            ).to(self.device)

    def eligible(self, model: str, phrases: list[Phrase]) -> list[Phrase]:
        if model == "pitch":
            return [phrase for phrase in phrases if phrase.syllables and phrase.utterance.train_pitch]
        if model == "duration":
            return [phrase for phrase in phrases if phrase.syllables and not phrase.transpose]
        return [phrase for phrase in phrases if not phrase.transpose]

    def acoustic_terms(self, phrase: Phrase, train_vocoder: bool, full: bool = False) -> dict[str, torch.Tensor]:
        self.voice.use(phrase.utterance.speaker)
        acoustic, vocoder = self.voice.acoustic, self.voice.vocoder
        hz, voiced = phrase.frame_f0()
        log_f0 = torch.from_numpy(np.log(hz).astype(np.float32)).to(self.device)
        seed = self.random.getrandbits(32) if (self.discriminator is not None or self.feature_discriminator is not None) and not full else 5489 if full or self.config.fixed_noise else None
        output = acoustic(phrase.timed_phonemes(), log_f0, seed=seed, mode_weights=mode_weights(acoustic, phrase.utterance.style))
        frames = output.frames
        target_voicing = torch.from_numpy(voiced.astype(np.float32)).to(self.device)
        target_f0 = torch.from_numpy(hz.astype(np.float32)).to(self.device)
        # Freeze F0 channel to target (prevents phase incoherence from wrong F0)
        frames = torch.cat([target_voicing.unsqueeze(1), target_f0.unsqueeze(1), frames[:, 2:]], dim=1)
        if (full or train_vocoder and 'acoustic' not in self.config.models) and (self.config.feature_level or self.config.audio_objective == 'reconstruction'):
            # Validation must hear the model's own voiced/unvoiced decisions,
            # just as Flat does. Teacher voicing is only a training aid.
            frames = torch.cat([output.frames[:,:1],target_f0.unsqueeze(1),output.frames[:,2:]],dim=1)

        # Captures guide the features, but their distance is not a perceptual
        # metric. Train and select against the same sound objective that made
        # the independent reconstruction work.
        if self.config.feature_level:
            # Look up pre-extracted target frames
            target_frames = self.target_frames.get(phrase_target_key(phrase))
            if target_frames is not None:
                target_frames = target_frames.to(self.device, frames.dtype)
                if target_frames.shape[0] != frames.shape[0]:
                    raise ValueError('Captured target does not match the phrase')
                physical = torch.cat([target_frames[:,:1],target_frames[:,2:]],dim=1)
                target_normalized = acoustic.acoustic_normalizer.normalize(physical,clamp=False)
                frame_loss = F.l1_loss(output.normalized[:,1:],target_normalized[:,1:])
                terms = {"total": frame_loss, "feature": frame_loss}
                predicted_voicing = acoustic.acoustic_normalizer.denormalize(output.normalized)[:,0]
                terms["voicing"] = F.binary_cross_entropy(
                    predicted_voicing.clamp(1e-4, 1 - 1e-4),
                    target_voicing.clamp(1e-4, 1 - 1e-4)
                )
                if self.config.feature_audio_weight or full and self.feature_discriminator is not None:
                    from .modulation_loss import SoundObjective
                    # A fresh chunk resets oscillator phase and the residual
                    # noise stream. Even good captured frames then reconstruct
                    # differently. Keep the complete phrase state, as Flat does.
                    if torch.is_grad_enabled() and frames.requires_grad:
                        from torch.utils.checkpoint import checkpoint
                        samples = checkpoint(lambda value: vocoder(value, deterministic_noise=True).samples,
                                             frames, use_reentrant=False)
                    else:
                        samples = vocoder(frames, deterministic_noise=True).samples
                    audio = torch.from_numpy(phrase.audio()).to(self.device, samples.dtype)
                    objective = SoundObjective(audio, target_f0, target_voicing.bool(),
                                               vocoder.hop, vocoder.sample_rate,self.config.modulation_weight)
                    sound = objective(samples)
                    terms.update(sound)
                    terms['total'] = (1. if full and self.feature_discriminator is not None else self.config.feature_audio_weight) * sound['total']
                    terms['acoustic'] = terms['total'] + self.config.feature_guide_weight*frame_loss + self.config.voicing_weight*terms['voicing']
                else:
                    # Explicit legacy ablation, also useful for old-run reproduction.
                    terms['acoustic'] = frame_loss + self.config.voicing_weight * terms['voicing']
                if full:
                    terms['voicing_error'] = ((predicted_voicing > .5) != (target_voicing > .5)).float().mean()
                if self.discriminator is not None and not full and self.config.feature_audio_weight:
                    terms['adversarial'] = self._generator_feedback(samples,audio)
                    terms['acoustic'] = terms['acoustic'] + self.config.adversarial_weight*terms['adversarial']
                if self.feature_discriminator is not None and not full:
                    from .feature_discriminator import generator_feedback
                    real, fake, condition = self._feature_pair(phrase, output.spectrum, target_normalized, log_f0, target_voicing)
                    adversarial, matching = generator_feedback(self.feature_discriminator, real, fake, condition)
                    self.feature_discriminator_batches.append((real.detach(), fake.detach(), condition.detach()))
                    terms['feature_adversarial'], terms['feature_matching'] = adversarial, matching
                    terms['acoustic'] = terms['acoustic'] + self.config.feature_adversarial_weight*adversarial + self.config.feature_matching_weight*matching
                return terms
            raise ValueError('Feature training requires a captured target for this phrase')
        # Dropout on aperiodic components (from Robust MelGAN paper):
        # - Unvoiced frames (voicing < 0.5): dropout on all acoustic features
        # - Voiced frames (voicing >= 0.5): dropout on upper half of features
        if self.config.dropout_aperiodic > 0 and not full:
            voicing_mask = (target_voicing < 0.5).unsqueeze(1)
            # Channel 0 = voicing (replaced with target), Channel 1 = F0 (must NOT be dropped)
            # Channels 2: = acoustic features (can be dropped)
            acoustic_features = frames[:, 2:]
            unvoiced_dropout = torch.nn.functional.dropout(
                acoustic_features, p=self.config.dropout_aperiodic, training=True
            )
            n_feat = acoustic_features.shape[1]
            half = n_feat // 2
            voiced_features = acoustic_features.clone()
            voiced_features[:, half:] = torch.nn.functional.dropout(
                voiced_features[:, half:], p=self.config.dropout_aperiodic, training=True
            )
            dropped_features = torch.where(
                voicing_mask.expand_as(acoustic_features),
                unvoiced_dropout,
                voiced_features
            )
            frames = torch.cat([target_voicing.unsqueeze(1), frames[:, 1:2], dropped_features], dim=1)
        if not train_vocoder and "acoustic" not in self.config.models:
            frames = frames.detach()
        count = len(hz)
        # Use full phrases instead of random segments to preserve harmonic coherence
        width = count
        first = 0
        margin = 0
        begin, end = 0, count
        if not train_vocoder and torch.is_grad_enabled() and frames.requires_grad:
            from torch.utils.checkpoint import checkpoint
            rendered = checkpoint(lambda value: vocoder(value, deterministic_noise=full or self.config.fixed_noise).samples,
                                  frames[begin:end], use_reentrant=False)
        else:
            rendered = vocoder(frames[begin:end], deterministic_noise=full or self.config.fixed_noise).samples
        hop = vocoder.hop
        predicted = rendered[(first - begin) * hop:(first - begin + width) * hop]
        audio = phrase.audio()[first * hop:(first + width) * hop]
        target = torch.from_numpy(audio).to(self.device, predicted.dtype)
        # Data augmentation: add Gaussian noise to target to prevent overfitting
        if self.config.noise_augmentation > 0:
            target = target + torch.randn_like(target) * self.config.noise_augmentation
        weights = None
        if not full and self.config.consonant_weight != 1.0:
            per_frame = np.repeat([self._phone_weight(phone.language, phone.symbol) for phone in phrase.phones], phrase.phone_frames)
            weights = torch.from_numpy(np.repeat(per_frame[first:first + width], hop).astype(np.float32)).to(self.device, predicted.dtype)
        if self.config.audio_objective == 'legacy':
            terms = self.spectral(predicted, target, weights)
        else:
            from .modulation_loss import SoundObjective
            terms = SoundObjective(target,target_f0[first:first+width],target_voicing[first:first+width].bool(),
                                   vocoder.hop,vocoder.sample_rate,self.config.modulation_weight)(predicted)
        voicing = acoustic.acoustic_normalizer.denormalize(output.normalized)[:, 0].clamp(1e-4, 1 - 1e-4)
        terms["voicing"] = F.binary_cross_entropy(voicing, target_voicing)
        # Formant-preserving loss (option 5): penalize formant smearing
        if self.formant_loss_fn is not None:
            terms["formant"] = self.formant_loss_fn(predicted, target)
        else:
            terms["formant"] = predicted.new_zeros(())
        # Harmonic-to-noise loss: penalize harmonic structure mismatch
        if self.harmonic_loss_fn is not None:
            terms["harmonic_extra"] = self.harmonic_loss_fn(
                predicted, target,
                torch.from_numpy(hz[first:first + width]).to(self.device, predicted.dtype),
                torch.from_numpy(voiced[first:first + width]).to(self.device),
            )
        else:
            terms["harmonic_extra"] = predicted.new_zeros(())
        # Harmonic consistency loss: penalize harmonic structure mismatch
        if self.harmonic_consistency_fn is not None:
            terms["harmonic_consistency"] = self.harmonic_consistency_fn(predicted, target)
        else:
            terms["harmonic_consistency"] = predicted.new_zeros(())
        terms["acoustic"] = (
            terms["total"]
            + self.config.voicing_weight * terms["voicing"]
            + terms["formant"]
            + self.config.harmonic_weight * terms["harmonic_extra"]
            + self.config.harmonic_consistency_weight * terms["harmonic_consistency"]
        )
        if self.discriminator is not None and not full:
            terms['adversarial'] = self._generator_feedback(predicted,target)
            terms['acoustic'] = terms['acoustic'] + self.config.adversarial_weight*terms['adversarial']
        if full:
            terms["voicing_error"] = ((voicing > 0.5) != (target_voicing > 0.5)).float().mean()
            terms.update(acoustic_metrics(predicted.detach(), target, self._frame_groups(phrase)))
            segment = slice(first, first + width)
            segment_hz = torch.from_numpy(hz[segment]).to(self.device, predicted.dtype)
            segment_voiced = torch.from_numpy(voiced[segment]).to(self.device)
            contrast = harmonic_contrast(predicted, segment_hz, segment_voiced, hop)
            reference = harmonic_contrast(target, segment_hz, segment_voiced, hop)
            terms["harmonic"] = contrast_error(contrast, reference)
            for (low, high), bias in zip(BANDS, (contrast - reference).detach()):
                terms[f"harmonic_bias_{low / 1000:g}_{high / 1000:g}k"] = bias
            ratios = envelope_modulation(predicted, segment_hz, segment_voiced, hop) / envelope_modulation(target, segment_hz, segment_voiced, hop)
            usable = torch.isfinite(ratios) & (ratios > 0)
            terms["modulation"] = torch.log(ratios[usable]).abs().mean() if usable.any() else predicted.new_zeros(())
            for (low, high), ratio in zip(MODULATION_BANDS, ratios.detach()):
                terms[f"modulation_ratio_{low / 1000:g}_{high / 1000:g}k"] = ratio
        return terms

    def _generator_feedback(self,predicted,target):
        width=min(predicted.numel(),max(2048,self.config.segment_frames*self.voice.vocoder.hop))
        first=self.random.randrange(predicted.numel()-width+1)
        fake,real=predicted[first:first+width],target[first:first+width]
        loss=generator_adversarial_loss(self.discriminator,fake,real)
        self.discriminator_batches.append((real.detach(),fake.detach()))
        return loss

    def _prepare_discriminator(self):
        if not self.config.adversarial_warmup:return
        phrases=self.eligible('acoustic',self.train_phrases)
        if not phrases:raise ValueError('Adversarial training needs audio training phrases')
        self.log('Preparing sound-quality feedback...')
        cache=[]
        for phrase in self.random.sample(phrases,min(32,len(phrases))):
            self.discriminator_batches=[]
            with torch.no_grad():self.acoustic_terms(phrase,'vocoder' in self.config.models,full=False)
            cache.extend(self.discriminator_batches)
        self.discriminator_batches=[]
        if not cache:raise ValueError('Adversarial audio feedback is disabled by these loss settings')
        for step in range(self.config.adversarial_warmup):
            self.discriminator_optimizer.zero_grad()
            real,fake=self.random.choice(cache)
            loss=discriminator_loss(self.discriminator,real,fake)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite sound-quality feedback loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(),self.config.gradient_clip,error_if_nonfinite=True)
            self.discriminator_optimizer.step()
            if (step+1)%20==0 or step+1==self.config.adversarial_warmup:
                self.log(f'feedback preparation {step+1}/{self.config.adversarial_warmup}: {float(loss.detach()):.4f}')
                self._record(dict(stage='critic',completed=step+1,total=self.config.adversarial_warmup))

    def _feature_pair(self, phrase, spectrum, target_normalized, log_f0, voicing):
        from .feature_discriminator import crop_pair
        pitch = self.voice.acoustic.pitch_normalizer.normalize(log_f0[:, None])
        condition = torch.cat((pitch, voicing[:, None]), 1)
        return crop_pair(target_normalized[:, 2:66], spectrum, condition, self.random)

    def _update_feature_discriminator(self, pairs):
        from .feature_discriminator import discriminator_loss
        self.feature_discriminator_optimizer.zero_grad(set_to_none=True)
        total = 0.
        for real, fake, condition in pairs:
            loss = discriminator_loss(self.feature_discriminator, real, fake, condition)/len(pairs)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite spectral-detail discriminator loss')
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(self.feature_discriminator.parameters(), 10., error_if_nonfinite=True)
        self.feature_discriminator_optimizer.step()
        return total

    def _prepare_feature_discriminator(self):
        from .feature_discriminator import crop_pair
        phrases = self.eligible('acoustic', self.train_phrases)
        if not phrases:
            raise ValueError('Spectral detail needs training phrases')
        cache = []
        with torch.no_grad():
            for phrase in phrases:
                self.voice.use(phrase.utterance.speaker)
                acoustic = self.voice.acoustic
                target = self.target_frames[phrase_target_key(phrase)].to(self.device)
                real = acoustic.acoustic_normalizer.normalize(torch.cat((target[:, :1], target[:, 2:]), 1), clamp=False)[:, 2:66]
                hz, voiced = phrase.frame_f0()
                pitch = torch.from_numpy(np.log(hz).astype(np.float32)).to(self.device)
                fake = acoustic(phrase.timed_phonemes(), pitch, seed=5489,
                                mode_weights=mode_weights(acoustic, phrase.utterance.style)).spectrum
                condition = torch.cat((acoustic.pitch_normalizer.normalize(pitch[:, None]),
                                       torch.from_numpy(voiced.astype(np.float32)).to(self.device)[:, None]), 1)
                cache.append((real.cpu(), fake.cpu(), condition.cpu()))
            # Validation recordings must not set the training distribution.
            samples = torch.cat([pair[0] for pair in cache])
            self.feature_discriminator.mean.copy_(samples.mean(0))
            self.feature_discriminator.scale.copy_(samples.std(0, unbiased=False).clamp_min(.03))
        for step in range(self.config.feature_critic_warmup):
            pairs = [crop_pair(*(x.to(self.device) for x in self.random.choice(cache)), self.random) for _ in range(4)]
            loss = self._update_feature_discriminator(pairs)
            if (step+1) % 50 == 0 or step+1 == self.config.feature_critic_warmup:
                self.log(f'spectral feedback preparation {step+1}/{self.config.feature_critic_warmup}: {loss:.4f}')
                self._record(dict(stage='feature_critic', completed=step+1, total=self.config.feature_critic_warmup))

    def _frame_groups(self, phrase: Phrase) -> np.ndarray:
        phone_sets = self.voice.acoustic.phone_sets
        groups = []
        for phone, count in zip(phrase.phones, phrase.phone_frames):
            phone_set = phone_sets[find_language(phone_sets, phone.language)]
            groups += [group_of(phone_set.categories[phone_set.symbols.index(phone.symbol)])] * count
        return np.array(groups)

    def _phone_weight(self, language: str, symbol: str) -> float:
        phone_sets = self.voice.acoustic.phone_sets
        phone_set = phone_sets[find_language(phone_sets, language)]
        category = phone_set.categories[phone_set.symbols.index(symbol)]
        return 1.0 if category in ("vowel", "diphthong", "silence", "breath") else self.config.consonant_weight

    def duration_terms(self, phrase: Phrase) -> dict[str, torch.Tensor]:
        self.voice.use(phrase.utterance.speaker)
        model = self.voice.duration
        inputs = model.prepare(phrase.syllables)
        predicted = interval_log_fractions(model(inputs), inputs)
        target_seconds = torch.tensor(phrase.syllable_targets, dtype=torch.float32, device=self.device)
        target = interval_log_fractions(torch.log(target_seconds), inputs)
        return {"duration": torch.mean((predicted - target) ** 2)}

    def pitch_terms(self, phrase: Phrase) -> dict[str, torch.Tensor]:
        self.voice.use(phrase.utterance.speaker)
        model = self.voice.pitch
        notes, phonemes, midi, mask = phrase.pitch_example()
        inputs = model.prepare(notes, phonemes, self.config.rap_languages)
        count = min(inputs.frames, len(midi))
        scale = model.note_normalizer.scale[2]
        predicted = model(inputs)[:count] * scale
        target = model.normalize_pitch(torch.from_numpy(midi[:count] + inputs.transpose).to(self.device)) * scale
        weights = torch.from_numpy(mask[:count].astype(np.float32)).to(self.device)
        voiced = weights.sum().clamp(min=1.0)
        slow_predicted, slow_target = _low_pass(predicted), _low_pass(target)
        melody = (torch.abs(slow_predicted - slow_target) * weights).sum() / voiced
        fast_predicted, fast_target = (predicted - slow_predicted) * weights, (target - slow_target) * weights
        motion = (_motion_spectrum(fast_predicted) - _motion_spectrum(fast_target)).abs().mean()
        frame_error = (torch.abs(predicted - target) * weights).sum() / voiced
        ratio = fast_predicted.detach().abs().sum() / fast_target.abs().sum().clamp(min=1e-6)
        return {"pitch": melody + motion, "pitch_semitones": frame_error, "pitch_melody": melody, "pitch_motion": ratio}

    def anchor_penalty(self) -> torch.Tensor:
        return sum(torch.sum((parameter - anchor) ** 2) * weight for parameter, anchor, weight in zip(self.parameters, self.anchors, self.anchor_weights))

    def step_terms(self, model: str, phrase: Phrase, full: bool = False) -> dict[str, torch.Tensor]:
        if model in ("acoustic", "vocoder"):
            return self.acoustic_terms(phrase, model == "vocoder", full)
        if model == "duration":
            return self.duration_terms(phrase)
        return self.pitch_terms(phrase)

    def loss_key(self, model: str) -> str:
        return "acoustic" if model in ("acoustic", "vocoder") else model

    def evaluate(self) -> dict[str, float]:
        totals: dict[str, list[float]] = {}
        audio_models = [m for m in self.config.models if m in ("acoustic", "vocoder")][:1]
        other = [m for m in self.config.models if m in ("duration", "pitch")]
        with torch.no_grad():
            for model in audio_models + other:
                for phrase in self.eligible(model, self.validation_phrases):
                    for key, value in self.step_terms(model, phrase, full=True).items():
                        totals.setdefault(key, []).append(float(value))
        return {key: float(np.nanmean(values)) if not np.isnan(values).all() else math.nan for key, values in totals.items()}

    def _capture_feature_targets(self):
        config = self.config
        from .capture_cache import CaptureCache, capture_context
        from .vocoder_analysis import extract_target_frames
        vocoder = self.voice.vocoder
        all_phrases = self.eligible("acoustic", self.train_phrases + self.validation_phrases)
        # The research runner can supply a complete set of already checked targets.
        if all(phrase_target_key(p) in self.target_frames for p in all_phrases):
            return
        cache = CaptureCache(config.capture_cache, capture_context(self.voice, config)) if config.capture_cache else None
        self.log("Preparing clean features: fitting recordings through the fixed vocoder.")
        self.log(f"feature capture 0/{len(all_phrases)}")
        self._record(dict(stage="capture", completed=0, total=len(all_phrases)))
        for idx, phrase in enumerate(all_phrases):
            try:
                if phrase_target_key(phrase) in self.target_frames:
                    continue
                self.voice.use(phrase.utterance.speaker)
                hz, voiced = phrase.frame_f0()
                if len(hz) == 0:
                    raise ValueError("Phrase has no pitch frames")
                timing = vocoder._timing(hz.astype(np.float32))
                audio_array = phrase.audio()
                audio = torch.from_numpy(audio_array).to(self.device)
                # Use acoustic model's prediction as initial guess
                with torch.no_grad():
                    log_f0 = torch.from_numpy(np.log(hz.astype(np.float32))).to(self.device)
                    out = self.voice.acoustic(phrase.timed_phonemes(), log_f0,seed=5489,
                                              mode_weights=mode_weights(self.voice.acoustic,phrase.utterance.style))
                    initial_frames = out.frames.clone()
                key = cache.key(phrase_target_key(phrase), audio_array, hz, voiced,
                                initial_frames.cpu().numpy()) if cache else None
                stored = cache.load(key, len(hz)) if cache else None
                if stored is None:
                    frames = extract_target_frames(
                        vocoder, audio, hz, voiced, timing,
                        initial_frames=initial_frames,
                        iterations=config.capture_iterations, lr=config.capture_learning_rate, device=str(self.device)
                    ).cpu()
                    if cache:
                        cache.save(key, frames.numpy(), {})
                else:
                    frames = torch.from_numpy(stored[0])
                np.testing.assert_array_equal(frames[:, 0].cpu().numpy(), voiced.astype(np.float32))
                np.testing.assert_array_equal(frames[:, 1].cpu().numpy(), hz.astype(np.float32))
                self.target_frames[phrase_target_key(phrase)] = frames.cpu()
                reused = stored is not None
                self.log(f"feature capture {idx+1}/{len(all_phrases)} ({'reused' if reused else 'saved'}): {phrase.utterance.name}")
                self._record(dict(stage="capture", completed=idx+1, total=len(all_phrases), reused=reused,
                                  phrase=list(phrase_target_key(phrase))))
            except Exception as e:
                raise RuntimeError(f"Failed to capture phrase {phrase.utterance.name} at {phrase.start}") from e

    def run(self, resume: dict | None = None) -> list[dict]:
        config = self.config
        history = []
        best: dict[str, tuple[float, int, list[torch.Tensor]]] = {}
        start = 0
        # Captures must always start from the original source voice, including on
        # resume. Restoring trained weights first silently changes cache keys.
        if config.feature_level:
            self._capture_feature_targets()
            if config.capture_only:
                self.log("Clean feature capture complete; training has not started.")
                self._record(dict(stage="captured", completed=len(self.target_frames)))
                return history
        self._record(dict(stage="training", step=resume["step"] if resume else 0, total=config.steps))
        if resume is not None:
            start, history, best = resume["step"], resume["history"], resume["best"]
            self._restore({key: resume["weights"][key] for key in self.groups})
            self.optimizer.load_state_dict(resume["optimizer"])
            self.random.setstate(resume["random"])
            if self.discriminator is not None:
                if not resume.get('discriminator') or not resume.get('discriminator_optimizer'):
                    raise ValueError('This checkpoint has no trained adversarial state; use a new run')
                self.discriminator.load_state_dict(resume['discriminator'])
                self.discriminator_optimizer.load_state_dict(resume['discriminator_optimizer'])
            if self.feature_discriminator is not None:
                if not resume.get('feature_discriminator') or not resume.get('feature_discriminator_optimizer'):
                    raise ValueError('This checkpoint has no spectral-detail feedback state; use a new run')
                self.feature_discriminator.load_state_dict(resume['feature_discriminator'])
                self.feature_discriminator_optimizer.load_state_dict(resume['feature_discriminator_optimizer'])
            self.log(f"resumed at step {start}")
        if resume is None and self.validation_phrases:
            metrics = self.evaluate()
            self.log(f"step 0 validation: {_format(metrics)}")
            self._record({"step": 0, "validation": metrics})
            history.append({"step": 0, **metrics})
            best = {key: (self._selection(key, metrics), 0, self._snapshot(group)) for key, group in self.groups.items() if key in metrics}
        if resume is None and self.discriminator is not None:
            self._prepare_discriminator()
            self._record(dict(stage='training',step=start,total=config.steps))
        if resume is None and self.feature_discriminator is not None:
            self._prepare_feature_discriminator()
            self._record(dict(stage='training', step=start, total=config.steps))
        started = time.time()
        running: dict[str, list[float]] = {}
        audio_model = "vocoder" if "vocoder" in config.models else "acoustic"
        self.pools = {model: self._pools(model) for model in config.models}

        schedule = [m for m in config.models if m in ("duration", "pitch")] + ([audio_model] if any(m in ("acoustic", "vocoder") for m in config.models) else [])
        # Time-based training (ported from OpenSV 0.2.0): train for N seconds
        # instead of a fixed number of steps
        if config.seconds is not None:
            total_steps = 10**9  # effectively unlimited
        else:
            total_steps = config.steps
        step = start
        while True:
            step += 1
            if step > total_steps:
                break
            if config.seconds is not None:
                elapsed = time.time() - started
                if elapsed >= config.seconds:
                    break
            rate = learning_rate(step, config.steps if config.seconds is None else step, self.rate, config.warmup, self.rate_end)
            for group in self.optimizer.param_groups:
                group["lr"] = rate
            self.optimizer.zero_grad()
            self.discriminator_batches = []
            self.feature_discriminator_batches = []
            loss = self.parameters[0].new_zeros(())
            for model in schedule:
                pools = self.pools[model]
                if not pools:
                    continue
                for _ in range(config.batch):
                    phrases, weights = self.random.choices(pools, weights=[pool[2] for pool in pools])[0][:2]
                    terms = self.step_terms(model, self.random.choices(phrases, weights=weights)[0])
                    loss = loss + terms[self.loss_key(model)] / config.batch
                    for key, value in terms.items():
                        running.setdefault(key, []).append(float(value.detach()))
            penalty = self.anchor_penalty()
            loss = loss + config.anchor * penalty
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters, config.gradient_clip)
            self.optimizer.step()
            if self.feature_discriminator is not None and self.feature_discriminator_batches:
                value = self._update_feature_discriminator(self.feature_discriminator_batches)
                running.setdefault('feature_discriminator', []).append(value)
                self.feature_discriminator_batches = []
            # Reuse the same continuous, pre-update waveforms seen by the
            # generator. Restarting a vocoder on a cropped frame sequence would
            # give the critic a different oscillator/noise state.
            if self.discriminator is not None and self.discriminator_batches:
                self.discriminator_optimizer.zero_grad()
                for real_audio,fake_audio in self.discriminator_batches:
                    d_loss = discriminator_loss(self.discriminator, real_audio, fake_audio)/len(self.discriminator_batches)
                    if not torch.isfinite(d_loss):raise FloatingPointError('Nonfinite adversarial discriminator loss')
                    d_loss.backward()
                    running.setdefault('discriminator',[]).append(float(d_loss.detach()))
                torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), config.gradient_clip,error_if_nonfinite=True)
                self.discriminator_optimizer.step()
                self.discriminator_batches = []
            running.setdefault("anchor", []).append(float(penalty.detach()))
            if step % config.log_every == 0:
                seconds = (time.time() - started) / (step - start)
                means = {k: float(np.mean(v)) for k, v in running.items()}
                if config.seconds is not None:
                    self.log(f"step {step} ({seconds:.2f}s/step): {_format(means)}")
                else:
                    self.log(f"step {step}/{config.steps} ({seconds:.2f}s/step): {_format(means)}")
                self._record({"step": step, "seconds_per_step": seconds, "lr": rate, **means})
                running = {}
            if step % config.evaluate_every == 0 or step == config.steps:
                if self.validation_phrases:
                    metrics = self.evaluate()
                    self.log(f"step {step} validation: {_format(metrics)}")
                    self._record({"step": step, "validation": metrics})
                    history.append({"step": step, **metrics})
                    improved = [key for key in best if self._selection(key, metrics) < best[key][0]]
                    for key in improved:
                        best[key] = (self._selection(key, metrics), step, self._snapshot(self.groups[key]))
                    if improved and self.on_best is not None:
                        current = {key: self._snapshot(self.groups[key]) for key in best}
                        self._restore({key: entry[2] for key, entry in best.items()})
                        self.on_best(step)
                        self._restore(current)
                if self.on_checkpoint is not None:
                    self.on_checkpoint({"step": step, "history": history, "best": best, "random": self.random.getstate(),
                                        "weights": {key: self._snapshot(group) for key, group in self.groups.items()}, "optimizer": self.optimizer.state_dict(),
                                        'discriminator':self.discriminator.state_dict() if self.discriminator else None,
                                        'discriminator_optimizer':self.discriminator_optimizer.state_dict() if self.discriminator_optimizer else None,
                                        'feature_discriminator':self.feature_discriminator.state_dict() if self.feature_discriminator else None,
                                        'feature_discriminator_optimizer':self.feature_discriminator_optimizer.state_dict() if self.feature_discriminator_optimizer else None})
        if self.on_final is not None:
            self.on_final(step - 1)
        self._restore({key: entry[2] for key, entry in best.items()})
        for key, (_, step, _) in best.items():
            self.log(f"kept the {key} weights from step {step}, its best validation score")
        return history

    def _pools(self, model: str) -> list[tuple[list[Phrase], list[int] | None, float]]:
        by_speaker: dict[str | None, list[Phrase]] = {}
        for phrase in self.eligible(model, self.train_phrases):
            by_speaker.setdefault(phrase.utterance.speaker, []).append(phrase)
        pools = []
        for phrases in by_speaker.values():
            frames = [phrase.frames for phrase in phrases]
            pools.append((phrases, frames if model in ("acoustic", "vocoder") else None, sum(frames) ** self.config.speaker_balance))
        return pools

    def _record(self, record: dict) -> None:
        if self.journal is not None:
            self.journal(record)

    def _selection(self, key: str, metrics: dict[str, float]) -> float:
        if key == "acoustic":
            return metrics["total"] + self.config.voicing_weight * metrics["voicing"]
        return metrics[key]

    @staticmethod
    def _snapshot(group: list[torch.Tensor]) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in group]

    def _restore(self, snapshots: dict[str, list[torch.Tensor]]) -> None:
        with torch.no_grad():
            for key, values in snapshots.items():
                for parameter, value in zip(self.groups[key], values):
                    parameter.copy_(value)


_LOW_PASS = None


def _low_pass(curve: torch.Tensor, cutoff_hz: float = 3.0, frame_rate: float = 200.0) -> torch.Tensor:
    global _LOW_PASS
    if _LOW_PASS is None or _LOW_PASS.device != curve.device:
        taps = torch.arange(-64, 65, dtype=torch.float32, device=curve.device)
        kernel = torch.sinc(2 * cutoff_hz / frame_rate * taps) * torch.hann_window(129, periodic=False, device=curve.device)
        _LOW_PASS = (kernel / kernel.sum()).view(1, 1, -1)
    padded = F.pad(curve.view(1, 1, -1), (64, 64), mode="replicate")
    return F.conv1d(padded, _LOW_PASS).view(-1)


def _motion_spectrum(curve: torch.Tensor) -> torch.Tensor:
    window = torch.hann_window(128, device=curve.device)
    padded = F.pad(curve, (0, max(0, 128 - len(curve))))
    return torch.stft(padded, 128, 16, window=window, return_complex=True).abs()


def learning_rate(step: int, steps: int, rate: float, warmup: int = 0, end: float | None = None) -> float:
    ramp = min(1.0, step / warmup) if warmup else 1.0
    if end is None:
        return ramp * rate
    return ramp * (end + (rate - end) * 0.5 * (1 + math.cos(math.pi * min(step / steps, 1.0))))


def _format(metrics: dict[str, float]) -> str:
    return " ".join(f"{key}={value:.4f}" for key, value in sorted(metrics.items()) if not math.isnan(value))


def level_gain(voice: Voice, phrases: list[Phrase], device: torch.device, limit: int = 24) -> float:
    sample = phrases[::max(1, len(phrases) // limit)][:limit]
    rendered_energy = recorded_energy = 0.0
    with torch.no_grad():
        for phrase in sample:
            voice.use(phrase.utterance.speaker)
            hz, _ = phrase.frame_f0()
            frames = voice.acoustic(phrase.timed_phonemes(), torch.from_numpy(np.log(hz).astype(np.float32)).to(device),
                                    seed=5489, mode_weights=mode_weights(voice.acoustic, phrase.utterance.style)).frames
            rendered_energy += float(np.sum(voice.vocoder(frames, deterministic_noise=True).samples.cpu().numpy() ** 2))
            recorded_energy += float(np.sum(phrase.audio() ** 2))
    return float(np.sqrt(rendered_energy / max(recorded_energy, 1e-12)))


def mode_weights(acoustic, style: str | None) -> torch.Tensor | None:
    if style is None:
        return None
    weights = torch.zeros(len(acoustic.vocal_modes))
    weights[acoustic.vocal_modes.index(style)] = 1.0
    return weights


def mode_levels(voice: Voice, phrases: list[Phrase], device: torch.device, limit: int = 24) -> dict[str, float]:
    sample = phrases[::max(1, len(phrases) // limit)][:limit]
    energies = {}
    with torch.no_grad():
        for style in [None, *voice.acoustic.vocal_modes]:
            energies[style] = 0.0
            for phrase in sample:
                hz, _ = phrase.frame_f0()
                frames = voice.acoustic(phrase.timed_phonemes(), torch.from_numpy(np.log(hz).astype(np.float32)).to(device), mode_weights=mode_weights(voice.acoustic, style)).frames
                energies[style] += float(torch.sum(voice.vocoder(frames).samples ** 2))
    return {style: 0.5 * float(np.log(energies[style] / energies[None])) for style in voice.acoustic.vocal_modes}


def apply_gain(phrases: list[Phrase], gain: float) -> None:
    for utterance in {id(phrase.utterance): phrase.utterance for phrase in phrases}.values():
        utterance.audio = utterance.audio * np.float32(gain)
