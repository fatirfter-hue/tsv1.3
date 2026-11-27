# TrainSV

TrainSV finetunes the duration, pitch, acoustic, and optional vocoder models of a supported Synthesizer V AI voice using a labelled singing dataset. Use the official browser UI or the `trainsv` CLI for the same workflow.

Model loading supports DNNI V1, V2, and legacy AES-encrypted V3 wrappers in both standalone model files and embedded NOFS models. Legacy V3 models are decrypted in memory and exported using their inner V1 or V2 format. SV2's signed V3 property containers use a different format and are not supported. Voice metadata and model architecture compatibility requirements still apply. Python installation includes `cryptography`; building the optional C++ parity engine also requires OpenSSL development libraries discoverable by CMake.

The documentation covers Linux, macOS, and Windows and interleaves web UI instructions with equivalent CLI examples. CLI examples use single lines for Bash, Zsh, PowerShell, and Command Prompt. See [platform setup](docs/getting-started.md#1-prepare-the-environment) and [portable commands and locations](docs/command-reference.md#portable-commands-and-locations). All locations in angle brackets are placeholders for resources you choose. Replace the entire placeholder, including its brackets, before running a command.

| Guide | What you will learn |
| --- | --- |
| [Getting started](docs/getting-started.md) | Install TrainSV, open the UI, inspect a voice, and complete a first run |
| [Datasets](docs/datasets.md) | Import recordings, prepare notes, map phonemes, and organize languages and vocal modes |
| [Training](docs/training.md) | Select models, tune settings, monitor progress, and resume a run |
| [Evaluation and export](docs/evaluation-and-export.md) | Compare voices, interpret metrics, save outputs, and build an installable package |
| [Advanced workflows](docs/advanced-workflows.md) | Train several speakers, search pitch models, generate synthetic data, and initialize a language |
| [Command reference](docs/command-reference.md) | Look up every command and its options |
| [Troubleshooting](docs/troubleshooting.md) | Diagnose setup, dataset, training, UI, and export problems |

Start with [Getting started](docs/getting-started.md). Keep the separate [Troubleshooting guide](docs/troubleshooting.md) available when a command fails or a result sounds wrong.

French and Vietnamese can be finetuned as custom languages (`--language fr`/`french`, `vi`/`vietnamese`). Their phone specifications for `add-language` and the corpus preparation, training and export scripts are in `languages/french/` (Millefeuille inventory) and `languages/vietnamese/` (dsdict-vi inventory; `Q`/`vf` share the stock closure `cl`, `exh` the stock silence).

## Modded training features

### A new voice in one automatic two-pass run

In the desktop UI, choose your starting voice and prepared dataset, then click **Use two-pass settings for a new voice** in Train. Give the voice a new name, output and run folder, then press Train once. The preset uses **2,000 initial steps**, followed automatically by feature preparation and **400 spectral-detail steps**. The main Steps/Advanced fields control the initial pass; the separate second-pass fields control the refinement. Your automatic Flat-comparison preference is preserved. The preset clears an old dataset's capture-folder selection.

SOLARIA `info.112.nofs` is a supported starting voice: the local model loads correctly and uses the same vocoder as TSTS. The two-pass workflow has been exercised from that SOLARIA export with a short synthetic dataset, including native Flat rendering. This verifies the workflow and model compatibility; suitable training length and voice quality still depend on the new dataset.

```
trainsv finetune --two-pass --voice <voice-file> --data <dataset-folder> --language en --models acoustic --output <output-folder> --name 'New Singer' --run <run-folder> --keep-level --steps 2000 --lr 5e-5 --lr-end 1e-5 --anchor 0.2 --batch 1 --detail-steps 400
```

The first pass trains the acoustic model against the recordings using the reconstruction sound objective and selects its best validation checkpoint. Its default learning rate is `5e-5 → 1e-5`; automatic optimizer selection uses Adam in this workflow. The second pass starts from that exact saved export, fits its own feature targets, and uses the spectral-detail recipe (`2e-5 → 4e-6`, anchor `0.2`, batch `2`). Override the second pass with `--detail-lr`, `--detail-lr-end`, `--detail-anchor` and `--detail-batch`. The vocoder stays fixed in both passes, and frozen-vocoder activation checkpointing limits training memory. Acoustic/vocoder input ranges are preserved at export.

To learn timing and pitch as well, tick **Timing (duration)** and **Pitch** alongside **Sound** in the UI, or use `--models acoustic,duration,pitch`. The two-pass preset preserves these selections. The first pass trains all selected models and chooses each model's best validation weights; the second pass trains only Sound and preserves the learned duration/pitch model files and voice controls exactly. Keep **Vocoder** off. These additional models need note labels (`note_seq`, `note_dur`, optional `note_slur`) and phoneme-to-note grouping (`ph_num`) alongside the aligned `ph_seq`/`ph_dur`. Merely having recordings and measured pitch is insufficient. At least one usable annotated recording must be present in both the training and held-out split for each selected model; otherwise the run stops before creating training outputs. Correcting note/grouping labels after starting requires a new run. Direct Flat acoustic comparisons use recorded timing and pitch, so they do not assess the learned automatic timing or pitch delivery.

Both passes hold back the same whole recordings, controlled by `--validation` (default 10%) and `--seed`. Recording loudness is also consistent across passes: `--keep-level` preserves original levels; otherwise both passes use the original starting voice (or your explicit `--level-reference`) as their level reference. Feature fitting and the default 300 critic preparation updates are additional to the acoustic step counts.

The run saves three separate voices: **New Singer Initial**, **New Singer** (best second-pass recording-match score) and **New Singer Detail** (final detail candidate). Listen to **Detail** when checking whether the spectral-detail pass helped. Add `--flat --flat-max-phrases 6` to compare source, initial voice and both second-pass exports against the original recordings automatically. Omitting it leaves training and exports unchanged. Manual evaluation can use `--split-run` with the top-level run folder.

Checkpoints, logs and capture caches live under `initial/` and `detail/` in the run folder. The top level records source/input identity, the common split, completed-pass export hashes and overall progress. After an interruption, use the **same command with `--resume`**, or tick **Continue the previous run** in the UI. A completed initial pass is reused; interrupted feature preparation reuses completed captures. Completed runs can also resume solely to perform an optional Flat comparison. Keep training settings and the source/dataset unchanged; changing them requires a new run. Step counts are locked for this workflow so an extended first pass cannot silently invalidate the second pass.

Two-pass mode takes one dataset, acoustic with optional duration/pitch, and all-parameter training. Separate experimental audio losses, time budgets, pitch transposition, capture-only mode and `--final-version` are separate workflows. Existing one-pass clean-feature and spectral-detail commands continue to work. A new dataset needs its own compatible captures; the CLI/UI prepares them automatically after the initial pass.

### Clean-feature acoustic training

This opt-in method first fits bounded vocoder features to each recording while keeping its measured pitch and voicing fixed. It saves those targets, then trains the acoustic model using the same rendered-sound objective that made the reconstruction work, with the captured features as an auxiliary guide. The vocoder stays fixed. Validation renders whole phrases and selects checkpoints by sound error and voicing, rather than feature distance alone. In the TSTS investigation, the original learned reconstruction was trained and tested on the same phrase and failed to transfer. A later spectral-detail experiment reduced audible buzz on two separate held-out phrases according to the listener, while worsening recording-match scores. It is available as the experimental option below; a dataset-wide buzz cure has not been established.

In `trainsvgui_v1.4.py`, choose your starting voice and prepared dataset, open **Train**, and click **Use clean-feature starting settings**. Choose a new voice name, output and run folder. The preset also selects **Compare directly in Flat when training finishes**. Open **Flat comparison settings** to check the installation, voice library and comparison folder. Press **Train** to prepare features, train, export, and compare through Flat, or select **Prepare features only** to stop before training. The activity panel reports preparation, training and Flat rendering separately. Existing saved captures are reused automatically; select **Continue the previous run** to resume acoustic updates from its last checkpoint. Keep the same starting voice and dataset when resuming.

The same workflow is available from the CLI:

```
trainsv finetune --voice <voice-file> --data <dataset-folder> --language en --models acoustic --output <output-folder> --name 'Singer Clean' --run <run-folder> --clean-features --keep-level --steps 2000 --lr 2e-5 --lr-end 4e-6 --anchor 0.2 --batch 1 --flat --flat-max-phrases 4
```

Add `--capture-only` to stop after preparation; remove it to train with the same saved targets. Add `--resume` after an interrupted training run. `--capture-iterations` defaults to 150 and `--capture-lr` to 0.01. Capture time is separate from a `--seconds` training budget. These are starting settings for experimentation, not a guarantee of identical results for every singer.

The sound-guided method uses `--feature-audio-weight 1` and `--feature-guide-weight 0.1`. Its sound loss measures spectral shape, true-F0 harmonic/noise structure and level. Training and validation render complete phrases to preserve the oscillator phase and residual noise state that Flat uses; training checkpoints the frozen vocoder's activations to reduce memory use. Validation uses the predicted voicing decisions, while training also supervises voicing separately. `--feature-audio-weight 0` is an explicit legacy feature-only ablation. A run's loss settings are part of its resume identity. To switch an older run to the corrected objective, choose a fresh run/output and reuse its compatible captures with `--capture-cache`; the GUI provides **Saved feature folder** for this purpose.

The run stores content-checked targets in `captures/`, input and split identity in `clean_features.json`, progress in `status.json`, and validation checkpoints in `state.pt`. Changed recordings, phone timing, pitch, starting voice or fitting method require a separate run. Clean-feature training uses Adam and native Flat acoustic arithmetic, including coefficient rounding and language-embedding precision. It cannot be combined with vocoder training or the separate experimental variance/formant/harmonic audio-loss switches.

Optional `--adversarial` feedback trains a separate critic on recordings and the voice's actual continuous synthesis, then feeds its gradients back to the voice. The critic checks spectral and periodic structure; its weights and optimizer are saved for resume. `--adversarial-warmup` defaults to 100 critic updates before voice updates. This is an experimental option, not a demonstrated cure for buzzing. It remains off in the clean-feature preset. Validation does not use the moving critic score.

### Spectral-detail experiment

In the UI, click **Use spectral-detail test settings** in Train. This selects a 400-step, batch-2 acoustic test and the normal capture/export/Flat workflow. Choose a new run/output and a separate comparison folder. **Preserve spectral detail** adds a training-only judge that distinguishes captured spectral recipes from acoustic predictions, conditioned on pitch and voicing. It encourages richer spectral shapes rather than only minimizing average error. The exported voice uses Flat's existing architecture and the original vocoder; the judge is never exported.

The equivalent CLI settings are:

```
trainsv finetune --voice <voice-file> --data <dataset-folder> --language en --models acoustic --output <output-folder> --name 'Singer' --run <run-folder> --clean-features --spectral-detail --keep-level --steps 400 --lr 2e-5 --lr-end 4e-6 --anchor 0.2 --batch 2 --flat --flat-max-phrases 6
```

This saves **Singer** using the best held-out recording-match score and **Singer Detail** in a sibling folder using the final acoustic weights. The Flat comparison includes the source, best-score voice and Detail candidate, with original recordings and matched loudness. The final candidate is deliberately retained even if its fidelity score loses to the starting voice: that happened with the TSTS candidate the listener found less buzzy. It is not automatically claimed to be the better overall voice. Six phrases are a short listening check, not a guarantee for an entire corpus. For single-file voices, the extra export is `<stem> Detail.nofs`.

`--spectral-detail` defaults to feature/voicing supervision with adversarial weight `0.01`, learned-map matching `0.05` and 300 critic preparation updates, then the requested acoustic steps. Preparation is additional to `--steps`. Acoustic latent noise varies during training and remains fixed for validation. Validation uses the rendered recording-match objective, without the moving critic score. Critic weights, optimizer, normalization and sampling state survive `--resume`. The option requires one dataset, acoustic-only training and all parameters; use it separately from audio adversarial or pulse feedback. `--feature-audio-weight` can explicitly add sound supervision, but that changes the tested recipe and needs a new run. A separate auxiliary-control refinement of TSTS preserved the spectral weights and slightly improved fidelity; its audible quality has not yet been judged.

`--modulation-weight 1` matches envelope pulsing at the recording's measured pitch in the 2–4, 4–8 and 8–14 kHz bands. It remains an experimental option and is off in the CLI and GUI preset. In the TSTS test, a 37% reduction in held-out pulse error produced no audible improvement in buzzing according to the listener. Do not use that score as evidence of a buzz fix. Flat comparison reports `modulation_error` as a separate measurement. Changing its weight needs a new training run; compatible saved captures can be reused.

Ordinary audio training also defaults to the phase-insensitive reconstruction objective. Use `--audio-objective legacy` only to reproduce older runs; those used phase penalties and a separate untrained random critic. Start a separate run when changing objectives or enabling adversarial feedback. A fitted reconstruction establishes what the vocoder can reproduce when given recording-specific features; it does not establish that the acoustic model can predict those features for unseen phrases.

Validation holds out whole recordings, keeping all their phrases together. In the GUI, **Check the result** automatically uses this saved split. From the CLI:

```
trainsv evaluate --voice <voice-file> --voice <finetuned-voice-file> --data <dataset-folder> --language en --split-run <run-folder> --out <comparison-folder> --flat
```

With `--flat`, this comparison uses the installed Flat engine's actual context preparation, acoustic networks, latent controls, feature decoder and vocoder. Without `--flat`, `evaluate` uses TrainSV's corrected renderer. Both use recorded timing and pitch. Validation recordings select checkpoints, so they are not an independent final test. Recordings previously used to train the starting voice also remain familiar to it.

### Direct Flat comparison

This is a supported TrainSV CLI/UI workflow; no research scripts, process IDs or Ghidra setup are required. It currently supports Windows x64, `info.<version>.nofs` voices, the verified Flat engine build with timestamp `66e2ba12`, and phrases up to 20.48 seconds. An unsupported engine is rejected before native rendering. It evaluates the acoustic voice at recorded phone timing and pitch; it does not test the editor's automatic note timing/pitch or expression controls.

Install the optional bridge with `pip install -e ".[flat]"`, or use **Install Flat comparison support** in the GUI. The GUI installs into the Python environment it is using. It also checks support before allowing the comparison to start.

`--flat` finds the installation in Program Files. Give `--flat <flat-install-folder>` to choose another installation. `--flat-library` can select the library that Flat actually uses: the folder containing `databases/` and `models/`. The default detects Flat's portable library under the user's redirected Documents folder. Setup is checked before an automatic comparison's training starts.

`finetune --flat` compares the starting voice and final exported voice after training. Results default to `--run/flat_comparison`; change this with `--flat-out`. `--flat-max-phrases` controls how many held-out phrases are rendered (default 4). Selection spans different recordings and measured pitch ranges before synthesis results are available. Preparation-only mode does not launch Flat. For several speakers, run `evaluate --flat` separately on each exported voice and its dataset.

To compare an existing export, use `evaluate --flat` with repeated `--voice`, the dataset, `--split-run`, `--out`, and optionally `--max-phrases`. In the GUI's **Check the result** page, select **Render directly in Flat**, then **Compare voices**. Dataset modes are used where available; a starting voice without a requested mode uses its default and the report records that difference. `--flat-seed` fixes acoustic variation (default 5489); `--seed` independently selects the dataset split. `--flat-timeout` changes the startup/model-loading wait (default 120 seconds).

TrainSV launches its own test project and loads temporary, uniquely named aliases. It checks the native acoustic predictions and vocoder audio against each requested export. Existing Flat sessions and installed voice metadata are preserved. Temporary aliases are removed afterwards; verified model files remain cached in the library. Stopping a GUI job also stops its own Flat process. Any aliases left by a forced interruption are recovered the next time a comparison runs.

Each phrase folder has equal-loudness players for the original recording and each supplied voice, plus `comparison.wav` in that order. Their shared peak-safe gain prevents clipping. `raw/` retains the original audio, unmodified Flat renders, predicted feature frames and normalized acoustic outputs. `flat_comparison.json` records inputs, model identities, parity checks, gain values and per-phrase measurements; `metrics.json` contains aggregate scores for the compared phrases. The GUI shows the listening files directly. Lower error scores do not by themselves establish that buzzing is gone.

Context construction and neural prediction are checked separately. Flat's CPU cosine and the trainer's CUDA cosine can differ by a few float32 rounding units; quantized networks can amplify a rounding-boundary difference. Context differences must remain below a strict tolerance, then both neural predictions are compared using identical Flat-prepared features. The report retains both that network check and the independently prepared prediction difference. This changes comparison verification only; the saved voice and native Flat rendering are unchanged.

If interrupted, repeat the same comparison command and output folder. Completed phrases are reused only after their contents and input/model/settings identity are checked. Different inputs, voices or renderer versions need a new comparison folder. If comparison fails after training, the exported voice and training checkpoint remain saved: rerun **Compare voices** or `evaluate --flat` without retraining.

`finetune` trains the models named by `--models` (default `acoustic`) for `--steps` steps (default 2000). Utterances are split into phrases at silences of 0.2 s or more, with 0.1 s of silence context, the way OpenSV's renderer builds phrases.

`--params all` (default) trains every weight of the selected models with an L2 pull (`--anchor`) towards the original weights; `--params embeddings` trains only the per-voice speaker, style and vocal-mode vectors. The learning rate (`--lr`) starts at 1.5e-4 for all weights, 2e-5 when the vocoder is trained, and 3e-3 for embeddings and cosine-decays to `--lr-end` (default a tenth of `--lr` for all weights; embeddings stay constant) by the last step; `--warmup` ramps it in over that many steps. On the Yuezheng Ling corpus this schedule beat a constant 2e-5 on every model after 1500 steps (held-out log-mel 0.181 against 0.216 for the acoustic model, 0.249 against 0.260 for the vocoder, and better duration and pitch scores), with 6e-5 and 3e-4 both behind 1.5e-4. The vocoder is the exception: at 1.5e-4 it scores marginally better on log-mel but turns breathy voices buzzy (on a breathy male voice its 4-8 kHz harmonic-to-noise ratio rose from 0.4 dB in the recording to 4.9 dB, against 1.6 dB at 2e-5), and by ear 2e-5 reproduces the singers best. `--batch` averages that many phrases (audio: windows) per step.

Held-out phrases (`--validation`: a fraction, or a count when 1 or more, at most a quarter of the phrases) are scored every `--val-every` steps (also spelled `--evaluate-every`, default 250). Each model keeps its own best checkpoint (audio models by log-mel distance plus voicing), and those are what is saved. `--save-best` also saves on every improvement; `--final-version` additionally saves the last step's weights as another version.

`--run <directory>` keeps a run directory: `log.jsonl` holds every logged step (`--log-every`, default 25) with its seconds per step and learning rate, and every validation, and `state.pt` is saved at each validation. `--resume` continues from `state.pt` with the same `--models` and `--params`; raise `--steps` to train further. `--history` writes the validation metrics alone as one JSON file.

The reconstruction loss softens the contribution below 50 dB from the target's peak. The pitch loss matches the melody (below 3 Hz) frame by frame but vibrato only by its spectrum, so the model keeps its expression; `pitch_motion` reports its fast motion relative to the singer's (1.0 matches). `--consonant-weight` scales consonant frames with `--audio-objective legacy`; the reconstruction objective uses unweighted complete phrases.

Recordings are scaled to the starting voice's output level, measured from total energy. When continuing from a finetune, pass the stock base as `--level-reference` (or pin `--gain`) so the level cannot ratchet up across runs. `--keep-level` leaves them as recorded.

Vocal modes: `--vocal-modes Solid,High` sets an info voice's modes, adding new ones from the default style. Under `--params all` they share the small weight learning rate and barely leave their starting point, so train them with `--params embeddings` first, then continue from that voice with `--params all`. A trained mode's `extra` field is rewritten as its output level relative to the default style (the natural log of the RMS ratio), which is what the stock values track.

### Several voices at once

Info voices that share models differ only in their speaker, style, duration and pitch vectors, so one run can train several voices on the same models: give `--speaker NAME=DATASET` once per voice instead of `--data`, and a `databases/` directory as `--output`. Each voice is written to `databases/<NAME>/` with its own vectors, and all of them reference the same new models. Mixing languages across speakers keeps the shared models good at all of them, instead of pulling them towards the one language a single-voice finetune sees.

```sh
trainsv finetune --voice "databases/AVER AI 2/info.200a0.nofs" --language zh \
  --speaker "Yuezheng Ling=ling@databases/Muxin AI 2/info.300.nofs" \
  --speaker "Kiro=kiro" --speaker "AIdol=aidol@databases/Muxin AI 2/info.300.nofs" \
  --models acoustic,duration,pitch --output out/databases
```

- `@VOICE` starts a speaker from another installed voice's vectors (for each model it shares with `--voice`; the others start from `--voice`). Without it, a speaker starts from `--voice`.
- A speaker's vocal modes are the styles in its dataset (column or folders); modes of its starting voice that the dataset does not use are dropped.
- `--language` stays the default for unprefixed phonemes, so give other-language datasets language folders or `lang/` prefixes (`import-lab` writes them from folders).
- Each step draws a speaker with probability proportional to its data's length to the power `--speaker-balance` (default 0.5), so a small dataset is not drowned out; 0 draws every speaker equally often.
- Held-out phrases (`--validation`) are taken from every speaker, and levels are matched per speaker.
- Renders of other voices (`synthesize-dataset`) can join as extra speakers, which keeps languages none of your recordings cover from degrading.

Judge a voice by `evaluate`, not by the training loss. Besides the training losses it reports, on the held-out phrases: `harmonic` and `harmonic_bias_<band>` (dB the render's harmonic contrast differs from the recording's; positive means more peaky or buzzy), `modulation_ratio_<band>` (how deeply the band's envelope is modulated at the pitch rate, render over recording: 1 matches, well above 1 indicates stronger pitch-rate pulsing, but does not establish audible buzzing; a vocoder trained at 1.5e-4 measured 2.2 at 4-8 kHz and was clearly heard as worse, while `harmonic` did not flag it), `voicing_error` (share of frames where the model's own hard voiced/unvoiced decision, the one the vocoder gets in use, disagrees with the recording), `mcd` and `mel_db` per phone group (`vowel`, `sonorant`, `obstruent`, `silence`: mel-cepstral distortion, which ignores pitch, and log-mel error in dB), `flux_ratio` (frame-to-frame spectral change relative to the recording, below 1 means smeared; `flux_ratio_obstruent` for consonants), `energy_error` and `level_bias` (dB), and `silence_bias` (dB noisier than the recording in silence). It scores voices on the held-out phrases (the same split as `finetune` with the same `--validation` and `--seed`). Before training, it picks the closest base. After it, pass the base and the finetune as two `--voice`s; `--out` writes `metrics.json` and, for `--max-phrases` held-out phrases (default 4), the recording next to each voice's render with the recorded timing and pitch, all at the recording's level.

Other commands:

- `inspect --voice <voice>`: list a voice's models, parameter counts, vocal modes and phone sets
- `pitch-search --voice <voice> --data <dataset> --language <language> --output <out-voice>`: try every pitch model and pitch embedding used by the voices installed next to the voice (or under `--library`), on a dataset with notes, and give the voice the pair whose pitch is closest to the singer's. Every pair is scored on `--screen-phrases`, the best `--keep` again on `--phrases`. `finetune --models pitch --params embeddings` can then move that embedding further towards the singer
- `package --voice databases/<name>/info.<version>.nofs --output <name>.sfpk --vocal-modes You`: build an installable `.sfpk` with the voice's four models, `profile.png` and `background.png` (next to the voice, or `--profile`/`--background`) and `--translation 日本語=… 简体中文=…` display names. Only the listed vocal modes are kept (`--vocal-modes ""` for none): the modes a finetune inherits from its base were never trained on the new singer, so they are stripped. `--name` installs it under another singer name, so it does not collide with an installed voice of the same name
- `webui`: run every command from a page in the browser (http://127.0.0.1:7860 by default). Forms are built from the same options as the command line, jobs run in the background with their output shown live, and relative paths resolve against the directory the server was started in
- `synthesize-dataset --voice <voice> --output <dataset>`: render a labelled dataset with any voice. Finetuning one voice towards another voice's renders is a quick end-to-end check that needs no recordings

