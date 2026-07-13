# RMVPE UV Audio Separator Design

## Goal

Add one standalone Python CLI script to `modules/pe` that uses the existing RMVPE model's voiced/unvoiced decision to split a WAV recording into complementary mono unvoiced (`u`) and voiced (`v`) stems.

## Interface

The script will accept an input WAV path and an RMVPE checkpoint path as required positional arguments. Optional arguments will select the unvoiced and voiced output paths and the RMVPE UV threshold. Defaults will be `<input_stem>_u.wav`, `<input_stem>_v.wav`, and RMVPE's existing threshold of `0.03`.

## Processing

1. Read the WAV without changing its sample rate and record its libsndfile subtype.
2. Downmix all input channels to mono by taking their arithmetic mean. A mono input remains unchanged.
3. Run the repository's existing `RMVPE.infer_from_audio` implementation on the mono signal. RMVPE performs its own internal resampling to 16 kHz.
4. Treat frames whose decoded F0 is zero as unvoiced, matching the existing RMVPE implementation.
5. Align the 10 ms frame decisions to the source samples. Adjacent decisions with different states will transition through a 10 ms linear crossfade centered on the frame boundary to prevent clicks.
6. Define the voiced mask as exactly `1 - unvoiced_mask`, then multiply the mono signal by both masks.
7. Write both outputs at the input sample rate and with the input WAV subtype, preserving its PCM/float bit depth. The two floating-point stems sum to the mono downmix before independent WAV quantization.

## Errors and Constraints

The CLI will report clear errors for unreadable or non-WAV input, empty audio, unsupported output subtypes, invalid thresholds, and incompatible RMVPE checkpoints. Output parent directories will be created when needed, and identical output paths will be rejected.

RMVPE supplies a time-domain voiced/unvoiced classification, not a source-separation or frequency mask. The separator can isolate time regions dominated by sibilants, breaths, and other unvoiced sounds, but it cannot disentangle unvoiced and voiced sources that overlap within the same RMVPE frame.

## Verification

Tests will cover mono downmixing, sample-mask alignment and crossfades, complementarity, default output naming, subtype/sample-rate preservation, and validation errors. A lightweight fake RMVPE inference object will isolate deterministic audio and file behavior; a separate smoke check will exercise construction with the repository model interface when a checkpoint is available.
