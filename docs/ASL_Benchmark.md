# Record and compare isolated ASL signs

The [benchmark tool](../jetson-code/asl_benchmark.py) records one sign per MP4 and writes its label and video settings to `manifest.csv`. The defaults match the team's training capture format of **640 × 360, 30 FPS, and 3 seconds (90 frames)**. Use the same settings for everyone whose clips you plan to score together.

## Set up the laptop

Run these commands from the repository root in PowerShell. The tool uses the same Python 3.10 or 3.11 environment as the laptop webcam test. If `.venv` is already set up, reuse it.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\jetson-code\requirements-local.txt
```

## Record one session per signer

```powershell
.\.venv\Scripts\python.exe .\jetson-code\asl_benchmark.py record --output "$env:USERPROFILE\NARM-benchmark\signer-01" --signer signer-01
```

1. Keep your upper body and hands in frame. When the preview shows the target sign, press **Space**, wait for the countdown, sign once at a natural speed, and return to rest before the take ends.
2. Review the clip. Press **Enter** or **Space** to keep it, **R** to retry, or **Q** or **Esc** to finish. Previously accepted takes remain saved.
3. Give each signer a distinct ID and keep the whole recording folder together when moving the clips. To measure generalization, recruit signers whose recordings were absent from model training.

The default session prompts for each of the 12 shared signs three times in shuffled order for 36 clips per signer. If you already recorded the original nine signs, use the same output folder and recording settings with `--signs bathroom eat need` to collect just the three additions. Use `--takes 5` for five repetitions or `--signs arm water yes` for a quick trial. Use `--camera 1` to select a second webcam. You can set `--fps`, `--width`, `--height`, and `--seconds` for a different output format. The preview uses the same centered framing as the saved clip. Run `record --help` for all options.

The recorder uses camera frame arrival times to produce a constant output FPS. A slower webcam can still save a 30 FPS clip by repeating some captured frames. The terminal and `manifest.csv` record the measured delivery rate and repeated-frame count for each take. If most clips contain many repeats, you can choose a lower `--fps` for a new batch and use that setting for every signer.

## Discard a saved take

Run the following commands to discard the last clip saved to a signer's manifest.

```powershell
$manifest = "$env:USERPROFILE\NARM-benchmark\signer-01\manifest.csv"
.\.venv\Scripts\python.exe .\jetson-code\asl_benchmark.py discard --manifest $manifest --last
```

Omit `--last` to list the saved clips and their IDs. To discard a specific take, use `--clip "PASTE-CLIP-ID"`. The command removes that take from future scoring and archives the MP4 and its original manifest row under `discarded` in the recording folder. To record a replacement take for a single sign, use `record` with the same folder and capture settings and add `--signs yes --takes 1`, substituting the intended sign.

## Score both models

Save both Kaggle files in a local folder such as `Downloads`. [Checkpoint](https://huggingface.co/sign/kaggle-asl-signs-1st-place/resolve/d831c2f58cefbc5110dfbb91cc8e6eb516b4ccfc/model.tflite) · [Label map](https://huggingface.co/sign/kaggle-asl-signs-1st-place/resolve/d831c2f58cefbc5110dfbb91cc8e6eb516b4ccfc/sign_to_prediction_index_map.json)

```powershell
.\.venv\Scripts\python.exe .\jetson-code\asl_benchmark.py score `
    --manifest "$env:USERPROFILE\NARM-benchmark\signer-01\manifest.csv" `
    --kaggle-model "$env:USERPROFILE\Downloads\model.tflite" `
    --kaggle-labels "$env:USERPROFILE\Downloads\sign_to_prediction_index_map.json" `
    --report "$env:USERPROFILE\NARM-benchmark\results.json"
```

Repeat `--manifest` for more signer folders. The scorer verifies each clip's FPS, decoded dimensions, and frame count before inference. It defaults to `asl_36word_new`. Use `--narm-model` to select another NARM checkpoint that supports all 12 signs. Scoring runs locally from the same saved MP4s for both models.

The comparison selects one prediction per clip among **arm, bathroom, eat, head, hot, need, no, sick, thank you, wait, water, and yes**. The Kaggle labels `potty`, `food`, and `haveto` are matched to the recorder's `bathroom`, `eat`, and `need` labels. All clips in the supplied manifests count toward the result, including clips that produce no prediction. The terminal reports overall accuracy and correct counts per sign. The optional JSON report also includes each clip's expected label, signer ID, and both predictions. Use a new report filename for each run.
