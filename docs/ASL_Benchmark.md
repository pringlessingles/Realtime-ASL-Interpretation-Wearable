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

The default session prompts for each of the nine shared signs three times in shuffled order. Use `--takes 5` for five repetitions or `--signs arm water yes` for a quick trial. Use `--camera 1` to select a second webcam. You can set `--fps`, `--width`, `--height`, and `--seconds` for a different capture format. The preview uses the same centered framing as the saved clip. If the camera cannot keep up with the requested rate, the recorder asks you to retry or choose a supported rate. Run `record --help` for all options.

## Score both models

Save both Kaggle files in a local folder such as `Downloads`. [Checkpoint](https://huggingface.co/sign/kaggle-asl-signs-1st-place/resolve/d831c2f58cefbc5110dfbb91cc8e6eb516b4ccfc/model.tflite) · [Label map](https://huggingface.co/sign/kaggle-asl-signs-1st-place/resolve/d831c2f58cefbc5110dfbb91cc8e6eb516b4ccfc/sign_to_prediction_index_map.json)

```powershell
.\.venv\Scripts\python.exe .\jetson-code\asl_benchmark.py score `
    --manifest "$env:USERPROFILE\NARM-benchmark\signer-01\manifest.csv" `
    --kaggle-model "$env:USERPROFILE\Downloads\model.tflite" `
    --kaggle-labels "$env:USERPROFILE\Downloads\sign_to_prediction_index_map.json" `
    --report "$env:USERPROFILE\NARM-benchmark\results.json"
```

Repeat `--manifest` for more signer folders. The scorer verifies each clip's FPS, decoded dimensions, and frame count before inference. It defaults to `asl_32word_test3`. Use `--narm-model` to select a compatible NARM checkpoint. Scoring runs locally from the same saved MP4s for both models.

The comparison selects one prediction per clip among **arm, head, hot, no, sick, thank you, wait, water, and yes**. All recorded clips count toward the result, including clips that produce no prediction. The terminal reports overall accuracy and correct counts per sign. The optional JSON report also includes each clip's expected label, signer ID, and both predictions. Use a new report filename for each run.
