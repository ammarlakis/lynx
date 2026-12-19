<img align="right" src="docs/assets/lynx.png" alt="LYNX cat icon" width="104">

# LYNX

Explore how a cat moves and sounds, frame by frame. LYNX runs on your computer and displays a video alongside estimated body posture, tail direction, and a timeline of possible meows. Switch between English and Arabic at any time.

Select a call to inspect its pitch, duration and pauses. **Why this caption?** shows the evidence behind the suggested wording. The subtitles are imagined dialogue. LYNX cannot tell you what a cat actually wants or diagnose illness.

![LYNX tracking a cat’s face alongside its acoustic timeline and the three model votes for a meow](docs/assets/interface.png)

<sub>Video frame from [Orange Cat Meowing](https://www.youtube.com/watch?v=6Il_1g3vEss) by Flexible_Chaos ([CC BY](https://support.google.com/youtube/answer/2797468)), shown with LYNX tracking and captions.</sub>

## Quick start

Tested on Linux x86-64. Install [uv](https://docs.astral.sh/uv/), FFmpeg with ffprobe and libx264, and the regular and bold Noto Sans and Noto Sans Arabic fonts. Use a browser with H.264 playback. No GPU or API key is required.

From the project directory, choose a mode.

| Command                  | What it enables                                                                                                           |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| `./Start.sh`             | Body and tail tracking, audio analysis, call sequences and descriptive captions                                           |
| `./Start.sh --with-face` | All of the above plus 48 facial landmarks, ear and mouth estimates, and suggested dialogue when supported by the evidence |
| `./Start.sh --with-face --with-voting` | Compare three audio models with the visible face, ears, posture and tail for each call |

The face models are optional and [licensed for non-commercial use](models/README.md). Pass the flag each time you want to enable them.

**Experimental voting** is also opt-in. The first run with `--with-voting` downloads the Perch encoder and the [CatMeows dataset](models/README.md#optional-audio-voting) (about 50 MiB together), installs the training dependencies and fits three classifiers locally. Allow several minutes. Later runs reuse the fitted weights. You can omit `--with-face` to see the audio votes and available body cues without assigning a caller or generating dialogue. Keep the optional research data and fitted weights out of the source distribution.

The launcher creates a Python 3.14 environment, installs pinned dependencies and verifies each model against its SHA-256 checksum. The first run downloads about 130 MiB of weights, plus 28 MiB for facial analysis if selected. Subsequent runs reuse verified files. If a checksum fails, move the named file out of `models/` and start again.

Open [127.0.0.1:8765](http://127.0.0.1:8765), drop in a video and wait for processing to finish. Use `LYNX_PORT=8766 ./Start.sh` to change the port. Stop the server with Ctrl+C.

## Review and export

- Start with a short, well-lit clip of one cat. Include the paws and tail for posture analysis. A clear front view helps with mouth movement.
- Select a numbered call to replay it. Compare nearby calls and inspect the pitch trace. Speech or background noise may trigger a candidate.
- In voting mode, open **Why this caption?** to see each model's nearest recording context, the visual checks and the combined reading. A unanimous vote can still be wrong. [See the decision rules](docs/analysis.md#experimental-voting).
- Choose **Export video** to render a 1080p MP4 with overlays, subtitles and the original audio when present. Choose **Export JSON** to inspect the measurements.

[Read the analysis guide](docs/analysis.md) for tracking rules, confidence limits, controls and report fields.

## Privacy

The server listens on the loopback interface. Use trusted recordings on a single-user computer. Video processing stays local. Review links grant access to temporary files on that machine. Completed reviews expire after about two hours or on normal shutdown. Use **New video** to discard one sooner. Files you export are yours to manage.

## Development

The Python application lives in `lynx/` and the browser interface in `web/`. Model setup and training commands live in `scripts/`, with dependency lists in `requirements/`. Run commands from the repository root so Python can discover `tests/` and import the application.

After the first launch, stop the server and run the checks from the project directory.

```sh
.venv/bin/python -m scripts.fetch_models --check
.venv/bin/python -m unittest -v
```

Add `--with-face` and `--with-voting` to verify the corresponding optional downloads. Tests cover tracking, caption rules, model loading and rendering. They do not measure accuracy across cats.

Contributions are welcome. Include a small synthetic test for changes to tracking or interpretation. Keep personal clips, reports and downloaded weights out of commits.

## License

LYNX source code is available under the [MIT License](LICENSE). The repository contains no trained weights. See [model credits and terms](models/README.md) for upstream licenses and citations.
