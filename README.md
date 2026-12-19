<p align="center">
  <img src="docs/assets/lynx.png" width="82" alt="LYNX cat icon">
</p>

<h1 align="center">LYNX</h1>

<p align="center">
  See how your cat moves and sounds, one meow at a time.<br>
  Local video analysis · English and Arabic · MP4 and JSON exports
</p>

[![A meowing cat beside its facial landmarks, estimated posture and pitch timeline](docs/assets/preview.png)](docs/assets/interface.png)

<p align="center">
  <a href="docs/assets/interface.png">Full interface</a> ·
  <a href="docs/analysis.md">Analysis guide</a> ·
  <a href="models/README.md">Model credits</a>
</p>

## Quick start

On Linux x86-64, install [uv](https://docs.astral.sh/uv/), FFmpeg with ffprobe and libx264, and the regular and bold Noto Sans and Noto Sans Arabic fonts. Use a browser with H.264 playback.

```sh
git clone https://github.com/ammarlakis/lynx.git
cd lynx
./Start.sh
```

Open [127.0.0.1:8765](http://127.0.0.1:8765) and drop in a video. The default mode tracks body posture, tail direction and possible meows. Processing runs on your computer without a GPU or API key.

<details>
<summary><strong>Enable facial tracking and voting</strong> · Non-commercial use</summary>

To reproduce the view above, start LYNX with both options.

```sh
./Start.sh --with-face --with-voting
```

- **Face tracking** estimates 48 landmarks, ear position and mouth movement. It enables imagined dialogue when the evidence supports it.
- **Experimental voting** compares three audio classifiers with visible cues. The first run downloads Perch and CatMeows (about 50 MiB) and trains the classifiers locally. Allow several minutes. Later runs reuse the fitted weights.

Either flag works on its own. Without face tracking, voting shows audio comparisons and body cues only. See the [model and dataset terms](models/README.md).

</details>

<details>
<summary>Downloads, ports and shutdown</summary>

The launcher creates a Python 3.14 environment, installs pinned dependencies and verifies downloads against SHA-256 checksums. The first run downloads about 130 MiB of weights, plus 28 MiB for facial analysis if selected. If a checksum fails, move the named file out of `models/` and start again.

Use `LYNX_PORT=8766 ./Start.sh` to change the port. Stop the server with Ctrl+C.

</details>

## Review and export

Select a call and open **Why this caption?** to see how pitch, timing and visible movement shaped the suggested line. The dialogue is fictional. LYNX cannot tell you what a cat wants or diagnose illness.

- Start with a short, well-lit clip of one cat. Include the paws and tail for posture analysis. A clear front view helps with mouth movement.
- Replay numbered calls to compare their pitch and pauses. Speech or background noise may trigger a candidate.
- In voting mode, compare each model's nearest recording context, the visual checks and the combined reading. A unanimous vote can still be wrong. [See the decision rules](docs/analysis.md#experimental-voting).
- Choose **Export video** to render a 1080p MP4 with overlays, subtitles and the original audio when present. Choose **Export JSON** to inspect the measurements.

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

<sub>Video frame from [Orange Cat Meowing](https://www.youtube.com/watch?v=6Il_1g3vEss) by Flexible_Chaos ([CC BY](https://support.google.com/youtube/answer/2797468)), shown with LYNX tracking and captions.</sub>
