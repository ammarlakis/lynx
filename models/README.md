# Model credits

LYNX downloads unmodified weights from upstream sources using [fetch_models.py](../scripts/fetch_models.py). [SHA256SUMS](SHA256SUMS) pins the expected files. Each model retains its own terms. The license notices in this directory come from the upstream projects.

## Optional facial analysis

Use `--with-face` only for non-commercial purposes under the [face model terms](CatFLW-LICENSE.txt). The reference to source code in the original notice refers to the upstream training project.

- [Hugo Cornellier’s CatFLW weights](https://huggingface.co/hugocornellier/cat-face-landmarks) for face localization and landmarks. © 2026 Hugo Cornellier. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Unmodified weights. See Martvel, Farhat, Shimshoni and Zamansky, [CatFLW](https://arxiv.org/abs/2305.04232), and Martvel, Shimshoni and Zamansky, Automated Detection of Cat Facial Landmarks, IJCV (2024).

## Optional audio voting

`--with-voting` uses YAMNet plus the following two verified downloads. It fits the local classifiers on first use. Neither the recordings nor the fitted weights ship with the MIT source.

- [CatMeows 1.0.2](https://doi.org/10.5281/zenodo.4008297) by Luca Andrea Ludovico, Giorgio Presti, Simona Cannas, Monica Battini and Silvana Mattiello, University of Milan. [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Use this mode for non-commercial research. LYNX reads the 440 isolated WAVs from the original dataset archive locally to fit two linear classifiers and an acoustic feature classifier. The labels describe the recording situation.
- [Perch v2 TFLite backbone](https://huggingface.co/biodiversica/Perch-onnx-backbone/tree/0352630b17d84f37566bf94676fb51ac4b99e562) from biodiversica, based on the Google audio model and Justin Chu's conversion. Apache 2.0. LYNX uses the frozen embedding output.

## Default models

- [YOLOX Tiny](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) by Megvii, COCO detector. [Notice](YOLOX-LICENSE.txt).
- [ViTPose-S APT-36K](https://huggingface.co/JunkyByte/easy_ViTPose/tree/main/onnx/apt36k) from easy_ViTPose, animal pose inference. [Notice](ViTPose-LICENSE.txt).
- [MediaPipe DeepLab V3](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-DeepLab-V3) from Google, [unmodified TFLite model](https://storage.googleapis.com/mediapipe-models/image_segmenter/deeplab_v3/float32/1/deeplab_v3.tflite), Apache 2.0. Used for the cat silhouette only. The tail direction rules are part of LYNX. [Notice](DeepLab-LICENSE.txt).
- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) from TensorFlow, [TFLite model](https://storage.googleapis.com/audioset/yamnet.tflite) for audio event detection. [Notice](Audio-LICENSE.txt).
