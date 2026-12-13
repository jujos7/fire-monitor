# Fire Monitor

Experimental fireplace flame segmentation in a browser. Use it alongside physical
supervision and independent smoke and carbon monoxide alarms. The app only analyses
visible light and plays a local sound. Keep it in the foreground with the screen
awake. A locked screen, a hidden tab or a suspended browser can stop updates and
audio. “No flames detected” describes the current frame and says nothing about
fireplace safety.

## Use on an iPhone

1. Open the [GitHub Pages site](https://jujos7.github.io/fire-monitor/) in Safari.
2. Tap **Start camera** and allow access. The default prefers the rear camera.
   The camera menu lists available lenses when Safari exposes them. Choose
   **Stop camera** to release the stream.
3. Select **RGB segmentation** or **YOLO neural segmentation**. The first YOLO
   selection downloads and verifies the model and initializes WebAssembly.
   A loading failure remains visible. Retry it or select RGB explicitly.
4. Drag a region edge on the preview or use the four sliders. Detected pixels are
   green inside and red outside. **Show segmentation** controls its visibility.
5. Set the outside-area threshold and how long the filtered value has to stay
   above it. Use **Test alarm** to enable and hear the sound. Browser audio
   permissions, device volume and output routing affect what you hear.
6. To test local media, use **Open image or video**. Use **Compare RGB + YOLO**
   to run both detectors on the same sampled frame. The main measurements and
   threshold use YOLO in comparison mode. The comparison line shows RGB outside
   area, and either mask can be displayed. Local media produces visual results
   and leaves the camera alarm off. Use the playback controls for pause,
   replay and seeking.

**Flame area** and **outside area** are percentages of the entire frame.
**Highest flame point** is measured upward from the bottom as a percentage of frame
height. These are image measurements, without physical height or distance calibration.
**YOLO confidence** is the highest retained instance score. **Inference time**
measures the WASM session call in YOLO and comparison mode and RGB segmentation
time in RGB mode. **Processing rate** measures completed moving-frame results.
The chart plots raw results and the configured threshold over 30 seconds. The
audible alarm uses a time-based exponential filter (350 ms time constant) and
resets persistence when the source or settings change, a frame gap is excessive,
or the page loses visibility.

## Run and deploy

```sh
npm run serve
```

Open the printed `http://127.0.0.1:8000/fire-monitor/` URL on that computer.
`localhost` and loopback are suitable for camera development. Use HTTPS
for an iPhone accessing the app over the network. A file opened with `file://`
cannot provide the normal worker/model/camera environment.

The GitHub Pages configuration is the existing branch deployment from the root of
`main`. All runtime files are committed, use relative URLs and are served without
a build step. `.nojekyll` enables plain static publishing. Merging this branch
into `main` is sufficient in that configuration. After Pages finishes, open
the site and select YOLO to verify that the model and WASM requests succeed.

## Architecture

```text
index.html, styles.css          interface
src/app.mjs, chart.mjs          media, controls, status, overlays and chart
src/inference.worker.mjs        WebAssembly, model verification and frame processing
src/vision.mjs, monitor.mjs     preprocessing, masks, measurements and alarm logic
assets/fire-seg-320.{onnx,json}  verified model and tensor manifest
assets/ort/                     vendored ONNX Runtime Web 1.22.0 and notices
tools/                          isolated export, reference inference and static server
tests/                          unit tests, browser tests and licensed fixtures
```

The hardware video preview renders separately from inference. The main thread
samples frames with their aspect ratio intact and transfers RGBA at up to 320
pixels on the long edge to a worker. There is one frame in flight, with no pending
frame queue. At higher requested rates, slow inference simply reduces the
effective rate. RGB retains the original five channel tests. YOLO uses a
single-threaded WASM execution provider, with the vendored runtime and model
served from the same origin. Camera frames and local files stay in the device.

YOLO inputs are letterboxed to 320 × 320 using 114 padding, converted from
RGBA to normalized RGB float32 and arranged as `[1, 3, 320, 320]`. The measured
outputs are `output0 [1, 37, 2100]` (four box coordinates, one fire score and 32
coefficients per anchor) and `output1 [1, 32, 80, 80]` (mask prototypes).
The worker applies strict confidence filtering, class-specific NMS at 0.45 IoU
and a cap of 24 instances. It combines prototypes using each instance's
coefficients, crops logits to its box in prototype space, interpolates into
unletterboxed frame coordinates and unions the masks at a zero logit threshold.

The detector checks track state, frame delivery and inference progress, and
resets on visibility changes or page exit. A source that delivers duplicated
pixels with advancing frame timestamps can still look live to the browser.
Inference uses a fixed resolution to match the verified export. A different
neural input resolution requires a separately exported and validated model.

## Model, source and licenses

- **Fire Segmentation YOLO11n** by sreeharivp23. The [pinned model card and
  original PyTorch weights](https://huggingface.co/sreeharivp23/fire-segmentation-yolo11n/tree/58c7f754760e6eb320e29012c5fd27625eeb55e4)
  provide the checkpoint, attribution and AGPL-3.0 terms. The checkpoint was
  fine-tuned from Ultralytics YOLO11n-seg for one class, `fire`. The
  [pinned Ultralytics source](https://github.com/ultralytics/ultralytics/tree/v8.3.161)
  and export tools provide the model implementation and conversion code.
- The [model card](https://huggingface.co/sreeharivp23/fire-segmentation-yolo11n)
  reports mask mAP50 of 0.54 and mAP50–95 of 0.29 on machine-generated labels
  at its training setup, which used 640 × 640 images. Those figures do not
  establish accuracy on fireplace video at 320 × 320. The
  [training dataset card](https://huggingface.co/datasets/sreeharivp23/fire-segmentation-dataset)
  lists mixed sources, with masks generated from YOLO boxes, SAM and an HSV
  heuristic. The training dataset is linked for provenance and is not included.
- Application and export changes are offered under [AGPL-3.0](LICENSE).
  ONNX Runtime Web is redistributed under its [MIT license](assets/ort/LICENSE),
  with [third-party notices](assets/ort/ThirdPartyNotices.txt).
- The included test photos are [Fireplace Burning](https://commons.wikimedia.org/wiki/File:Fireplace_Burning.jpg)
  by Francisco Belard and [Fireplace image](https://commons.wikimedia.org/wiki/File:Fireplace_image.jpg)
  by Hedwig von Ebbel, both released into the public domain by their authors.
  The synthetic playback fixture is a four-second clip made from the first photo.

## Reproduce the export

Use Linux or WSL with Python 3.12 and Bubblewrap. Keep the dedicated virtual
environment and checkpoint outside your credential directories. The download
step checks the published SHA-256 for the pinned Hugging Face revision.
The export step mounts only system runtimes, the tools, the dedicated environment,
the reviewed checkpoint and an output path. It clears the environment, provides a
scratch home and disables network access before Ultralytics loads the PyTorch file.

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r tools/requirements.txt
python3.12 tools/export_model.py download --weights fire_seg_yolo11n.pt
sh tools/export_isolated.sh .venv fire_seg_yolo11n.pt assets
```

The export sets static batch 1, FP32, opset 17, and raw outputs without embedded
NMS. It verifies the ONNX graph, tensor contract, finite outputs and numerical
agreement with the native PyTorch model. The manifest contains the actual ONNX
SHA-256 used by the browser. Review the checkpoint source and checksum before
substituting any model. The runtime can be reproduced by extracting
`ort.wasm.min.mjs`, `ort-wasm-simd-threaded.mjs` and
`ort-wasm-simd-threaded.wasm` from the exact npm package
`onnxruntime-web@1.22.0` and using the v1.22.0 notices.

## Test

```sh
npm ci
npm test
npx playwright install chromium webkit
.venv/bin/python tools/reference.py reference.json
FIRE_REFERENCE=reference.json npm run test:browser
```

On PowerShell, set `$env:FIRE_REFERENCE = "reference.json"` before the browser
command. The browser checks run under the same `/fire-monitor/` subpath and
compare browser masks and scores against a Python ONNX Runtime CPU and PyTorch
reference. They also exercise media controls, alarm persistence, disconnection,
stalls, visibility, model failure and retry. The small public-domain fixture set
checks the pipeline. Evaluate the intended camera angles and lighting separately
to assess detection quality.

Set `FIRE_TEST_CHROME=1` to also test the H.264 MP4 sample in an installed
Google Chrome. The bundled Chromium uses a VP8 WebM sample. The Windows
Playwright WebKit build used here decoded the MP4 over HTTP but rejected the
same bytes through a local Blob URL. Its playback assertions were skipped
after an independent Blob test, and the app's video error was verified.

### Validation results

- Two isolated exports produced the same ONNX SHA-256. The full ONNX checker
  and CPU execution passed. On the fixed native comparison input, the maximum
  absolute errors were 0.0004730 for predictions and 0.0000081 for prototypes.
- Five unit tests passed. Nine browser tests passed and one was skipped for the
  Windows WebKit Blob playback limitation described above. H.264 playback
  passed in installed Google Chrome and WebM playback passed in Chromium.
- Both Chromium and WebKit matched the independently preprocessed Python
  tensors and the Python masks on both orientations of the fire image. Their
  fire mask IoU was 1.000 in each tested orientation. All three pipelines
  returned an empty mask for the no-fire image.
- For 12 warm runs per browser on a Windows machine with an AMD Ryzen 7 5700U,
  median inference was 97.3 ms in Chromium (95.0–108.9 ms) and 94.0 ms in WebKit
  (91.0–98.0 ms). Median worker pipeline times were 101.3 and 98.0 ms,
  respectively, including preprocessing and mask reconstruction.

## Known limitations

Smoke, carbon monoxide, obscured flames and flame temperature are outside the
measurement scope. Orange reflections and bright objects can create false
positives, especially in RGB mode. The pretrained model can miss small, blue
or poorly lit flames. Camera access and playback depend on browser permissions
and codecs. Mobile Safari on physical hardware, sustained battery and thermal
behaviour, camera-lens selection and audible output need on-device verification.
