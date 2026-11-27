# Object Detection Annotator

Bounding-box annotation for object-detection datasets, with model-assisted
baseline labels and continuous autosave in **YOLO** format. Built around the
pothole detector (YOLO26s `runs_ps_v2`) so new images arrive with suggested
boxes you only have to correct.

Runs on macOS, Windows and Linux — PySide6 + ONNX Runtime + OpenCV, no other
services and no network access at runtime.

> **Model weights are not included in this repository.** The `models/` folder
> is intentionally empty. Manual annotation works without them; auto-labelling
> needs them. See [Add a model](#add-a-model).

---

## Contents

- [Requirements](#requirements)
- [Install](#install) — [macOS](#macos) · [Windows](#windows) · [Linux](#linux)
- [Add a model](#add-a-model)
- [Running it](#running-it)
- [Hardware acceleration](#hardware-acceleration)
- [Workflow](#workflow)
- [Survey sessions](#survey-sessions)
- [Project layout on disk](#project-layout-on-disk)
- [Keyboard](#keyboard)
- [Classes](#classes)
- [The model](#the-model)
- [Troubleshooting](#troubleshooting)

---

## Requirements

| | |
|---|---|
| Python | 3.10 – 3.12 (3.11 recommended; PySide6 wheels lag on brand-new releases) |
| Model | any YOLO detect model as `.onnx` — currently `yolov26_ps_v3.onnx`, supplied separately; see [Add a model](#add-a-model) |
| Disk | ~700 MB for the virtual environment, 36 MB for the model |
| GPU | optional; see [Hardware acceleration](#hardware-acceleration) |

A desktop session is required — this is a GUI app, not a headless tool.

---

## Install

### macOS

```bash
# 1. Prerequisites (Homebrew: https://brew.sh)
brew install python@3.11

# 2. Clone
git clone https://github.com/SuyashMali/object_detection_annotator.git
cd object_detection_annotator

# 3. Virtual environment + dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Add a model (see "Add a model" below)
cp /path/to/yolov26_ps_v3.onnx models/

# 5. Run
python annotate.py
```

Once installed you can start it from Finder: **double-click `Annotate.command`**.
It finds `.venv` on its own.

The first double-click may be refused by Gatekeeper ("cannot be opened because
it is from an unidentified developer"). Right-click the file → **Open** → Open,
once; after that double-clicking works. If Terminal leaves a dead window behind
after you quit the app, set Terminal → Settings → Profiles → Shell → *When the
shell exits* → **Close if the shell exited cleanly**.

### Windows

```powershell
# 1. Prerequisites — install Python 3.11 and Git from python.org / git-scm.com, or:
winget install Python.Python.3.11
winget install Git.Git

# 2. Clone
git clone https://github.com/SuyashMali/object_detection_annotator.git
cd object_detection_annotator

# 3. Virtual environment + dependencies
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Add a model (see "Add a model" below)
Copy-Item C:\path\to\yolov26_ps_v3.onnx models\

# 5. Run
python annotate.py
```

If PowerShell refuses to run the activation script, allow local scripts for
your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Once installed, **double-click `Annotate.bat`** in Explorer. It uses `.venv`
when present and pauses on error so you can read the message.

Use `cmd.exe` instead of PowerShell? Activate with `.venv\Scripts\activate.bat`
and copy the model with `copy C:\path\to\yolov26_ps_v3.onnx models\`.

### Linux

```bash
# 1. Prerequisites — Debian / Ubuntu
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git \
    libgl1 libegl1 libxkbcommon-x11-0 libdbus-1-3 \
    libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0

# Fedora / RHEL
#   sudo dnf install -y python3 python3-pip git mesa-libGL libxkbcommon-x11 \
#       xcb-util-cursor xcb-util-wm xcb-util-keysyms dbus-libs
# Arch
#   sudo pacman -S --needed python python-pip git libxkbcommon-x11 xcb-util-cursor

# 2. Clone
git clone https://github.com/SuyashMali/object_detection_annotator.git
cd object_detection_annotator

# 3. Virtual environment + dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Add a model (see "Add a model" below)
cp /path/to/yolov26_ps_v3.onnx models/

# 5. Run
python annotate.py
```

The `libxcb-*` / `libxkbcommon-x11` packages are what Qt needs to open a
window; without them PySide6 fails at startup with
`qt.qpa.plugin: Could not load the Qt platform plugin "xcb"`. On Wayland Qt
uses XWayland by default, which is fine; force native Wayland with
`QT_QPA_PLATFORM=wayland` if you prefer.

You can also use the shell launcher, which finds `.venv` on its own:

```bash
./annotate.sh          # chmod +x annotate.sh first if the bit was lost
```

---

## Add a model

The weights are private and are **not distributed with this repository**. Get a
model from the project maintainer — currently `yolov26_ps_v3.onnx` (classes
`pothole`, `damage`, `manhole`) — and copy it into the `models/` folder at the
repository root. Any number of models can sit there side by side:

```
object_detection_annotator/
└── models/
    ├── yolov26_ps_v3.onnx         ← any file name ending in .onnx
    └── yolo26s_ps_v2_b3.onnx
```

| Platform | Command (from the repository root) |
|---|---|
| macOS / Linux | `cp /path/to/yolov26_ps_v3.onnx models/` |
| Windows (PowerShell) | `Copy-Item C:\path\to\yolov26_ps_v3.onnx models\` |
| Windows (cmd) | `copy C:\path\to\yolov26_ps_v3.onnx models\` |

Or simply drag the file into the `models` folder in Finder / Explorer / your
file manager.

**The Model dropdown lists every `.onnx` file in `models/`**, newest first, so
the model you added most recently is selected by default. The folder is read
again each time you open the dropdown, so a model copied in while the app is
running shows up without a restart. Hover over an entry to see its classes.
Only ONNX runs here — `.pt` and `.engine` files are ignored; see
[Exporting your own model](#exporting-your-own-model).

**Classes come from the model**, which records its class names when exported:

- **Multi-class model** (e.g. ps_v3): every box keeps the model's class,
  matched to the project's classes **by name**. A class the project does not
  have yet is added to `classes.txt` / `data.yaml` when you click Auto-label,
  and the status bar says which were added.
- **Single-class model** (e.g. ps_v2): boxes go to the class selected in the
  class panel, so a one-class detector can label whichever class you are
  working on.

**Check it landed correctly** — a model is tens of MB:

```bash
ls -lh models/                  # macOS / Linux
```

```powershell
Get-ChildItem models            # Windows
```

Files under 1 KB are skipped, and a damaged or half-copied `.onnx` is listed
as "(unreadable)". With no model at all, manual annotation still works and
**Auto-label** says that the folder is empty.

**The weights never get committed.** `.gitignore` excludes `*.onnx`, `*.pt`,
`*.pth`, `*.engine` and everything else inside `models/`, so files you drop in
stay local. To confirm before you push:

```bash
git check-ignore -v models/yolov26_ps_v3.onnx   # prints the rule that ignores it
git status                                      # no model may be listed
```

### Exporting your own model

Export an Ultralytics YOLO detect model to ONNX (in the training environment):

```bash
yolo export model=best.pt format=onnx imgsz=640
```

Then copy the `.onnx` into `models/`. The decoder accepts any YOLO ONNX export
that:

- takes a **640×640** RGB input, scaled 0–1, letterboxed with grey padding;
- outputs either the **plain detect head** `(batch, 4 + classes, anchors)` or
  **end-to-end rows** `(batch, N, 6)` = `x1, y1, x2, y2, score, class`;
- has a fixed or dynamic batch size (unused slots of a fixed batch are filled
  with black frames).

Ultralytics writes the class names into the file automatically. An export
without them is still usable, but every box goes to the active class. There is
no preprocessing step, so a model trained with CLAHE or another transform will
produce poor boxes here.

---

## Running it

Any of these, from the repository root with the virtual environment active:

```bash
python annotate.py        # the launcher script
python -m annotator       # the package entry point
```

Or without activating anything:

| Platform | Action |
|---|---|
| macOS | double-click `Annotate.command` |
| Windows | double-click `Annotate.bat` |
| Linux | `./annotate.sh` (or double-click it, if your file manager is set to run executables) |

On start-up the console prints the ONNX Runtime version, the accelerator in use
and the platform, e.g.
`[annotator] ONNX Runtime 1.30.0 | CoreML (Apple GPU/ANE) | Darwin arm64`.

---

## Hardware acceleration

The best available ONNX Runtime execution provider is detected at start-up and
shown in the header chip — green when an accelerator is active, amber for CPU
only. Preference order:

| Provider | Hardware |
|---|---|
| TensorRT | Jetson / NVIDIA (FP16) |
| CUDA | NVIDIA GPU |
| CoreML | Apple GPU + Neural Engine |
| DirectML | Windows GPU (any vendor) |
| ROCm | AMD GPU |
| CPU | fallback |

Each candidate is tried with its options, then bare, then the next one down, so
a build that advertises a provider it cannot initialise degrades quietly
instead of crashing.

The plain `onnxruntime` wheel in `requirements.txt` gives you CoreML on macOS
and CPU elsewhere. For a GPU elsewhere, install the matching build **instead**
of it (they conflict — uninstall `onnxruntime` first):

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu         # NVIDIA, needs a matching CUDA/cuDNN
pip install onnxruntime-directml    # Windows GPU
```

Measured on an M-series Mac: **~19 ms/image on CoreML vs ~157 ms on CPU**.

---

## Workflow

1. **New Project** — pick a folder; the YOLO layout is created inside it.
   **Open Project** also accepts a plain folder of images (the folder becomes
   the image directory and `labels/` is created beside it) and a
   [survey session](#survey-sessions) recorded by the vehicle.
2. **Add Images** — select one or many files; they are copied into the dataset
   and then run through the model to produce **baseline annotations** (dashed
   outlines = model-suggested).
3. **Refine** — draw missing boxes, drag or resize wrong ones, delete false
   positives, reassign classes. Editing a box marks it human-confirmed (solid
   outline).
4. Every change is **written to disk immediately** — there is no save step. The
   status bar shows the last save time.

**The model only runs when you ask it to.** Opening or creating a project never
starts a detection pass over images that are already in the dataset. Inference
happens on exactly three triggers:

| Trigger | Scope |
|---|---|
| Importing images | the newly added files only |
| **Auto-label** button | every image that has no annotations yet |
| `A`, or right-click → auto-label | the current image / the selected images, replacing what is there |

Only the last of those overwrites existing boxes, so curated work is never
silently replaced.

---

## Survey sessions

A session folder written by the survey vehicle can be opened directly — with
**Open Project** or **New Project** — and is converted into a project in place.
Sessions with only the front camera and sessions with left/right side views
are both supported.

```
<session>/                          <session>/
├── frames/  front_003354.jpg …     ├── images/   kept frames            ← frames/ renamed
├── json/    frame_003354.json …    ├── labels/   YOLO labels            ← new
├── depth/                     →    ├── removed/  frames/  json/         ← left-out files
└── session.json, potholes.json …   ├── json/  depth/                    ← kept records, unchanged
                                    └── classes.txt, data.yaml, session files …
```

The app recognises a session by its `frames/` folder plus either
`session.json` or `pothole-survey/frame` JSON records, and shows a dialog
before changing anything. The dialog previews the result live as you change
the options.

### Options

| Option | Effect |
|---|---|
| **Keep only every *n*th frame** (default *n* = 10) | Drops consecutive near-duplicate frames. Counted over the session's frame indices, so front, left and right are thinned at the same moments. |
| **Always keep frames with detections** (on by default) | Thinning then drops only frames without boxes, so every recorded box reaches the labels. Turn it off to thin detection frames too. |
| **Remove the frames of** left / right / both | Drops the chosen side camera(s) and their boxes. Shown only when the session has side views. |

The preview shows how many of the recorded boxes each choice keeps, e.g.
"1662 of 1662 recorded boxes".

Nothing is deleted. Left-out images go to `removed/frames/`. A JSON record goes
to `removed/json/` only when *every* image of its frame was left out — removing
just the side views keeps all records, because the front frames still need them.
`removed/` mirrors the original layout, so moving files back restores the
session. `depth/` is never touched; depth maps of removed frames stay where
they are.

### Labels

- **`frames/` is renamed to `images/`**: the files are moved, not copied, so
  images are never duplicated on disk. Anything else that reads `frames/` from
  that session (for example the vehicle's review tools) will no longer find the
  images.
- **Boxes are exactly what the vehicle recorded.** Every entry in each record's
  `potholes` list is imported, including optical-flow tracker predictions
  (`detected: false`). The pixel `bbox_xyxy` is converted to normalised YOLO
  `cls cx cy w h` against the frame's real size and clipped to the image.
- **The class is the vehicle's final verdict** — the record's `class` field
  (`pothole`, `damage`, `manhole`, …), falling back to `model_class` for older
  records that lack it. Each class found is added to `classes.txt` /
  `data.yaml`.
- **Not every model detection has a box in the JSON.** The recorder writes a box
  only once its tracker has *confirmed* a pothole (seen over several frames and
  plausibly sized). Detections that never got that far are saved only as a
  count, `inference.raw_detections`, so they cannot be imported. The dialog
  shows both numbers. Run **Auto-label** on those frames to get model boxes for
  them.
- **Frames the model processed but found nothing on get a blank label file**,
  marking them as background samples for training.
- **Frames with no detection record stay unlabelled** (no label file). This
  covers a session recorded without JSON, a tail of frames written after the
  JSON stopped, or a truncated record. Nothing is known about what the model
  saw on these frames, so marking them background could teach the model to
  ignore real potholes. Use **Auto-label** on them if you want baseline boxes.
- Both record versions are read: `v3` names each box's image directly, while
  `v2` names only the camera and the image is looked up in the record.

### Runs once

The JSON import, like model auto-labelling, happens **only when the project is
created**. Converting renames `frames/`, so reopening the folder later opens it
as a normal project: nothing is re-imported, the model does not run, and your
edits are left alone. The model runs on existing images only when you click
**Auto-label** or press `A`.

If a conversion is interrupted, opening the folder again finishes it. Files
already moved to `removed/` are taken into account, so the frames are never
thinned twice, even if you pick different options the second time. Label files
that already exist are kept.

---

## Project layout on disk

```
<project>/
├── data.yaml        # path / train / val / nc / names  (Ultralytics descriptor)
├── classes.txt      # one class per line, index = line number
├── images/          # image files
├── labels/          # <stem>.txt  ->  "cls cx cy w h"  (normalised 0-1)
└── .annotool.json   # tool state: which images the model has already seen
```

`train` and `val` both point at `images/` — **split them before training** if
you need a held-out set, otherwise validation metrics are measured on the
training data and will look better than reality.

An image annotated with zero boxes still gets an empty `.txt`, which YOLO reads
as an explicit background sample rather than missing data. Label writes are
atomic (temp file + rename), so an interrupted write cannot leave half a label
behind.

---

## Keyboard

`Ctrl` below is `⌘` on macOS — Qt maps it for you.

| Key | Action |
|---|---|
| `D` / `W` | Draw-box mode |
| `V` / `Esc` | Select mode (`Esc` also clears the selection) |
| `N` / `→` | Next image |
| `P` / `←` | Previous image |
| `Tab` / `Shift+Tab` | Cycle boxes on this image |
| `1`–`9` | Set active class; reassigns the selected box |
| `Del` | Delete selected box |
| `Shift+Del` | Clear all boxes on this image |
| `Ctrl+Z` | Undo (per image, 60 steps) |
| `Ctrl+S` | Force a save |
| `A` | Re-run the model on the current image |
| `F` / `Ctrl+0` | Fit image to view |
| `Ctrl++` / `Ctrl+-` | Zoom in / out |
| Wheel | Zoom at cursor |
| Space-drag / middle-drag | Pan |
| `Alt`+arrows | Nudge selected box 1 px (`Shift` for 10 px) |
| `Ctrl+O` | Add images |
| `Ctrl+Shift+O` / `Ctrl+N` | Open / new project |

Single-key shortcuts are suppressed while you are typing in a text field.

---

## Classes

Add, rename and delete classes from the right-hand panel. Deleting a class
rewrites every label file in the dataset: its boxes are dropped and higher
class indices shift down, so labels stay aligned with `classes.txt` and
`data.yaml`. A dataset must keep at least one class.

---

## The models

Both are YOLO26s detectors from the survey-vehicle work, exported the way the
vehicle runs them:

| File | Classes | Run |
|---|---|---|
| `yolov26_ps_v3.onnx` | `pothole`, `damage`, `manhole` | **runs_ps_v3**, 100 epochs, finished 2026-11-02 — current |
| `yolo26s_ps_v2_b3.onnx` | `pothole` | runs_ps_v2, Ultralytics 8.4.152, trained 2026-10-14 on `ps_custom_data` |

Export details the decoder depends on:

- static **batch of 3** (the survey vehicle runs front/left/right together), so
  the annotator pads the two unused slots with black frames and discards their
  output — 3× the compute per image, which the GPU absorbs. A batch-1 or
  dynamic-batch re-export would remove that waste;
- **plain detect head**, output `(3, 4 + classes, 8400)` — `(3, 7, 8400)` for
  ps_v3 — so NMS runs in `annotator/core/detector.py` (IoU 0.7, at most 100
  boxes per image);
- **no CLAHE** — both were trained on plain RGB.

The decoder mirrors the vehicle's, so a box here is the box the vehicle would
produce for the same image. The baseline confidence threshold defaults to
**0.20**; lower it in the toolbar to surface more candidates to review.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| "There is no .onnx model" / the dropdown says *No models in models/* | No usable model in `models/`. Follow [Add a model](#add-a-model). |
| A model is listed as *(unreadable)* | The file is damaged, half-copied or not an ONNX model — copy it again. |
| Every box gets the same class | The model has one class, or its export has no class names; such boxes go to the class selected in the class panel. |
| "Could not load the model" | The file is damaged or not an ONNX model — copy it again; a model is tens of MB. |
| `Could not load the Qt platform plugin "xcb"` (Linux) | Missing Qt system libraries; install the `libxcb-*` / `libxkbcommon-x11` packages listed under [Linux](#linux). |
| `Annotate.command` opens in a text editor (macOS) | The executable bit was lost. `chmod +x Annotate.command`. |
| Gatekeeper blocks `Annotate.command` | Right-click → **Open** → Open, once. |
| PowerShell will not activate the venv | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. |
| `pip install PySide6` finds no wheel | Your Python is too new (or 32-bit). Use 3.11. |
| Header chip is amber / labelling is slow | CPU-only ONNX Runtime; install `onnxruntime-gpu` or `onnxruntime-directml` as above. |
| Auto-labelling finds nothing | Confidence threshold too high, or the images are unlike the training data. Lower the threshold in the toolbar. |

---

## Repository layout

```
.
├── annotate.py              # launcher: python annotate.py
├── Annotate.command         # macOS double-click launcher
├── Annotate.bat             # Windows double-click launcher
├── annotate.sh              # Linux launcher
├── requirements.txt
├── models/                  # empty in git — put the .onnx weights here
└── annotator/
    ├── app.py               # QApplication wiring, model folder resolution
    ├── __main__.py          # python -m annotator
    ├── core/
    │   ├── autolabel.py     # background inference worker (QThread)
    │   ├── detector.py      # model discovery, ONNX session, letterbox, NMS, decode
    │   ├── project.py       # dataset on disk: images, labels, classes, autosave
    │   ├── runtime.py       # execution-provider selection
    │   ├── shapes.py        # Box
    │   └── survey.py        # survey-vehicle session -> project conversion
    └── ui/
        ├── main_window.py   # toolbar, shortcuts, orchestration
        ├── canvas.py        # draw / drag / zoom / pan
        ├── panels.py        # image list, class list, annotation list
        └── theme.py         # stylesheet and palette
```
