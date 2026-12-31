# OpenAmadeus Avatar Studio & BYOM Guide (`v0.10.5`)

OpenAmadeus ships a unified **Avatar Studio** (`Setup → Display`) with three pluggable visual stages powered by a single 60 FPS behavioral loop (`AvatarBehaviorEngine`). All default stages follow two strict guarantees:

- **0 GB Neural VRAM (Default):** Every visual stage, CPU Speech-to-Face driver (`wav2arkit_cpu`, `callable-lipsync`, `HeadAudio`, `wLipSync`, `Formant`), and the `.vrma` State Machine + 6-Layer Procedural 3D motion stack run on CPU/WASM + standard WebGL2 so GPU VRAM stays free for local LLMs/VLMs, Qwen3-TTS, or games.
- **100% OSI Repository & Installer:** Zero copyrighted *Steins;Gate* sprites/models and zero proprietary Live2D SDK binaries are distributed with OpenAmadeus. Everything works out of the box with the procedural **Amadeus Hologram**, and third-party assets remain solely on your machine under `DATA_DIR` (Bring Your Own Model — **BYOM**).

---

## 1. The Three Pluggable Stages

| Stage | Renderer ID | Stack & Features | Hit-Test (Floating Companion) |
| :--- | :--- | :--- | :--- |
| **1. Living 2.5D / Classic 2D** | `sprite_25d` / `sprite_2d` | 60 FPS WebGL2 parallax shader (procedural relief or CPU-cached `.depth.png`), speech-reactive breathing, hair sway, and automatic 2D fallback. | 128×128 offscreen alpha mask (O(1), zero `gl.readPixels()`) |
| **2. Live2D (Cubism)** | `live2d` | Clean-room WebGL2 engine running inside an isolated `<iframe sandbox="allow-scripts">` (`connect-src 'none'`, zero `CubismWebFramework`), supporting Cubism Core 4/5/6 ABI, 30 Hz physics, motion-aware blending, layered blush, vowel sync, and 8K texture downscale. | Native `.model3.json` HitAreas mapped to 7 touch zones |
| **3. 3D VRM (WIP)** | `vrm_3d` | *(Work in progress — still under active refinement in `v0.10.5`)* `@pixiv/three-vrm` + `@pixiv/three-vrm-animation`, dual VRM 0.0 / 1.0 support, neutral MToon lighting or optional Huke NPR shader, 60 Hz sub-stepped SpringBones, `.vrma` State Machine (`0.45 s` crossfade) + 6-Layer Procedural fallback, `faceOnly` ARKit-52 packets via `MotionBroker`, and built-in GLB metadata inspector. | Three.js `Raycaster` (zero `gl.readPixels()`) |

All three stages share the **AvatarBehaviorEngine** (continuous PAD + Rapport affect blending, physiological eye saccades/VOR/Andrist gaze aversion, Speech-to-Face lip-sync, `FacialArbitrator` with safety caps, and additive ALMA breathing + posture).

---

## 2. Speech-to-Face Pipeline (`wav2arkit_cpu`, GPU `face3d` & `MotionBroker`)

In `v0.10.5`, OpenAmadeus supports both **0 GB VRAM CPU** and **optional GPU** neural facial animation routed through **`MotionBroker`** (`server/app/services/motion_broker.py`):

- **Optional GPU `face3d_lam` (~390 MB, `server/gpu_worker/`):** Runs minimal Apache-2.0 **`LAM_Audio2Expression`** (`server/gpu_worker/modules/face3d.py`) on an isolated `torch.cuda.Stream()`, streams ARKit-52 frames over **`WS /v1/motion/ws`** with barge-in cancellation, and auto-fetches pinned SHA-256 weights on Colab. If disconnected, `MotionBroker` falls back transparently to `wav2arkit_cpu`.
- **Optional BYO Audio2Face-3D NIM gRPC:** `server/gpu_worker/modules/byo_nim_grpc.py` supports user-supplied gRPC NIM endpoints inside the isolated GPU worker (never inside the CPU desktop sidecar lockfiles).
- **CPU `wav2arkit_cpu` (~404 MB ONNX, 0 GB Neural VRAM):** Runs in `WorkloadClass.FACE_3D` (`<= 2` ORT threads, zero spin-wait, 23-tap Hann FIR anti-aliasing `24 kHz → 16 kHz`, 60 s idle unload) and emits **`faceOnly`** packets into `OpenAniRetargeter`, preserving `.vrma` / 6-layer procedural body motion while pausing `callable-lipsync` automatically in `VrmAvatarStage`.
- **Browser CPU Fallback Cascade (`Setup → Display → Speech-to-Face Driver`):**
  - *VRM & Live2D (`Auto` mode):*
    1. **`callable-lipsync` (Apache-2.0, vendored pure-JS runtime):** ~18 MB SHA-256 verified weights via Model Hub. Drives ARKit-52 lower-face/lip coarticulation in a Web Worker.
    2. **`HeadAudio` (MIT, ~18 KB AudioWorklet):** MFCC acoustic projection onto mouth/jaw channels.
    3. **`wLipSync` (MIT, ~9 KB AudioWorklet):** Fallback for 5-viseme VRMs (`≤ 1.0` sum clamp and mandibular exclusivity).
    4. **`Formant` (Web Audio FFT):** Always-available zero-download fallback.
  - *2D / 2.5D Sprites:* **`lipsync-2d`** (~7 MB ONNX FP16 via Model Hub) → **`Formant`**.

---

## 3. Visual Novel Sprite Extraction (*STEINS;GATE 0* — BYO Legal Copy)

> **Legal Notice:** OpenAmadeus distributes **zero** *STEINS;GATE 0* sprites or game archives. Extraction runs 100% locally on your own legally owned copy.

Open **Setup → Display → VN Sprite Studio** and choose one of three methods:

1. **1-Click Steam / GOG Auto-Detect:**
   - Automatically scans Windows Registry, `steamapps/libraryfolders.vdf`, and default Steam/GOG install folders for `STEINS;GATE 0/USRDIR/chara.mpk` (or `chara.mpk`).
   - Click **Import from Steam** once detected.
2. **Drag-and-Drop / Local Path:**
   - Drag and drop `chara.mpk` (~1.5 GB; upload cap 2.5 GB) directly into the dropzone, or paste its full local path.
   - You can also import a Custom Avatar Pack `.zip` (template downloadable inside the panel).
3. **Environment Variable Override (`AMADEUS_SG0_MPK_PATH`):**
   - Set `AMADEUS_SG0_MPK_PATH=/path/to/STEINS;GATE 0/USRDIR/chara.mpk` in `server/.env` if your game sits on a custom drive or non-standard launcher path.

**What gets extracted & where it lives:**
- `server/app/services/sprites/mpk_reader.py` + `lay_compositor.py` unpack and composite the **174** Kurisu expression and pose PNGs locally into `DATA_DIR/sprites/` (never uploaded or committed).
- **Generating `.depth.png` for Living 2.5D (0 GB VRAM):**
  1. Open **Setup → Model Hub** and install **`depth_anything_v2_small`** (~26 MB CPU ONNX) and **`lipsync_2d`** (~7 MB).
  2. Return to **Setup → Display** and click **Generate `.depth.png` (CPU)**. Depth maps are cached once alongside each sprite in `DATA_DIR/sprites/` and drive real-time WebGL2 parallax at 0 GB neural VRAM.

---

## 4. Recommended Community Models (External Links / BYOM)

> OpenAmadeus **never** re-hosts third-party models. Download directly from the original creators, respect their license terms, and import locally into `DATA_DIR`.

- **3D VRM:**
  - **[Makise Kurisu / 牧瀬紅莉栖 (Lab Coat)](https://hub.vroid.com/en/characters/8276698905559025084/models/7316914820220871940)** by **[er123wjenny](https://hub.vroid.com/en/users/27870955)** *(VRoid Hub)*
  - Optional open-source ARKit-52 blendshape preset for VRoid faces: **[`hinzka/52blendshapes-for-VRoid-face`](https://github.com/hinzka/52blendshapes-for-VRoid-face)**
- **Live2D:**
  - **Kurisu 08** by **[@linaqruf_](https://x.com/linaqruf_) × Astra** *(STEINS;GATE fan model)*
  - **Kurisu 04** — **[`github.com/Linaqruf/kurisu-04`](https://github.com/Linaqruf/kurisu-04)** by **[@linaqruf_](https://x.com/linaqruf_)**
- **Official Live2D Runtime (required once for Live2D stage):**
  - **[Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/)** (`CubismSdkForWeb-5-r.5.zip`) — imported once via **Setup → Display → Import Core JS/ZIP** with SHA-256 verification into local `DATA_DIR` (executes strictly inside the network-blocked `<iframe sandbox="allow-scripts">`).

---

## 5. Live2D Quick Setup

1. Open **Setup → Display** and select **Live2D (Cubism)**.
2. **Import the Runtime (once):** Download `CubismSdkForWeb-5-r.5.zip` from the official link above and click **Import Core JS/ZIP**.
3. **Import a Compiled Model Pack (`.zip`):** Click **Import Model .ZIP** and select a compiled Live2D archive containing `.model3.json` and `.moc3` (skip source archives like `*-Editable.zip`).
   - Multi-variant packages (e.g. `Open`, `Classic`, `Buttoned`) can be switched in **Setup → Display** or from the compact pill next to `CAMERA` on the stage.

---

## 6. 3D VRM (WIP) — Clean BYOM Guide & Inspection Budgets

> [!NOTE]
> **Work in Progress (`v0.10.5`):** 3D VRM support remains labeled **(WIP)** while visual polish, shaders, and motion workflows continue to mature. You can import any compatible `.vrm` (0.0 or 1.0) locally and inspect its spec, ARKit-52 coverage, creator license, and geometry budget directly in **Setup → Display**.

### Recommended Runtime Budgets (Checked Automatically by Avatar Studio)
When you import or select a `.vrm` model, OpenAmadeus runs a local pure-Python GLB metadata inspector (16 MB JSON chunk cap, cached in `DATA_DIR/avatars/vrm/state.json`) and displays:
- **Spec Version:** `VRM 1.0` (`VRMC_vrm`) or `VRM 0.0` (`VRM`).
- **ARKit-52 Coverage:** `X/52` matched canonical Apple ARKit expressions (plus missing keys if partial).
- **Geometry & Physics Budget (`OK` / `WARN`):** Triangles **25k–55k**, Materials **4–8**, SpringBones **60–120** joints.
- **Creator License Reader:** title, author(s), license name/URL, commercial use, attribution, redistribution, and modification terms embedded in the `.vrm`.

### Track 1: VRoid Studio 1.0 → VRM 1.0 + ARKit-52 (`HANA_Tool` / Blender)
1. **Export Base Model in VRoid Studio (1.x+):** Keep hair/clothing SpringBone groups tidy (`60–120` joints, `4–8` materials, `25k–55k` triangles) and export as **VRM 1.0** (`.vrm`).
2. **Add the 52 ARKit Blendshapes:**
   - **Unity + UniVRM / `HANA_Tool`:** Apply the 52 ARKit shapes (or [`hinzka/52blendshapes-for-VRoid-face`](https://github.com/hinzka/52blendshapes-for-VRoid-face)) and bind all 52 canonical keys under `VRMC_vrm.expressions.custom`.
   - **Blender (`VRM-Addon-for-Blender`):** Attach/transfer the 52 ARKit shape keys onto the `Face` mesh, create matching VRM 1.0 Custom Expressions, and re-export as **VRM 1.0**.
3. **Import into OpenAmadeus:** **Setup → Display → 3D VRM (WIP) → Import .VRM** and verify `VRM 1.0`, `ARKit-52 (52/52)`, and `BUDGET OK`.

### Track 2: VRM 0.0 (VRoid Beta) → Blender ARKit-52 Conversion
1. Import VRM 0.0 in Blender (`VRM-Addon-for-Blender`) and check `Face` mesh shape keys (often prefixed `Face.M_F00_000_00_`).
2. Normalize prefixes, generate/transfer the 52 canonical ARKit shape keys (keeping `eyeBlinkLeft`/`Right` separated from smiles), and create matching **BlendShapeClips** under VRM 0.0 `blendShapeMaster` (`@pixiv/three-vrm` reads registered clips, not raw unbound morph targets).
3. Test extreme weights (`1.0`) and trim overshooting shapes to ~`0.65–0.85` effective travel. OpenAmadeus's `FacialArbitrator` also enforces per-channel caps, emotional soft ducking (`1 - 0.65 * speech_activity`), and hard ceilings (`≤ 1.00`).
4. Re-export and verify `ARKit-52 (52/52)` in the Active Avatar Inspection card.

### Track 3: Offline MMD `.pmx` → VRM 1.0 Conversion
Using **Blender** + **`mmd_tools`** + **`VRM-Addon-for-Blender`** offline (respecting original creator licenses, never redistributing converted binaries): map bones to VRM 1.0 Humanoid, convert materials to **MToon 1.0**, rebuild **SpringBones**, map facial morphs, fill VRM Meta license fields, and export **VRM 1.0**.

---

## 7. Clean `.vrma` Motion Sources & State Machine Slots

OpenAmadeus drives 3D VRM bodies in **0 GB VRAM** using the **`VrmaStateMachine`** (`0.45 s` crossfade) layered cleanly under additive ALMA breathing, gaze/VOR/blinking, `FacialArbitrator`, `faceOnly` ARKit-52 packets (`wav2arkit_cpu` / `face3d_lam`), and 60 Hz SpringBones.

- **Assigning Slots (`Setup → Display → Import .VRMA`):** Choose **`AUTO .VRMA (STATES)`** (routes `idle`, `listening`, `thinking`, `speaking`, `happy`, `tsundere`, `crossed_arms`), **`PROCEDURAL 6 LAYERS`**, or pin any clip manually (`LOOP` / `1X HOLD`). Unassigned states fall back smoothly to `idle` or Procedural 6 Layers.
- **Clean `.vrma` Sources:** VRoid Official 7-Pack (`.vrma`), Quaternius (CC0 Public Domain, retargeted offline in Blender), or offline Mixamo (`.fbx` → `.vrma` via MIT **`fbx2vrma-converter`** or Blender).

---

## 8. Experimental: `OpenANI-1` (Off by Default)

OpenAmadeus `v0.10.5` keeps **`OpenANI-1` (`Apache-2.0`)** strictly optional and disabled by default (`openAniMode = "off"`). When explicitly enabled in the collapsed **Experimental** section of **Setup → Display** (or **Cortex**), it installs into isolated `DATA_DIR/venvs/openani` using `.safetensors` weights only (zero `pickle`, zero PyTorch in the base CPU sidecar). `vram_profile` checks local GPU headroom automatically and falls back to CPU when needed.

---

## 9. Compliance & Zero-Bundled-Assets Policy

- **License:** **`AGPL-3.0-or-later`**. See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for full runtime and Model Hub SPDX attributions.
- **BYOM Isolation:** Zero copyrighted *Steins;Gate* sprites, audio, 3D/Live2D models, or proprietary Live2D Cubism SDK binaries are bundled in the repo, fixtures, or releases.
