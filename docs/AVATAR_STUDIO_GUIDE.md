# OpenAmadeus Avatar Studio & VRM 1.0 ARKit-52 Guide

OpenAmadeus **v0.8.0** ships a unified **Avatar Studio** (`Setup → Display`) with three pluggable visual stages powered by a single 60 FPS behavioral loop (`AvatarBehaviorEngine`). All stages follow two strict guarantees:

- **0 GB Neural VRAM:** Every visual stage and Speech-to-Face lip-sync driver runs on CPU/WASM + standard WebGL2 so your GPU VRAM stays free for local LLMs/VLMs, Qwen3-TTS, or games.
- **100% OSI Repository & Installer:** Zero copyrighted *Steins;Gate* sprites/models and zero proprietary Live2D SDK binaries are distributed with OpenAmadeus. Everything works out of the box with the procedural **Amadeus Hologram**, and third-party assets are imported locally by the user into `DATA_DIR`.

---

## 1. The Three Pluggable Stages

| Stage | Renderer ID | Stack & Features | Hit-Test (Floating Companion) |
| :--- | :--- | :--- | :--- |
| **1. Living 2.5D / Classic 2D** | `sprite_25d` / `sprite_2d` | 60 FPS WebGL2 parallax shader (procedural relief or CPU-cached `.depth.png`), speech-reactive breathing, hair sway, and automatic 2D fallback. | 128×128 offscreen alpha mask (O(1), zero `gl.readPixels()`) |
| **2. Live2D (Cubism)** | `live2d` | Clean-room WebGL2 engine running inside an isolated `<iframe sandbox="allow-scripts">` (`connect-src 'none'`, zero `CubismWebFramework`), supporting Cubism Core 4/5/6 ABI, 30 Hz physics, motion-aware blending, layered blush, vowel sync, and 8K texture downscale. | Native `.model3.json` HitAreas mapped to 7 touch zones |
| **3. 3D VRM (WIP)** | `vrm_3d` | *(Work in progress — 3D model support is not yet finished)* `@pixiv/three-vrm` + `@pixiv/three-vrm-animation`, custom anime NPR shader on `MToonMaterial` (distance-compensated outlines, subtle paper grain attenuated on the face, amber/cyan rim light, holographic micro-glitch), `.vrma` 0.5 s crossfade, and idle FPS throttling. | Three.js `Raycaster` (zero `gl.readPixels()`) |

All three stages share the 4-layer **AvatarBehaviorEngine** (continuous PAD + Rapport affect blending, physiological eye saccades/VOR/gaze aversion, CPU Speech-to-Face lip-sync, and Simplex posture + *Nichijou* idle routines + Rapport-scaled touch reactions).

---

## 2. Speech-to-Face CPU Driver Cascade

Configure the driver in `Setup → Display → Speech-to-Face Driver` (and install optional weights in `Model Hub` right below):

- **VRM & Live2D (`Auto` mode):**
  1. **`callable-lipsync` (Apache-2.0, vendored pure-JS runtime):** Priority #1 when `callable_lipsync_tiny` (~18 MB, SHA-256 verified) is installed via Model Hub. Drives full ARKit-52 lower-face/lip coarticulation in a Web Worker without inflating the base bundle.
  2. **`HeadAudio` (MIT, ~18 KB AudioWorklet):** Immediate built-in fallback using MFCC acoustic projection onto mouth/jaw channels.
  3. **`wLipSync` (MIT, ~9 KB AudioWorklet):** Automatic fallback for 5-viseme VRMs with sum clamping `≤ 1.0` and mandibular exclusivity.
  4. **`Formant` (Web Audio FFT):** Always-available zero-download fallback.
- **2D / 2.5D Sprites:** Uses **`lipsync-2d`** (Apache-2.0, ~7 MB ONNX FP16 via Model Hub) with automatic fallback to **`Formant`**.

---

## 3. Local Asset Import by Stage

### A. Living 2.5D / Classic 2D
1. Open **Setup → Display** and select **Living 2.5D (WebGL2)** or **Classic 2D**.
2. Use **1-Click Steam Import** (if *STEINS;GATE 0* is installed locally), drag & drop `chara.mpk`, or import a Custom Avatar Pack `.zip` (template downloadable inside the panel).
3. *(Optional)* Install **Depth-Anything-V2 Small (CPU ONNX)** and **lipsync-2d** in the **Avatar Model Hub** below, then click **Generate `.depth.png` (CPU)** once for real depth parallax.

### B. Live2D (Cubism Core 5/6)
1. Open **Setup → Display** and select **Live2D (Cubism)**.
2. **Import the Runtime (once):** Download the official **`CubismSdkForWeb-5-r.5.zip`** from [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) and click **Import Core JS/ZIP**.
   - OpenAmadeus safely extracts `Core/live2dcubismcore.min.js` into local `DATA_DIR` and verifies its **SHA-256** digest against the official allowlist (unlisted builds require explicit user confirmation and still execute inside the network-blocked sandbox iframe).
3. **Import a Compiled Model Pack (`.zip`):** Click **Import Model .ZIP** and select a compiled Live2D package containing `.model3.json` and `.moc3` (skip source archives like `*-Editable.zip`).
   - Recommended community model: **[Linaqruf/kurisu-04](https://github.com/Linaqruf/kurisu-04)** (e.g. `Kurisu-08-Undertone.zip`).
   - When a package contains multiple `.model3.json` variants (e.g. `Open`, `Classic`, `Buttoned`), you can switch variants either in **Setup → Display** or directly from the compact pill next to the `CAMERA` control on the workbench stage.

### C. 3D VRM & Clean VRM 1.0 ARKit-52 Recipe (`hinzka`)

> [!NOTE]
> **Work in Progress:** 3D model (VRM) support is not finished yet and remains under active development. Some expressions, shaders, and `.vrma` animations may still require refinement.

OpenAmadeus supports both **VRM 0.x** (5 standard visemes: `aa`, `ih`, `ou`, `ee`, `oh`) and **VRM 1.0** with full **ARKit-52 Perfect Sync** blendshapes.

#### Quick Start (Ready-Made `.vrm`)
1. Open **Setup → Display**, select **3D VRM (WIP)**, and click **Import .VRM** to load any local `.vrm` file (e.g. from [VRoid Hub](https://hub.vroid.com/) with download/usage permission).
2. *(Optional)* Click **Import .VRMA** to add `.vrma` animation clips (0.5 s crossfade; Mixamo `.fbx` clips can be converted offline using MIT-licensed `fbx2vrma-converter`). Without a clip selected, OpenAmadeus runs its built-in **Procedural Idle**.

#### Clean VRM 1.0 ARKit-52 Recipe (`hinzka/52blendshapes-for-VRoid-face`)
To unlock full 52-blendshape Perfect Sync (subtle lip pucker/funnel, jaw lateral/open, brow inner/outer, cheek squint, and natural coarticulation with `callable-lipsync`):

1. **Create or export your base avatar in VRoid Studio:**
   - Export as **VRM 1.0** (`.vrm`), keeping **SpringBones** (hair/clothing physics) intact and avoiding destructive mesh decimation on the `Face` mesh.
2. **Add the 52 ARKit blendshapes with `hinzka/52blendshapes-for-VRoid-face`:**
   - Obtain the open-source blendshape preset from [hinzka/52blendshapes-for-VRoid-face](https://github.com/hinzka/52blendshapes-for-VRoid-face).
   - Apply the 52 ARKit face shapes to the exported VRoid model (via Unity + UniVRM / HANA_Tool or Blender VRM Add-on following `hinzka`'s repository instructions), verifying that standard ARKit expression keys (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthSmileLeft/Right`, `browInnerUp`, `eyeBlinkLeft/Right`, etc.) are bound in the VRM 1.0 `expressions` table.
   - Keep mouth/jaw weights normalized (`0..1`) — OpenAmadeus automatically enforces viseme clamping (`≤ 1.0`) and mandibular exclusivity (`jawOpen` vs. `aa/oh`) at runtime.
3. **Export final VRM 1.0 & import into OpenAmadeus:**
   - Export the final `.vrm` (VRM 1.0) and load it via **Setup → Display → Import .VRM**.
   - In the **Avatar Model Hub** right below, install **`callable-lipsync Tiny`** (~18 MB, CPU/WASM) and leave **Speech-to-Face Driver** on **Auto** so `callable-lipsync` drives the ARKit-52 mouth/jaw channels while `PadToArkitBlender` and `EyesAliveController` control upper-face emotion, blinks, and gaze without conflict.

---

## 4. Credits & Compliance Notice

- **Live2D Community Model Credit:** `Kurisu 08 by @linaqruf_ × Astra · STEINS;GATE fan model` (free community fan model; follow the author's non-commercial / attribution terms and do not redistribute).
- **3D VRM Preview Model Credit:** [Makise Kurisu / 牧瀬紅莉栖](https://hub.vroid.com/en/characters/8276698905559025084/models/7316914820220871940) (Lab Coat) by [er123wjenny](https://hub.vroid.com/en/users/27870955) (VRoid Hub; external model loaded locally, follow the author's terms and do not redistribute).
- **ARKit-52 Blendshape Resource:** [`hinzka/52blendshapes-for-VRoid-face`](https://github.com/hinzka/52blendshapes-for-VRoid-face).
- **IP & OSI Compliance:** OpenAmadeus is licensed under **AGPL-3.0-or-later**. No *Steins;Gate* sprites, audio, 3D/Live2D models, or Live2D Cubism SDK files (`live2dcubismcore.min.js` / `CubismWebFramework`) are included in this repository or its releases. All third-party assets remain exclusively on the user's local machine under `DATA_DIR`.
