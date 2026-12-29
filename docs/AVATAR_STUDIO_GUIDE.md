# OpenAmadeus Avatar Studio & BYOM VRM Guide

OpenAmadeus ships a unified **Avatar Studio** (`Setup → Display`) with three pluggable visual stages powered by a single 60 FPS behavioral loop (`AvatarBehaviorEngine`). All default stages follow two strict guarantees:

- **0 GB Neural VRAM (Default):** Every visual stage, Speech-to-Face lip-sync driver, and the `.vrma` State Machine + 6-Layer Procedural 3D motion stack run on CPU/WASM + standard WebGL2 so GPU VRAM stays free for local LLMs/VLMs, Qwen3-TTS, or games.
- **100% OSI Repository & Installer:** Zero copyrighted *Steins;Gate* sprites/models and zero proprietary Live2D SDK binaries are distributed with OpenAmadeus. Everything works out of the box with the procedural **Amadeus Hologram**, and third-party assets are imported locally by the user into `DATA_DIR` (Bring Your Own Model — **BYOM**).

---

## 1. The Three Pluggable Stages

| Stage | Renderer ID | Stack & Features | Hit-Test (Floating Companion) |
| :--- | :--- | :--- | :--- |
| **1. Living 2.5D / Classic 2D** | `sprite_25d` / `sprite_2d` | 60 FPS WebGL2 parallax shader (procedural relief or CPU-cached `.depth.png`), speech-reactive breathing, hair sway, and automatic 2D fallback. | 128×128 offscreen alpha mask (O(1), zero `gl.readPixels()`) |
| **2. Live2D (Cubism)** | `live2d` | Clean-room WebGL2 engine running inside an isolated `<iframe sandbox="allow-scripts">` (`connect-src 'none'`, zero `CubismWebFramework`), supporting Cubism Core 4/5/6 ABI, 30 Hz physics, motion-aware blending, layered blush, vowel sync, and 8K texture downscale. | Native `.model3.json` HitAreas mapped to 7 touch zones |
| **3. 3D VRM (WIP)** | `vrm_3d` | *(Work in progress — 3D VRM stage remains under active refinement in v0.9.5)* `@pixiv/three-vrm` + `@pixiv/three-vrm-animation`, dual VRM 0.0 / 1.0 support, neutral MToon lighting or optional Huke NPR shader, 60 Hz sub-stepped SpringBones, `.vrma` State Machine (`0.45 s` crossfade) + 6-Layer Procedural fallback, and built-in GLB metadata inspector. | Three.js `Raycaster` (zero `gl.readPixels()`) |

All three stages share the **AvatarBehaviorEngine** (continuous PAD + Rapport affect blending, physiological eye saccades/VOR/Andrist gaze aversion, CPU Speech-to-Face lip-sync, `FacialArbitrator` with safety caps, and additive ALMA breathing + posture).

---

## 2. Speech-to-Face CPU Driver Cascade

Configure the driver in `Setup → Display → Speech-to-Face Driver` (and install optional weights in the **Model Hub** tab):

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
3. *(Optional)* Install **Depth-Anything-V2 Small (CPU ONNX)** and **lipsync-2d** in the **Model Hub** tab, then click **Generate `.depth.png` (CPU)** once for real depth parallax.

### B. Live2D (Cubism Core 5/6)
1. Open **Setup → Display** and select **Live2D (Cubism)**.
2. **Import the Runtime (once):** Download the official **`CubismSdkForWeb-5-r.5.zip`** from [Live2D Cubism SDK for Web](https://www.live2d.com/en/sdk/download/web/) and click **Import Core JS/ZIP**.
   - OpenAmadeus safely extracts `Core/live2dcubismcore.min.js` into local `DATA_DIR` and verifies its **SHA-256** digest against the official allowlist (unlisted builds require explicit user confirmation and still execute inside the network-blocked sandbox iframe).
3. **Import a Compiled Model Pack (`.zip`):** Click **Import Model .ZIP** and select a compiled Live2D package containing `.model3.json` and `.moc3` (skip source archives like `*-Editable.zip`).
   - When a package contains multiple `.model3.json` variants (e.g. `Open`, `Classic`, `Buttoned`), switch variants in **Setup → Display** or from the compact pill next to the `CAMERA` control on the stage.

---

## 4. 3D VRM (WIP) — Clean BYOM Guide & Inspection Budgets

> [!NOTE]
> **Work in Progress (`v0.9.5`):** 3D VRM support remains labeled **(WIP)** while visual polish, shaders, and motion workflows continue to mature. You can import any compatible `.vrm` (0.0 or 1.0) locally and inspect its spec, ARKit-52 coverage, creator license, and geometry budget directly in **Setup → Display**.

### Recommended Runtime Budgets (Checked Automatically by Avatar Studio)
When you import or select a `.vrm` model, OpenAmadeus runs a local pure-Python GLB metadata inspector (16 MB JSON chunk cap, cached in `DATA_DIR/avatars/vrm/state.json`) and displays:
- **Spec Version:** `VRM 1.0` (`VRMC_vrm`) or `VRM 0.0` (`VRM`).
- **ARKit-52 Coverage:** `X/52` matched canonical Apple ARKit expressions (plus missing keys if partial).
- **Geometry & Physics Budget (`OK` / `WARN`):**
  - **Triangles:** target **25k–55k** (`WARN` above `55,000`).
  - **Materials:** target **4–8** (`WARN` above `8`).
  - **SpringBones:** target **60–120** joints (`WARN` above `120`).
- **Creator License Reader:** collapsible card showing title, author(s), license name/URL, commercial use, attribution, redistribution, and modification terms embedded in the `.vrm`.

### Track 1: VRoid Studio 1.0 → VRM 1.0 + ARKit-52 (`HANA_Tool` / Blender)
Best path for new custom avatars with clean topology and full **VRM 1.0 Perfect Sync**:

1. **Create & Export Base Model in VRoid Studio (1.x+):**
   - Keep hair/clothing SpringBone groups tidy (target `60–120` joints, `4–8` materials, `25k–55k` triangles) and avoid aggressive mesh decimation on the `Face` mesh.
   - Export as **VRM 1.0** (`.vrm`).
2. **Add the 52 ARKit Blendshapes:**
   - **Unity + UniVRM / `HANA_Tool`:** Import the VRM 1.0 into Unity with UniVRM, apply the 52 ARKit shapes using `HANA_Tool` (or the open-source preset [`hinzka/52blendshapes-for-VRoid-face`](https://github.com/hinzka/52blendshapes-for-VRoid-face)), and bind all 52 canonical keys (`jawOpen`, `mouthFunnel`, `mouthPucker`, `mouthSmileLeft/Right`, `browInnerUp`, `eyeBlinkLeft/Right`, etc.) under `VRMC_vrm.expressions.custom`.
   - **Blender (`VRM-Addon-for-Blender`):** Import the `.vrm`, attach/transfer the 52 ARKit shape keys onto the `Face` mesh, create matching VRM 1.0 Custom Expressions for every canonical ARKit key, and re-export as **VRM 1.0**.
3. **Import into OpenAmadeus:**
   - Go to **Setup → Display → 3D VRM (WIP) → Import .VRM** and verify `VRM 1.0`, `ARKit-52 (52/52)`, and `BUDGET OK` in the Active Avatar Inspection card.
   - Install **`callable-lipsync Tiny`** (~18 MB CPU/WASM) in the **Model Hub** tab and leave **Speech-to-Face Driver** on **Auto**.

### Track 2: VRM 0.0 (VRoid Beta) → Blender ARKit-52 Conversion & Calibration
Many older community VRoid Beta models ship as **VRM 0.0** with only 5 visemes (`A/I/U/E/O`) and prefixed face shape keys:

1. **Import VRM 0.0 in Blender (`VRM-Addon-for-Blender`):**
   - Select the `Face` mesh and inspect its shape key names. VRoid Beta exports commonly prefix shape keys with strings such as `Face.M_F00_000_00_` (e.g. `Face.M_F00_000_00_Fcl_ALL_Joy`).
2. **Normalize Prefixes & Generate ARKit-52 Shape Keys:**
   - Normalize or map the legacy prefixes cleanly before generating/transferring the 52 canonical ARKit shape keys (`eyeBlinkLeft`, `jawOpen`, `mouthSmileLeft`, `cheekSquintRight`, etc.) so there are no duplicate or unreferenced targets.
   - Keep `eyeBlinkLeft` / `eyeBlinkRight` cleanly separated from smile/squint shapes so blinking never distorts the mouth.
3. **Create & Bind `BlendShapeClips` (VRM 0.0 `blendShapeMaster`):**
   - In the VRM 0.0 panel inside Blender, create one **BlendShapeClip** per canonical ARKit-52 key (exact case-insensitive name match, e.g. `jawOpen`, `mouthFunnel`, `browOuterUpLeft`) binding each clip to its corresponding `Face` mesh shape key.
   - Note: OpenAmadeus's runtime (`@pixiv/three-vrm`) and GLB inspector read registered `BlendShapeClips` (`blendShapeGroups`), not raw unbound mesh morph targets.
4. **Weight Calibration & Runtime Safety Caps:**
   - Test extreme weights (`1.0`) in Blender on `jawOpen`, `mouthStretch*`, `mouthFrown*`, `mouthRollUpper`, `cheekPuff`, and `noseSneer*` — procedurally generated shapes often overshoot when driven at full `1.0`. Scale down overly aggressive shape key vertices in Blender to ~`0.65–0.85` effective travel.
   - OpenAmadeus's **`FacialArbitrator`** also enforces per-channel ARKit safety caps, emotional soft ducking (`1 - 0.65 * speech_activity`), and hard eyelid/mandible ceilings (`≤ 1.00`) at runtime so converted models stay stable during combined emotion + speech peaks.
5. **Re-Export & Verify:**
   - Export as `.vrm`, import in **Setup → Display**, and confirm the Active Avatar Inspection card reports `ARKit-52 (52/52)` (or check the **Missing keys** readout if any clip was missed).

### Track 3: Offline MMD `.pmx` → VRM 1.0 Conversion
If you own or have permission to use an MMD `.pmx` model locally (always check and respect the original model/part creator's license terms and never redistribute converted binaries):

1. Install **Blender** with **`mmd_tools`** (or Cats Blender Plugin) and **`VRM-Addon-for-Blender`** — 100% offline.
2. Import the `.pmx` mesh, clean up bone hierarchy and map bones to the **VRM 1.0 Humanoid** rig (verifying T-pose rest alignment, hips/spine/chest/shoulders/arms/fingers).
3. Convert materials to **MToon 1.0** (combining texture atlases where possible to stay within **4–8 materials** and **25k–55k triangles**) and rebuild hair/coat physics as **VRM 1.0 SpringBones** (`60–120` joints).
4. Map MMD facial morphs (`あ/い/う/え/お`, blink, brow, smile, etc.) into VRM 1.0 `expressions` (and optionally ARKit-52 custom expressions), fill in the **creator license & attribution** fields in VRM Meta, and export as **VRM 1.0**.

---

## 5. Clean `.vrma` Motion Sources & State Machine Slots

OpenAmadeus drives 3D VRM bodies in **0 GB VRAM** using the **`VrmaStateMachine`** (`0.45 s` crossfade) layered cleanly under additive ALMA breathing, gaze/VOR/blinking, `FacialArbitrator`, and 60 Hz SpringBones.

### Assigning Slots in Avatar Studio
1. Import `.vrma` clips via **Setup → Display → Import .VRMA**.
2. Choose between:
   - **`AUTO .VRMA (STATES)`:** automatically routes and crossfades clips across conversation states (`idle` pool rotation, `listening`, `thinking`, `speaking`, `happy`, `tsundere`, `crossed_arms`).
   - **`PROCEDURAL 6 LAYERS`:** disables automatic `.vrma` routing and uses the built-in 6-layer procedural motion engine.
   - **Manual Pin:** click any clip name to pin/preview it directly (with `LOOP` / `1X HOLD` and replay controls on stage).
3. Use the per-clip **Slot** dropdown (`Auto | Idle | Listening | Thinking | Speaking | Happy | Tsundere | Crossed Arms`) to tag each clip explicitly (persisted in `DATA_DIR/avatars/vrm/state.json`). In `Auto`, OpenAmadeus infers the slot from the filename and ignores pure one-shot emotes (wave/peace/spin) so they never hijack the idle loop. Any state with zero assigned clips falls back smoothly to `idle` or **Procedural 6 Layers**.

### Clean Sources for `.vrma` Clips (No Protected Assets)
- **VRoid Official 7-Pack (`.vrma`):** Official VRoid Animation Pack clips (idle, greeting, pose loops) ready to import directly as `.vrma`.
- **Quaternius (CC0 Public Domain):** Free CC0 humanoid animation packs (idle/gesture/standing loops) that can be retargeted to a VRM humanoid armature and exported to `.vrma` offline in Blender (`VRM-Addon-for-Blender`).
- **Offline Mixamo Retarget (`.fbx` → `.vrma`):** Download Mixamo humanoid clips (e.g. subtle standing idles, weight shifts, listening nods, talking gestures) and convert locally/offline to `.vrma` using MIT-licensed **`fbx2vrma-converter`** or Blender (`VRM-Addon-for-Blender`), keeping root motion centered in place.

---

## 6. Experimental Section: `OpenANI-1` (Off by Default)

OpenAmadeus `v0.9.5` includes an **optional, isolated, experimental** neural motion path backed by **`OpenANI-1` (`Apache-2.0`)**:

- **Off by Default:** The standard `v0.9.5` 3D engine is **`.vrma` State Machine + Procedural 6 Layers (0 GB VRAM)**. `OpenANI-1` is disabled by default (`openAniMode = "off"`) and lives inside a collapsed **Experimental** section in **Setup → Display** (and **Setup → Cortex**).
- **Isolated Runtime & Safe Weights:** Installed on demand via the **Model Hub** tab into `DATA_DIR/venvs/openani` using `.safetensors` weights only (zero `pickle`, zero PyTorch in the base desktop sidecar).
- **Dynamic VRAM Policy:** When explicitly enabled (`Auto` or `CPU`), `vram_profile` checks real local GPU headroom (counting remote Colab LLM/TTS as `0 MB` local VRAM and respecting Game Mode `E1-D` / CPU-only `E0`), automatically selecting GPU (`~154 MB`) or CPU fallback without triggering Windows Shared GPU Memory spill.

---

## 7. Compliance & Zero-Bundled-Assets Policy

- **License:** OpenAmadeus is licensed under **AGPL-3.0-or-later**. See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for all runtime and Model Hub SPDX attributions (including `OpenANI-1` under `Apache-2.0`).
- **BYOM Isolation:** No copyrighted *Steins;Gate* sprites, audio, 3D/Live2D models, or proprietary Live2D Cubism SDK binaries (`live2dcubismcore.min.js` / `CubismWebFramework`) are included in this repository, its test fixtures, or its releases. All user-imported assets remain strictly local under `DATA_DIR`, and creators' embedded license terms must always be respected.
