import * as THREE from 'three';
import type { MToonMaterial, VRM } from '@pixiv/three-vrm';
import {
  isFaceMaterialName,
  isTeethMaterialName,
  resolveHukeOutlineWidth,
  type HukeUniformState,
} from './vrmHukeConfig.ts';

export interface HukeShaderController {
  update(state: HukeUniformState, timeSec: number, cameraDistance: number): void;
  dispose(): void;
}

interface HukeSharedUniforms {
  uHukeEnabled: { value: number };
  uHukeTime: { value: number };
  uHukeGrain: { value: number };
  uHukeDesaturate: { value: number };
  uHukeRimAmber: { value: THREE.Vector3 };
  uHukeRimCyan: { value: THREE.Vector3 };
  uHukeRimStrength: { value: number };
  uHukeHoloEnabled: { value: number };
  uHukeGlitch: { value: number };
}

interface TrackedOutlineMaterial {
  mat: MToonMaterial;
  origWidthMode: MToonMaterial['outlineWidthMode'];
  origWidthFactor: number;
  origColorHex: number;
  origLightingMix: number;
}

interface TrackedBodyMaterial {
  mat: MToonMaterial;
  origShadeColor: THREE.Color;
}

const HUKE_UNIFORMS_GLSL = /* glsl */ `
uniform float uHukeEnabled;
uniform float uHukeTime;
uniform float uHukeGrain;
uniform float uHukeFaceMask;
uniform float uHukeDesaturate;
uniform vec3 uHukeRimAmber;
uniform vec3 uHukeRimCyan;
uniform float uHukeRimStrength;
uniform float uHukeHoloEnabled;
uniform float uHukeGlitch;

float amadeusHukeHash(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
`;

const HUKE_FRAGMENT_PATCH = /* glsl */ `
  #if !defined( OUTLINE )
  if (uHukeEnabled > 0.5) {
    float hukeLuma = dot(col, vec3(0.299, 0.587, 0.114));
    // Subtle Steins;Gate desaturated palette shift
    col = mix(col, vec3(hukeLuma), uHukeDesaturate);

    // Paper/concrete micro-grain concentrated in shadow troughs, attenuated on face materials
    float shadowMask = pow(clamp(1.0 - hukeLuma, 0.0, 1.0), 1.55);
    vec2 grainCell = floor(gl_FragCoord.xy * 0.75);
    float grainNoise = amadeusHukeHash(grainCell) - 0.5;
    col += grainNoise * uHukeGrain * uHukeFaceMask * shadowMask;

    // Dual Amber / Cyan Fresnel rim light
    float hukeFresnel = pow(clamp(1.0 - max(dot(viewDir, normal), 0.0), 0.0, 1.0), 3.0);
    float rimSide = clamp(normal.x * 0.5 + 0.5, 0.0, 1.0);
    vec3 dualRim = mix(uHukeRimCyan, uHukeRimAmber, rimSide);
    col += dualRim * hukeFresnel * uHukeRimStrength * mix(0.65, 1.0, uHukeFaceMask);

    // Holographic micro-glitch strictly when persona is amadeus_kurisu
    if (uHukeHoloEnabled > 0.5) {
      float scan = sin(gl_FragCoord.y * 1.45 + uHukeTime * 2.4) * 0.5 + 0.5;
      col += mix(uHukeRimAmber, uHukeRimCyan, 0.45) * (scan * 0.022 * (0.35 + uHukeGlitch));
      if (uHukeGlitch > 0.08) {
        float band = floor(gl_FragCoord.y * 0.14 + uHukeTime * 16.0);
        float bandHash = amadeusHukeHash(vec2(band, floor(uHukeTime * 24.0)));
        if (bandHash > 0.92 - uHukeGlitch * 0.18) {
          vec3 holoTint = mix(uHukeRimCyan, uHukeRimAmber, step(0.5, fract(bandHash * 17.3)));
          col = mix(col, holoTint, clamp(uHukeGlitch * 0.28, 0.0, 0.32));
        }
      }
    }
  }
  #endif
  gl_FragColor = vec4( col, diffuseColor.a );
`;

function isMToonMaterial(mat: THREE.Material): mat is MToonMaterial {
  return Boolean((mat as unknown as { isMToonMaterial?: boolean }).isMToonMaterial);
}

/**
 * Applies the Huke NPR style controller onto a VRM's MToonMaterials AFTER `VRMUtils` optimizations:
 * - Guard #1839: preserves `outlineWidthMode === 'none'` on materials that originally have no outline
 * - Teeth guard: always disables inverted-hull outlines on teeth materials
 * - Live `uHukeEnabled` toggle (zero model reload / zero shader recompile) restoring stock MToon
 *   shade & outline parameters when neutral mode is active
 * - Thin distance-compensated inverted-hull outlines, shadow grain (attenuated on face),
 *   desaturated grading, amber/cyan dual rim, and holographic micro-glitch strictly on `amadeus_kurisu`.
 */
export function applyHukeShaderToVrm(
  vrm: VRM,
  initialState: HukeUniformState,
  initialCameraDistance: number,
): HukeShaderController {
  const shared: HukeSharedUniforms = {
    uHukeEnabled: { value: initialState.enabled ? 1 : 0 },
    uHukeTime: { value: 0 },
    uHukeGrain: { value: initialState.grainStrength },
    uHukeDesaturate: { value: initialState.desaturate },
    uHukeRimAmber: { value: new THREE.Vector3(...initialState.rimAmberRgb) },
    uHukeRimCyan: { value: new THREE.Vector3(...initialState.rimCyanRgb) },
    uHukeRimStrength: { value: initialState.rimStrength },
    uHukeHoloEnabled: { value: initialState.hologramEnabled },
    uHukeGlitch: { value: initialState.glitchIntensity },
  };

  const outlineMaterials: TrackedOutlineMaterial[] = [];
  const bodyMaterials: TrackedBodyMaterial[] = [];
  const patchedMaterials = new Set<THREE.Material>();

  const applyOutlineMode = (enabled: boolean, state: HukeUniformState, cameraDistance: number) => {
    const hukeWidth = resolveHukeOutlineWidth(cameraDistance);
    for (let i = 0; i < outlineMaterials.length; i++) {
      const entry = outlineMaterials[i];
      if (enabled) {
        entry.mat.outlineWidthMode = 'worldCoordinates';
        entry.mat.outlineWidthFactor = hukeWidth;
        entry.mat.outlineColorFactor.setHex(state.outlineColorHex);
        entry.mat.outlineLightingMixFactor = 0.35;
      } else {
        entry.mat.outlineWidthMode = entry.origWidthMode;
        entry.mat.outlineWidthFactor = entry.origWidthFactor;
        entry.mat.outlineColorFactor.setHex(entry.origColorHex);
        entry.mat.outlineLightingMixFactor = entry.origLightingMix;
      }
    }
  };

  const applyShadeMode = (enabled: boolean) => {
    for (let i = 0; i < bodyMaterials.length; i++) {
      const entry = bodyMaterials[i];
      if (!entry.mat.shadeColorFactor) continue;
      entry.mat.shadeColorFactor.copy(entry.origShadeColor);
      if (enabled) {
        entry.mat.shadeColorFactor.multiplyScalar(0.92);
      }
    }
  };

  vrm.scene.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const list = Array.isArray(mesh.material) ? mesh.material : [mesh.material];

    for (let i = 0; i < list.length; i++) {
      const mat = list[i];
      if (!mat || patchedMaterials.has(mat)) continue;
      patchedMaterials.add(mat);

      if (!isMToonMaterial(mat)) continue;

      if (mat.isOutline) {
        // Always disable outlines on teeth materials to prevent dark oral artifacts
        if (isTeethMaterialName(mat.name) || isTeethMaterialName(mesh.name)) {
          mat.outlineWidthMode = 'none';
          mat.outlineWidthFactor = 0;
          mat.needsUpdate = true;
          continue;
        }
        // Guard #1839: never force worldCoordinates onto materials authored without outlines
        if (mat.outlineWidthMode === 'none') {
          continue;
        }
        outlineMaterials.push({
          mat,
          origWidthMode: mat.outlineWidthMode,
          origWidthFactor: mat.outlineWidthFactor,
          origColorHex: mat.outlineColorFactor ? mat.outlineColorFactor.getHex() : 0x000000,
          origLightingMix: mat.outlineLightingMixFactor ?? 1.0,
        });
        mat.needsUpdate = true;
        continue;
      }

      const isFace = isFaceMaterialName(mat.name) || isFaceMaterialName(mesh.name);
      const faceMaskValue = isFace ? initialState.faceGrainAttenuation : 1.0;

      if (!isFace && mat.shadeColorFactor) {
        bodyMaterials.push({
          mat,
          origShadeColor: mat.shadeColorFactor.clone(),
        });
      }

      const prevCacheKey = mat.customProgramCacheKey?.bind(mat);
      mat.customProgramCacheKey = () => {
        const base = prevCacheKey ? prevCacheKey() : 'mtoon';
        return `${base}:amadeus_huke_${isFace ? 'face' : 'body'}_v2`;
      };

      const prevOnBeforeCompile = mat.onBeforeCompile?.bind(mat);
      mat.onBeforeCompile = (shader, renderer) => {
        if (prevOnBeforeCompile) {
          prevOnBeforeCompile(shader, renderer);
        }
        shader.uniforms.uHukeEnabled = shared.uHukeEnabled;
        shader.uniforms.uHukeTime = shared.uHukeTime;
        shader.uniforms.uHukeGrain = shared.uHukeGrain;
        shader.uniforms.uHukeFaceMask = { value: faceMaskValue };
        shader.uniforms.uHukeDesaturate = shared.uHukeDesaturate;
        shader.uniforms.uHukeRimAmber = shared.uHukeRimAmber;
        shader.uniforms.uHukeRimCyan = shared.uHukeRimCyan;
        shader.uniforms.uHukeRimStrength = shared.uHukeRimStrength;
        shader.uniforms.uHukeHoloEnabled = shared.uHukeHoloEnabled;
        shader.uniforms.uHukeGlitch = shared.uHukeGlitch;

        if (!shader.fragmentShader.includes('uHukeEnabled')) {
          shader.fragmentShader = shader.fragmentShader.replace(
            'void main() {',
            `${HUKE_UNIFORMS_GLSL}\nvoid main() {`,
          );
          shader.fragmentShader = shader.fragmentShader.replace(
            'gl_FragColor = vec4( col, diffuseColor.a );',
            HUKE_FRAGMENT_PATCH,
          );
        }
      };
      mat.needsUpdate = true;
    }
  });

  let lastEnabled = initialState.enabled;
  applyOutlineMode(initialState.enabled, initialState, initialCameraDistance);
  applyShadeMode(initialState.enabled);

  return {
    update(state: HukeUniformState, timeSec: number, cameraDistance: number) {
      shared.uHukeEnabled.value = state.enabled ? 1 : 0;
      shared.uHukeTime.value = timeSec;
      shared.uHukeGrain.value = state.grainStrength;
      shared.uHukeDesaturate.value = state.desaturate;
      shared.uHukeRimAmber.value.set(
        state.rimAmberRgb[0],
        state.rimAmberRgb[1],
        state.rimAmberRgb[2],
      );
      shared.uHukeRimCyan.value.set(
        state.rimCyanRgb[0],
        state.rimCyanRgb[1],
        state.rimCyanRgb[2],
      );
      shared.uHukeRimStrength.value = state.rimStrength;
      shared.uHukeHoloEnabled.value = state.hologramEnabled;
      shared.uHukeGlitch.value = state.glitchIntensity;

      if (state.enabled !== lastEnabled) {
        lastEnabled = state.enabled;
        applyShadeMode(state.enabled);
        applyOutlineMode(state.enabled, state, cameraDistance);
      } else if (state.enabled) {
        const nextOutline = resolveHukeOutlineWidth(cameraDistance);
        for (let i = 0; i < outlineMaterials.length; i++) {
          outlineMaterials[i].mat.outlineWidthFactor = nextOutline;
        }
      }
    },
    dispose() {
      outlineMaterials.length = 0;
      bodyMaterials.length = 0;
      patchedMaterials.clear();
    },
  };
}
