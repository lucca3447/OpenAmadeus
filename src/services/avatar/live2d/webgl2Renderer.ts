import type { CameraFraming } from '../../../types/amadeus';
import { mapHitAreaNameToTouchZone, SILHOUETTE_REGION_NAME } from './hitZones.ts';
import type { Live2DCoreModel, Live2DHitRegion } from './types.ts';

// Cubism Core drawable constantFlags bitmasks
const FLAG_BLEND_ADDITIVE = 1 << 0;
const FLAG_BLEND_MULTIPLICATIVE = 1 << 1;
const FLAG_IS_DOUBLE_SIDED = 1 << 2;
const FLAG_IS_INVERTED_MASK = 1 << 3;

// Cubism Core drawable dynamicFlags bitmasks
const DYN_IS_VISIBLE = 1 << 0;

const VERT_SRC = `#version 300 es
precision highp float;
in vec2 a_pos;
in vec2 a_uv;
uniform vec2 u_scale;
uniform vec2 u_offset;
out vec2 v_uv;
out vec2 v_clipUv;
void main() {
  vec2 ndc = a_pos * u_scale + u_offset;
  gl_Position = vec4(ndc, 0.0, 1.0);
  // Explicit UV Y-flip: UNPACK_FLIP_Y_WEBGL is ignored for ImageBitmap in WebGL2
  v_uv = vec2(a_uv.x, 1.0 - a_uv.y);
  v_clipUv = ndc * 0.5 + 0.5;
}
`;

const FRAG_MAIN_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
in vec2 v_clipUv;
uniform sampler2D u_tex;
uniform sampler2D u_maskTex;
uniform float u_opacity;
uniform int u_useMask;
uniform int u_invertMask;
uniform vec4 u_multiplyColor;
uniform vec4 u_screenColor;
out vec4 outColor;
void main() {
  vec4 tex = texture(u_tex, v_uv);
  // Textures are uploaded straight-alpha (premultiplyAlpha: 'none'), so multiply/screen color math is exact
  vec3 col = tex.rgb * u_multiplyColor.rgb;
  col = (col + u_screenColor.rgb) - (col * u_screenColor.rgb);
  float alpha = tex.a * u_opacity * u_multiplyColor.a;

  if (u_useMask != 0) {
    float maskVal = texture(u_maskTex, v_clipUv).a;
    if (u_invertMask != 0) {
      maskVal = 1.0 - maskVal;
    }
    alpha *= maskVal;
  }

  // Output premultiplied alpha so Normal/Additive/Multiplicative blending has zero dark halos
  outColor = vec4(col * alpha, alpha);
}
`;

const FRAG_MASK_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_opacity;
out vec4 outColor;
void main() {
  float a = texture(u_tex, v_uv).a * u_opacity;
  outColor = vec4(a, a, a, a);
}
`;

export interface HitAreaBinding {
  name: string;
  drawableIndex: number;
}

/**
 * Resolves drawable render orders across both Cubism Core 4.x/5.0-5.2 (`model.drawables.renderOrders`)
 * and Cubism Core 5-r.5 / 6.0.1 (`model.getRenderOrders()` / `model.renderOrders`), with fallback to `drawOrders`.
 */
export function resolveModelRenderOrders(model: Live2DCoreModel): Int32Array | null {
  const count = model.drawables?.count ?? 0;
  if (count <= 0) return null;
  if (model.drawables.renderOrders && model.drawables.renderOrders.length >= count) {
    return model.drawables.renderOrders;
  }
  const topLevel =
    typeof model.getRenderOrders === 'function' ? model.getRenderOrders() : model.renderOrders;
  if (topLevel && topLevel.length >= count) {
    return topLevel;
  }
  if (model.drawables.drawOrders && model.drawables.drawOrders.length >= count) {
    return model.drawables.drawOrders;
  }
  return null;
}

/**
 * Computes proportional texture dimensions bounded by `gl.MAX_TEXTURE_SIZE`.
 * Leaves 8K (8192x8192) atlases untouched on GPUs that support them.
 */
export function computeSafeTextureDimensions(
  width: number,
  height: number,
  maxTextureSize: number,
): { width: number; height: number; scaled: boolean } {
  if (maxTextureSize <= 0 || (width <= maxTextureSize && height <= maxTextureSize)) {
    return { width, height, scaled: false };
  }
  const scale = Math.min(maxTextureSize / Math.max(1, width), maxTextureSize / Math.max(1, height));
  return {
    width: Math.max(1, Math.floor(width * scale)),
    height: Math.max(1, Math.floor(height * scale)),
    scaled: true,
  };
}

function prepareTextureUploadSource(
  bitmap: ImageBitmap,
  maxTextureSize: number,
): { source: TexImageSource; cleanup?: () => void } {
  const target = computeSafeTextureDimensions(bitmap.width, bitmap.height, maxTextureSize);
  if (!target.scaled) {
    return { source: bitmap };
  }

  if (typeof OffscreenCanvas !== 'undefined') {
    const canvas = new OffscreenCanvas(target.width, target.height);
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bitmap, 0, 0, target.width, target.height);
      return {
        source: canvas,
        cleanup: () => {
          canvas.width = 0;
          canvas.height = 0;
        },
      };
    }
  }

  if (typeof document !== 'undefined') {
    const canvas = document.createElement('canvas');
    canvas.width = target.width;
    canvas.height = target.height;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(bitmap, 0, 0, target.width, target.height);
      return {
        source: canvas,
        cleanup: () => {
          canvas.width = 0;
          canvas.height = 0;
        },
      };
    }
  }

  return { source: bitmap };
}

/** Sorts drawable indices ascending back-to-front using resolved renderOrders (no-op if unavailable). */
export function sortDrawableIndicesByRenderOrder(
  order: number[],
  renderOrders: Int32Array | null,
): number[] {
  if (!renderOrders) return order;
  order.sort((a, b) => renderOrders[a] - renderOrders[b]);
  return order;
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const sh = gl.createShader(type);
  if (!sh) throw new Error('Failed to allocate WebGL2 shader.');
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(sh) || 'unknown shader error';
    gl.deleteShader(sh);
    throw new Error(`WebGL2 shader compile error: ${log}`);
  }
  return sh;
}

function createProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error('Failed to allocate WebGL2 program.');
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog) || 'unknown link error';
    gl.deleteProgram(prog);
    throw new Error(`WebGL2 program link error: ${log}`);
  }
  return prog;
}

/**
 * Clean-room WebGL2 Live2D Cubism 4/5 renderer (AGPL-3.0-or-later, 0 external deps).
 * Supports soft-alpha offscreen clipping masks, inverted masks, multiply/screen colors,
 * Normal/Additive/Multiplicative premultiplied blending, transparent canvas, and CPU hit-box projection.
 */
export class CleanRoomLive2DWebGL2Renderer {
  private readonly gl: WebGL2RenderingContext;
  private readonly mainProg: WebGLProgram;
  private readonly maskProg: WebGLProgram;
  private readonly vao: WebGLVertexArrayObject;
  private readonly posBuf: WebGLBuffer;
  private readonly uvBuf: WebGLBuffer;
  private readonly idxBuf: WebGLBuffer;
  private readonly textures: WebGLTexture[] = [];

  private maskFbo: WebGLFramebuffer | null = null;
  private maskTex: WebGLTexture | null = null;
  private maskSize = 0;

  private readonly mainLoc: {
    aPos: number;
    aUv: number;
    uScale: WebGLUniformLocation | null;
    uOffset: WebGLUniformLocation | null;
    uTex: WebGLUniformLocation | null;
    uMaskTex: WebGLUniformLocation | null;
    uOpacity: WebGLUniformLocation | null;
    uUseMask: WebGLUniformLocation | null;
    uInvertMask: WebGLUniformLocation | null;
    uMultiplyColor: WebGLUniformLocation | null;
    uScreenColor: WebGLUniformLocation | null;
  };

  private readonly maskLoc: {
    aPos: number;
    aUv: number;
    uScale: WebGLUniformLocation | null;
    uOffset: WebGLUniformLocation | null;
    uTex: WebGLUniformLocation | null;
    uOpacity: WebGLUniformLocation | null;
  };

  private sortedOrder: number[] = [];
  private currentScaleX = 1;
  private currentScaleY = 1;
  private currentOffsetX = 0;
  private currentOffsetY = 0;
  private modelHeight = 2;

  constructor(canvas: HTMLCanvasElement, bitmaps: readonly ImageBitmap[], model: Live2DCoreModel) {
    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      depth: false,
      stencil: false,
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      throw new Error('WebGL2 context unavailable for Live2D renderer.');
    }
    this.gl = gl;
    this.mainProg = createProgram(gl, VERT_SRC, FRAG_MAIN_SRC);
    this.maskProg = createProgram(gl, VERT_SRC, FRAG_MASK_SRC);

    this.mainLoc = {
      aPos: gl.getAttribLocation(this.mainProg, 'a_pos'),
      aUv: gl.getAttribLocation(this.mainProg, 'a_uv'),
      uScale: gl.getUniformLocation(this.mainProg, 'u_scale'),
      uOffset: gl.getUniformLocation(this.mainProg, 'u_offset'),
      uTex: gl.getUniformLocation(this.mainProg, 'u_tex'),
      uMaskTex: gl.getUniformLocation(this.mainProg, 'u_maskTex'),
      uOpacity: gl.getUniformLocation(this.mainProg, 'u_opacity'),
      uUseMask: gl.getUniformLocation(this.mainProg, 'u_useMask'),
      uInvertMask: gl.getUniformLocation(this.mainProg, 'u_invertMask'),
      uMultiplyColor: gl.getUniformLocation(this.mainProg, 'u_multiplyColor'),
      uScreenColor: gl.getUniformLocation(this.mainProg, 'u_screenColor'),
    };

    this.maskLoc = {
      aPos: gl.getAttribLocation(this.maskProg, 'a_pos'),
      aUv: gl.getAttribLocation(this.maskProg, 'a_uv'),
      uScale: gl.getUniformLocation(this.maskProg, 'u_scale'),
      uOffset: gl.getUniformLocation(this.maskProg, 'u_offset'),
      uTex: gl.getUniformLocation(this.maskProg, 'u_tex'),
      uOpacity: gl.getUniformLocation(this.maskProg, 'u_opacity'),
    };

    const vao = gl.createVertexArray();
    const posBuf = gl.createBuffer();
    const uvBuf = gl.createBuffer();
    const idxBuf = gl.createBuffer();
    if (!vao || !posBuf || !uvBuf || !idxBuf) {
      throw new Error('Failed to allocate WebGL2 buffers.');
    }
    this.vao = vao;
    this.posBuf = posBuf;
    this.uvBuf = uvBuf;
    this.idxBuf = idxBuf;

    // Upload textures straight-alpha (shader applies multiply/screen color then premultiplies).
    // Downscale via OffscreenCanvas ONLY when an atlas (e.g. 8192x8192) exceeds GPU MAX_TEXTURE_SIZE.
    const maxTextureSize = Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 4096;
    for (let i = 0; i < bitmaps.length; i++) {
      const tex = gl.createTexture();
      if (!tex) throw new Error('Failed to create WebGL2 texture.');
      const prepared = prepareTextureUploadSource(bitmaps[i], maxTextureSize);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, prepared.source);
      prepared.cleanup?.();
      gl.generateMipmap(gl.TEXTURE_2D);
      this.textures.push(tex);
    }
    gl.bindTexture(gl.TEXTURE_2D, null);

    // Derive logical model dimensions in Cubism units
    const info = model.canvasinfo;
    const ppu = info && info.PixelsPerUnit > 0 ? info.PixelsPerUnit : 1000;
    this.modelHeight = info && info.CanvasHeight > 0 ? info.CanvasHeight / ppu : 2;

    this.sortedOrder = new Array<number>(model.drawables.count);
    for (let i = 0; i < model.drawables.count; i++) {
      this.sortedOrder[i] = i;
    }

    this.ensureMaskFbo(512);
  }

  private ensureMaskFbo(targetSize: number): void {
    const clamped = Math.min(1024, Math.max(256, targetSize));
    if (this.maskFbo && this.maskTex && Math.abs(clamped - this.maskSize) < 64) {
      return;
    }
    const gl = this.gl;
    if (this.maskTex) gl.deleteTexture(this.maskTex);
    if (this.maskFbo) gl.deleteFramebuffer(this.maskFbo);

    const tex = gl.createTexture();
    const fbo = gl.createFramebuffer();
    if (!tex || !fbo) return;

    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, clamped, clamped, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, null);

    this.maskTex = tex;
    this.maskFbo = fbo;
    this.maskSize = clamped;
  }

  private computeProjection(framing: CameraFraming, isFloating: boolean): void {
    const gl = this.gl;
    const w = Math.max(1, gl.drawingBufferWidth);
    const h = Math.max(1, gl.drawingBufferHeight);
    const aspect = w / h;

    // Fit full model height into NDC [-1, 1] (height = 2 NDC units)
    const baseScaleY = 1.92 / Math.max(0.5, this.modelHeight);
    let zoom = 1.0;
    let yBias = 0.0;

    if (framing === 'closeup') {
      zoom = isFloating ? 1.65 : 1.75;
      yBias = -0.52 * zoom;
    } else if (framing === 'medium') {
      zoom = isFloating ? 1.25 : 1.32;
      yBias = -0.24 * zoom;
    } else {
      // 'full'
      zoom = isFloating ? 0.96 : 0.98;
      yBias = 0.0;
    }

    const scaleY = baseScaleY * zoom;
    const scaleX = scaleY / aspect;

    this.currentScaleX = scaleX;
    this.currentScaleY = scaleY;
    this.currentOffsetX = 0;
    this.currentOffsetY = yBias;
  }

  private bindDrawableGeometry(
    model: Live2DCoreModel,
    drawableIdx: number,
    aPos: number,
    aUv: number,
  ): number {
    const gl = this.gl;
    const d = model.drawables;
    const positions = d.vertexPositions[drawableIdx];
    const uvs = d.vertexUvs[drawableIdx];
    const indices = d.indices[drawableIdx];
    const indexCount = d.indexCounts[drawableIdx];
    if (!positions || !uvs || !indices || indexCount <= 0) return 0;

    gl.bindVertexArray(this.vao);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
    if (aPos >= 0) {
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, this.uvBuf);
    gl.bufferData(gl.ARRAY_BUFFER, uvs, gl.DYNAMIC_DRAW);
    if (aUv >= 0) {
      gl.enableVertexAttribArray(aUv);
      gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 0, 0);
    }

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.DYNAMIC_DRAW);

    return indexCount;
  }

  private renderMaskSet(model: Live2DCoreModel, maskIndices: Int32Array, maskCount: number): void {
    const gl = this.gl;
    if (!this.maskFbo || !this.maskTex) return;

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.maskFbo);
    gl.viewport(0, 0, this.maskSize, this.maskSize);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    gl.useProgram(this.maskProg);
    gl.uniform2f(this.maskLoc.uScale, this.currentScaleX, this.currentScaleY);
    gl.uniform2f(this.maskLoc.uOffset, this.currentOffsetX, this.currentOffsetY);
    gl.uniform1i(this.maskLoc.uTex, 0);

    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const d = model.drawables;
    for (let m = 0; m < maskCount; m++) {
      const mIdx = maskIndices[m];
      if (mIdx < 0 || mIdx >= d.count) continue;
      const texIdx = d.textureIndices[mIdx];
      const tex = this.textures[texIdx];
      if (!tex) continue;
      const count = this.bindDrawableGeometry(model, mIdx, this.maskLoc.aPos, this.maskLoc.aUv);
      if (count <= 0) continue;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.uniform1f(this.maskLoc.uOpacity, 1.0);
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_SHORT, 0);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight);
  }

  render(model: Live2DCoreModel, framing: CameraFraming, isFloating: boolean): void {
    const gl = this.gl;
    const width = gl.drawingBufferWidth;
    const height = gl.drawingBufferHeight;
    if (width <= 0 || height <= 0) return;

    this.ensureMaskFbo(Math.min(width, height));
    this.computeProjection(framing, isFloating);

    const d = model.drawables;
    const renderOrders = resolveModelRenderOrders(model);
    sortDrawableIndicesByRenderOrder(this.sortedOrder, renderOrders);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);

    let lastMaskSig = '';

    for (let i = 0; i < this.sortedOrder.length; i++) {
      const idx = this.sortedOrder[i];
      if ((d.dynamicFlags[idx] & DYN_IS_VISIBLE) === 0) continue;
      const opacity = d.opacities[idx];
      if (opacity <= 0.001) continue;

      const texIdx = d.textureIndices[idx];
      const tex = this.textures[texIdx];
      if (!tex) continue;

      const maskCount = d.maskCounts[idx];
      const maskList = maskCount > 0 ? d.masks?.[idx] : undefined;
      const useMask = Boolean(maskList) && maskCount > 0 && this.maskFbo !== null && this.maskTex !== null;
      if (useMask && maskList) {
        let sig = '';
        for (let m = 0; m < maskCount; m++) {
          sig += `${maskList[m]},`;
        }
        if (sig !== lastMaskSig) {
          this.renderMaskSet(model, maskList, maskCount);
          lastMaskSig = sig;
        }
      }

      gl.useProgram(this.mainProg);
      gl.uniform2f(this.mainLoc.uScale, this.currentScaleX, this.currentScaleY);
      gl.uniform2f(this.mainLoc.uOffset, this.currentOffsetX, this.currentOffsetY);
      gl.uniform1f(this.mainLoc.uOpacity, opacity);
      gl.uniform1i(this.mainLoc.uTex, 0);
      gl.uniform1i(this.mainLoc.uMaskTex, 1);
      gl.uniform1i(this.mainLoc.uUseMask, useMask ? 1 : 0);

      const cFlags = d.constantFlags[idx];
      gl.uniform1i(this.mainLoc.uInvertMask, (cFlags & FLAG_IS_INVERTED_MASK) !== 0 ? 1 : 0);

      if (d.multiplyColors && d.multiplyColors.length >= (idx + 1) * 4) {
        const base = idx * 4;
        gl.uniform4f(
          this.mainLoc.uMultiplyColor,
          d.multiplyColors[base],
          d.multiplyColors[base + 1],
          d.multiplyColors[base + 2],
          d.multiplyColors[base + 3],
        );
      } else {
        gl.uniform4f(this.mainLoc.uMultiplyColor, 1, 1, 1, 1);
      }

      if (d.screenColors && d.screenColors.length >= (idx + 1) * 4) {
        const base = idx * 4;
        gl.uniform4f(
          this.mainLoc.uScreenColor,
          d.screenColors[base],
          d.screenColors[base + 1],
          d.screenColors[base + 2],
          d.screenColors[base + 3],
        );
      } else {
        gl.uniform4f(this.mainLoc.uScreenColor, 0, 0, 0, 1);
      }

      // Double-sided vs back-face culling
      if ((cFlags & FLAG_IS_DOUBLE_SIDED) !== 0) {
        gl.disable(gl.CULL_FACE);
      } else {
        gl.enable(gl.CULL_FACE);
        gl.cullFace(gl.BACK);
      }

      // Premultiplied alpha blend equations (zero dark halos on transparent Floating Companion)
      if ((cFlags & FLAG_BLEND_ADDITIVE) !== 0) {
        gl.blendFuncSeparate(gl.ONE, gl.ONE, gl.ZERO, gl.ONE);
      } else if ((cFlags & FLAG_BLEND_MULTIPLICATIVE) !== 0) {
        gl.blendFuncSeparate(gl.DST_COLOR, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
      } else {
        gl.blendFuncSeparate(gl.ONE, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      }

      const indexCount = this.bindDrawableGeometry(model, idx, this.mainLoc.aPos, this.mainLoc.aUv);
      if (indexCount <= 0) continue;

      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      if (useMask && this.maskTex) {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
      }

      gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_SHORT, 0);
    }

    gl.bindVertexArray(null);
  }

  /**
   * Computes normalized `[0, 1] x [0, 1]` (top-left origin) bounding boxes on CPU from deformed
   * ArtMesh vertexPositions for `.model3.json` HitAreas and the overall model silhouette.
   * Zero `gl.readPixels()` calls!
   */
  computeHitRegions(model: Live2DCoreModel, hitAreaBindings: readonly HitAreaBinding[]): Live2DHitRegion[] {
    const regions: Live2DHitRegion[] = [];
    const d = model.drawables;
    const sx = this.currentScaleX;
    const sy = this.currentScaleY;
    const ox = this.currentOffsetX;
    const oy = this.currentOffsetY;

    const projectDrawableBox = (drawableIdx: number): [number, number, number, number] | null => {
      if (drawableIdx < 0 || drawableIdx >= d.count) return null;
      const verts = d.vertexPositions[drawableIdx];
      const vCount = d.vertexCounts[drawableIdx];
      if (!verts || vCount <= 0) return null;

      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;

      for (let i = 0; i < vCount; i++) {
        const ndcX = verts[i * 2] * sx + ox;
        const ndcY = verts[i * 2 + 1] * sy + oy;
        const nx = (ndcX + 1) * 0.5;
        const ny = (1 - ndcY) * 0.5; // Top-left origin matching DOM clientX/clientY
        if (nx < minX) minX = nx;
        if (nx > maxX) maxX = nx;
        if (ny < minY) minY = ny;
        if (ny > maxY) maxY = ny;
      }

      if (!Number.isFinite(minX) || maxX <= 0 || minX >= 1 || maxY <= 0 || minY >= 1) {
        return null;
      }
      return [
        Math.max(0, Math.min(1, minX)),
        Math.max(0, Math.min(1, minY)),
        Math.max(0, Math.min(1, maxX)),
        Math.max(0, Math.min(1, maxY)),
      ];
    };

    // 1. Named native HitAreas from .model3.json
    for (let i = 0; i < hitAreaBindings.length; i++) {
      const binding = hitAreaBindings[i];
      const box = projectDrawableBox(binding.drawableIndex);
      if (!box) continue;
      regions.push({
        name: binding.name,
        zone: mapHitAreaNameToTouchZone(binding.name),
        x0: box[0],
        y0: box[1],
        x1: box[2],
        y1: box[3],
      });
    }

    // 2. Overall visible model silhouette bounds (excluding invisible hit-box meshes)
    let silMinX = Infinity;
    let silMinY = Infinity;
    let silMaxX = -Infinity;
    let silMaxY = -Infinity;
    for (let i = 0; i < d.count; i++) {
      if ((d.dynamicFlags[i] & DYN_IS_VISIBLE) === 0 || d.opacities[i] <= 0.05) continue;
      const box = projectDrawableBox(i);
      if (!box) continue;
      if (box[0] < silMinX) silMinX = box[0];
      if (box[1] < silMinY) silMinY = box[1];
      if (box[2] > silMaxX) silMaxX = box[2];
      if (box[3] > silMaxY) silMaxY = box[3];
    }

    if (Number.isFinite(silMinX) && silMaxX > silMinX && silMaxY > silMinY) {
      regions.push({
        name: SILHOUETTE_REGION_NAME,
        zone: null,
        x0: silMinX,
        y0: silMinY,
        x1: silMaxX,
        y1: silMaxY,
      });
    }

    return regions;
  }

  dispose(): void {
    const gl = this.gl;
    for (let i = 0; i < this.textures.length; i++) {
      gl.deleteTexture(this.textures[i]);
    }
    this.textures.length = 0;
    if (this.maskTex) gl.deleteTexture(this.maskTex);
    if (this.maskFbo) gl.deleteFramebuffer(this.maskFbo);
    gl.deleteBuffer(this.posBuf);
    gl.deleteBuffer(this.uvBuf);
    gl.deleteBuffer(this.idxBuf);
    gl.deleteVertexArray(this.vao);
    gl.deleteProgram(this.mainProg);
    gl.deleteProgram(this.maskProg);
  }
}
