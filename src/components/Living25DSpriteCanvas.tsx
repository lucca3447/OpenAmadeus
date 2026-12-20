import React, { useEffect, useRef } from 'react';
import { computeObjectContainRect } from '../services/companionAlphaMask';
import {
  createInitialLiving25dState,
  LIVING25D_FRAGMENT_SHADER,
  LIVING25D_VERTEX_SHADER,
  stepLiving25dState,
  type Living25dAnimState,
} from '../services/living25dShader';

const MAX_TEX_CACHE = 24;

interface CachedTexture {
  tex: WebGLTexture;
  width: number;
  height: number;
  img: HTMLImageElement;
}

interface Living25DSpriteCanvasProps {
  frameUrl: string;
  depthUrl: string | null;
  alt: string;
  parallaxRef: React.MutableRefObject<{ x: number; y: number }>;
  voiceAmpRef: React.MutableRefObject<number>;
  isSpeaking: boolean;
  isAgitated: boolean;
  isFastSwap: boolean;
  isGlitching: boolean;
  isFloating?: boolean;
  onSpriteImageChange?: (img: HTMLImageElement | null, url: string, hitTarget?: HTMLElement | null) => void;
  onFallback2d: () => void;
  onImageError?: () => void;
  className?: string;
}

function compileShader(gl: WebGL2RenderingContext, type: number, source: string): WebGLShader | null {
  const shader = gl.createShader(type);
  if (!shader) return null;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    console.warn('[Living25D] Shader compile failed:', gl.getShaderInfoLog(shader));
    gl.deleteShader(shader);
    return null;
  }
  return shader;
}

function createProgram(gl: WebGL2RenderingContext): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, LIVING25D_VERTEX_SHADER);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, LIVING25D_FRAGMENT_SHADER);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.warn('[Living25D] Program link failed:', gl.getProgramInfoLog(prog));
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function uploadTextureFromImage(gl: WebGL2RenderingContext, img: HTMLImageElement): WebGLTexture | null {
  const tex = gl.createTexture();
  if (!tex) return null;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
  return tex;
}

function createDummyTexture(gl: WebGL2RenderingContext): WebGLTexture | null {
  const tex = gl.createTexture();
  if (!tex) return null;
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
  return tex;
}

export const Living25DSpriteCanvas: React.FC<Living25DSpriteCanvasProps> = React.memo(({
  frameUrl,
  depthUrl,
  alt,
  parallaxRef,
  voiceAmpRef,
  isSpeaking,
  isAgitated,
  isFastSwap,
  isGlitching,
  isFloating = false,
  onSpriteImageChange,
  onFallback2d,
  onImageError,
  className = '',
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const glRef = useRef<WebGL2RenderingContext | null>(null);
  const spriteCacheRef = useRef<Map<string, CachedTexture>>(new Map());
  const depthCacheRef = useRef<Map<string, WebGLTexture>>(new Map());
  const depthMissRef = useRef<Set<string>>(new Set());

  const currSpriteRef = useRef<CachedTexture | null>(null);
  const prevSpriteRef = useRef<CachedTexture | null>(null);
  const currDepthTexRef = useRef<WebGLTexture | null>(null);
  const animStateRef = useRef<Living25dAnimState>(createInitialLiving25dState());
  const crossfadeDurRef = useRef<number>(0.22);

  const propsRef = useRef({
    isSpeaking,
    isAgitated,
    isGlitching,
    isFloating,
    onSpriteImageChange,
    onFallback2d,
    onImageError,
  });
  propsRef.current = {
    isSpeaking,
    isAgitated,
    isGlitching,
    isFloating,
    onSpriteImageChange,
    onFallback2d,
    onImageError,
  };

  // Initialize WebGL2 context, shader program, 60 FPS loop, visibility pause, and context-loss fallback
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const gl = canvas.getContext('webgl2', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      depth: false,
      stencil: false,
      powerPreference: 'low-power',
      preserveDrawingBuffer: false,
    });
    if (!gl) {
      propsRef.current.onFallback2d();
      return;
    }

    const program = createProgram(gl);
    const dummyTex = createDummyTexture(gl);
    const vao = gl.createVertexArray();
    if (!program || !dummyTex || !vao) {
      if (program) gl.deleteProgram(program);
      if (dummyTex) gl.deleteTexture(dummyTex);
      if (vao) gl.deleteVertexArray(vao);
      propsRef.current.onFallback2d();
      return;
    }

    glRef.current = gl;

    const loc = {
      currTex: gl.getUniformLocation(program, 'u_currTex'),
      prevTex: gl.getUniformLocation(program, 'u_prevTex'),
      depthTex: gl.getUniformLocation(program, 'u_depthTex'),
      hasDepth: gl.getUniformLocation(program, 'u_hasDepth'),
      crossfade: gl.getUniformLocation(program, 'u_crossfade'),
      containRect: gl.getUniformLocation(program, 'u_containRect'),
      parallax: gl.getUniformLocation(program, 'u_parallax'),
      breath: gl.getUniformLocation(program, 'u_breath'),
      voiceAmp: gl.getUniformLocation(program, 'u_voiceAmp'),
      hairSway: gl.getUniformLocation(program, 'u_hairSway'),
      time: gl.getUniformLocation(program, 'u_time'),
      glitch: gl.getUniformLocation(program, 'u_glitch'),
      isFloating: gl.getUniformLocation(program, 'u_isFloating'),
    };

    let rafId: number | null = null;
    let lastTs = 0;
    let disposed = false;

    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
      disposed = true;
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      glRef.current = null;
      propsRef.current.onFallback2d();
    };
    canvas.addEventListener('webglcontextlost', handleContextLost);

    const renderFrame = (ts: number) => {
      if (disposed || document.hidden) {
        rafId = null;
        return;
      }

      const dtSec = lastTs > 0 ? (ts - lastTs) / 1000 : 1 / 60;
      lastTs = ts;

      const cssW = Math.max(1, canvas.clientWidth);
      const cssH = Math.max(1, canvas.clientHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.max(1, Math.round(cssW * dpr));
      const targetH = Math.max(1, Math.round(cssH * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      const curr = currSpriteRef.current;
      if (curr) {
        const p = propsRef.current;
        const { state, uniforms } = stepLiving25dState(
          animStateRef.current,
          {
            targetParallaxX: parallaxRef.current.x,
            targetParallaxY: parallaxRef.current.y,
            targetVoiceAmp: voiceAmpRef.current,
            isSpeaking: p.isSpeaking,
            isAgitated: p.isAgitated,
            isGlitching: p.isGlitching,
            crossfadeDurationSec: crossfadeDurRef.current,
          },
          dtSec,
        );
        animStateRef.current = state;

        const contain = computeObjectContainRect(cssW, cssH, curr.width, curr.height);
        const rx = contain.x / cssW;
        const ry = contain.y / cssH;
        const rw = contain.width / cssW;
        const rh = contain.height / cssH;

        gl.useProgram(program);
        gl.bindVertexArray(vao);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, curr.tex);
        gl.uniform1i(loc.currTex, 0);

        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, prevSpriteRef.current?.tex ?? curr.tex);
        gl.uniform1i(loc.prevTex, 1);

        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D, currDepthTexRef.current ?? dummyTex);
        gl.uniform1i(loc.depthTex, 2);

        gl.uniform1f(loc.hasDepth, currDepthTexRef.current ? 1.0 : 0.0);
        gl.uniform1f(loc.crossfade, uniforms.crossfade);
        gl.uniform4f(loc.containRect, rx, ry, rw, rh);
        gl.uniform2f(loc.parallax, uniforms.parallaxX, uniforms.parallaxY);
        gl.uniform1f(loc.breath, uniforms.breath);
        gl.uniform1f(loc.voiceAmp, uniforms.voiceAmp);
        gl.uniform1f(loc.hairSway, uniforms.hairSway);
        gl.uniform1f(loc.time, uniforms.time);
        gl.uniform1f(loc.glitch, uniforms.glitch);
        gl.uniform1f(loc.isFloating, p.isFloating ? 1.0 : 0.0);

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }

      rafId = requestAnimationFrame(renderFrame);
    };

    const startLoop = () => {
      if (disposed || document.hidden || rafId !== null) return;
      lastTs = 0;
      rafId = requestAnimationFrame(renderFrame);
    };

    const handleVisibilityChange = () => {
      if (document.hidden) {
        if (rafId !== null) {
          cancelAnimationFrame(rafId);
          rafId = null;
        }
      } else {
        startLoop();
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    startLoop();

    return () => {
      disposed = true;
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      canvas.removeEventListener('webglcontextlost', handleContextLost);
      if (rafId !== null) cancelAnimationFrame(rafId);

      for (const entry of spriteCacheRef.current.values()) {
        gl.deleteTexture(entry.tex);
      }
      spriteCacheRef.current.clear();
      for (const tex of depthCacheRef.current.values()) {
        gl.deleteTexture(tex);
      }
      depthCacheRef.current.clear();
      depthMissRef.current.clear();
      currSpriteRef.current = null;
      prevSpriteRef.current = null;
      currDepthTexRef.current = null;

      gl.deleteTexture(dummyTex);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(program);
      glRef.current = null;
      propsRef.current.onSpriteImageChange?.(null, '', null);
    };
  }, [parallaxRef, voiceAmpRef]);

  // Load and upload active sprite texture (LRU cached so 50 Hz lip-sync never re-uploads)
  useEffect(() => {
    if (!frameUrl) return;
    let cancelled = false;

    const applySprite = (entry: CachedTexture) => {
      if (currSpriteRef.current && currSpriteRef.current !== entry) {
        prevSpriteRef.current = currSpriteRef.current;
        crossfadeDurRef.current = isFastSwap ? 0.038 : 0.22;
        animStateRef.current = { ...animStateRef.current, crossfade: 0 };
      } else if (!currSpriteRef.current) {
        prevSpriteRef.current = entry;
        animStateRef.current = { ...animStateRef.current, crossfade: 1 };
      }
      currSpriteRef.current = entry;
      // Preserve 128x128 O(1) alpha mask in Floating Companion (zero gl.readPixels)
      propsRef.current.onSpriteImageChange?.(entry.img, frameUrl, canvasRef.current);
    };

    const cached = spriteCacheRef.current.get(frameUrl);
    if (cached) {
      spriteCacheRef.current.delete(frameUrl);
      spriteCacheRef.current.set(frameUrl, cached);
      applySprite(cached);
      return;
    }

    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const gl = glRef.current;
      if (!gl || img.naturalWidth <= 0 || img.naturalHeight <= 0) return;
      const tex = uploadTextureFromImage(gl, img);
      if (!tex) return;

      const entry: CachedTexture = {
        tex,
        width: img.naturalWidth,
        height: img.naturalHeight,
        img,
      };
      spriteCacheRef.current.set(frameUrl, entry);
      while (spriteCacheRef.current.size > MAX_TEX_CACHE) {
        const oldestKey = spriteCacheRef.current.keys().next().value;
        if (!oldestKey || oldestKey === frameUrl) break;
        const oldest = spriteCacheRef.current.get(oldestKey);
        spriteCacheRef.current.delete(oldestKey);
        if (oldest && oldest !== currSpriteRef.current && oldest !== prevSpriteRef.current) {
          gl.deleteTexture(oldest.tex);
        }
      }
      applySprite(entry);
    };
    img.onerror = () => {
      if (cancelled) return;
      propsRef.current.onSpriteImageChange?.(null, '', null);
      propsRef.current.onImageError?.();
    };
    img.src = frameUrl;

    return () => {
      cancelled = true;
    };
  }, [frameUrl, isFastSwap]);

  // Load optional .depth.png texture (falls back seamlessly to procedural 2.5D on miss)
  useEffect(() => {
    if (!depthUrl || depthMissRef.current.has(depthUrl)) {
      currDepthTexRef.current = null;
      return;
    }
    const cached = depthCacheRef.current.get(depthUrl);
    if (cached) {
      depthCacheRef.current.delete(depthUrl);
      depthCacheRef.current.set(depthUrl, cached);
      currDepthTexRef.current = cached;
      return;
    }

    let cancelled = false;
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      if (cancelled) return;
      const gl = glRef.current;
      if (!gl) return;
      const tex = uploadTextureFromImage(gl, img);
      if (!tex) return;
      depthCacheRef.current.set(depthUrl, tex);
      while (depthCacheRef.current.size > MAX_TEX_CACHE) {
        const oldestKey = depthCacheRef.current.keys().next().value;
        if (!oldestKey || oldestKey === depthUrl) break;
        const oldestTex = depthCacheRef.current.get(oldestKey);
        depthCacheRef.current.delete(oldestKey);
        if (oldestTex && oldestTex !== currDepthTexRef.current) {
          gl.deleteTexture(oldestTex);
        }
      }
      currDepthTexRef.current = tex;
    };
    img.onerror = () => {
      if (cancelled) return;
      depthMissRef.current.add(depthUrl);
      currDepthTexRef.current = null;
    };
    img.src = depthUrl;

    return () => {
      cancelled = true;
    };
  }, [depthUrl]);

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label={alt}
      className={`w-full h-full block pointer-events-none ${className}`}
      style={{
        filter: isFloating
          ? 'drop-shadow(0 6px 16px rgba(0, 0, 0, 0.92)) drop-shadow(0 0 12px rgba(249, 115, 22, 0.25))'
          : 'drop-shadow(0 0 28px rgba(249, 115, 22, 0.24))',
      }}
    />
  );
});
