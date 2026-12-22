// WebGL2 renderer: the whole video frame, moved, scaled, turned and stretched as the tracking level asks (the
// tracked joint at the canvas centre; the link to a second joint keeps its direction, and at level 3 its length);
// black outside the frame.
//
// Two passes, as viewer.py (render_frame, Exports._run) does on the CPU:
// 1. frame(): per canvas pixel and view (one, or two overlaid), the source position (canvas = M source + offset,
//    M a 2x2 matrix: zoom, a turn clockwise on screen and a stretch), the video there, the frame's edge
//    antialiased over about one canvas px; where views overlap, their mean (weighted by that coverage); blended into an accumulation buffer,
//    acc = mix(acc, frame, alpha). alpha 1: just the frame; below 1: a long exposure, where what moves on screen
//    leaves a fading trail and what stands still (the tracked joint) stays sharp.
// 2. present(): the accumulation on the canvas.
// Pixel conventions follow viewer.py: pixel (x, y) has its centre at integer (x, y), y down; the frame covers
// source px [-0.5, w - 0.5] x [-0.5, h - 0.5].

const VERT = `#version 300 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const MAX_VIEWS = 2;
const FRAME = `#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform sampler2D uPrev;  // the accumulation so far
uniform float uAlpha;     // weight of this frame (1: no trail)
uniform vec2 uSrcSize;    // video size in source px (the original's, whatever size the texture is)
uniform float uCanvasH;
uniform int uN;           // views, each the whole frame placed its own way:
uniform mat2 uInv[${MAX_VIEWS}];     // canvas -> source: M^-1
uniform vec2 uOffset[${MAX_VIEWS}];  // canvas px = M source px + offset
uniform float uScale[${MAX_VIEWS}];  // canvas px per source px: sqrt|det M|
out vec4 o;
void main() {
  vec2 p = vec2(gl_FragCoord.x - 0.5, uCanvasH - gl_FragCoord.y - 0.5);
  vec3 sum = vec3(0.0);
  float cover = 0.0;
  for (int k = 0; k < uN; k++) {
    vec2 s = uInv[k] * (p - uOffset[k]);                // source px
    vec2 q = abs(s - (uSrcSize - 1.0) * 0.5) - uSrcSize * 0.5;         // signed distance to the frame's edge
    float sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);         // (source px, < 0 inside)
    float a = clamp(0.5 - sd * uScale[k], 0.0, 1.0);
    if (a > 0.0) sum += textureLod(uSrc, (s + 0.5) / uSrcSize, 0.0).rgb * a;
    cover += a;
  }
  vec3 c = sum / max(cover, 1.0);                        // overlaid: the mean where they overlap
  vec3 prev = texelFetch(uPrev, ivec2(gl_FragCoord.xy), 0).rgb;
  o = vec4(mix(prev, c, uAlpha), 1.0);
}`;

const PRESENT = `#version 300 es
precision highp float;
uniform sampler2D uAcc;
out vec4 o;
void main() {
  o = vec4(texelFetch(uAcc, ivec2(gl_FragCoord.xy), 0).rgb, 1.0);
}`;

function compile(gl, vs, fs) {
  const prog = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh));
    gl.attachShader(prog, sh);
  }
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
  const loc = {};
  const n = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
  for (let i = 0; i < n; i++) {
    const name = gl.getActiveUniform(prog, i).name.replace(/\[0\]$/, '');
    loc[name] = gl.getUniformLocation(prog, name);
  }
  return { prog, loc };
}

function texture(gl, filter = gl.LINEAR) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);   // = replicate the edge
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

export class FrameRenderer {
  constructor(canvas) {
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, depth: false, stencil: false,
                                             premultipliedAlpha: false, preserveDrawingBuffer: false });
    if (!gl) throw new Error('WebGL2 is not available in this browser');
    this.gl = gl;
    this.canvas = canvas;
    this.frameProg = compile(gl, VERT, FRAME);
    this.presentProg = compile(gl, VERT, PRESENT);
    this.vao = gl.createVertexArray();
    this.video = texture(gl);
    this.size = [0, 0];            // video size
    this.hasFrame = false;
    // the accumulation: two float buffers, one read and the other written (in 8 bit a long trail would stop a few
    // levels short of the picture and stay; without float render targets it is 8 bit all the same)
    this.float = !!gl.getExtension('EXT_color_buffer_float');
    this.resize(canvas.width, canvas.height);
  }

  /** (Re)make the accumulation at w x h (black); the canvas is already that size. */
  resize(w, h) {
    const gl = this.gl;
    for (const { t, fb } of this.acc ?? []) { gl.deleteTexture(t); gl.deleteFramebuffer(fb); }
    this.acc = [0, 1].map(() => {
      const t = texture(gl, gl.NEAREST);
      if (this.float) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, null);
      else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      const fb = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      return { t, fb };
    });
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.cur = 0;                  // which buffer holds the accumulation
  }

  /** Upload the frame the video element shows now. */
  upload(video) {
    if (video.readyState < 2 || !video.videoWidth) return false;
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.video);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    // source px: the original's size when given (a light copy of the video maps to the same source px)
    this.size = this.srcSize?.[0] ? this.srcSize : [video.videoWidth, video.videoHeight];
    this.hasFrame = true;
    return true;
  }

  /**
   * Blend the uploaded frame into the accumulation: acc = mix(acc, frame, alpha) (alpha 1: the frame alone).
   * views (at most 2, overlaid): each { m, offset }: the whole frame at canvas = M source + offset, m = [M00,
   * M01, M10, M11] (row by row).
   */
  frame({ views, alpha = 1 }) {
    const gl = this.gl;
    const cw = this.canvas.width, ch = this.canvas.height;
    const src = this.acc[this.cur], dst = this.acc[1 - this.cur];
    gl.bindVertexArray(this.vao);
    gl.disable(gl.BLEND);
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fb);
    gl.viewport(0, 0, cw, ch);
    if (!this.hasFrame) {
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
    } else {
      const { prog, loc } = this.frameProg;
      gl.useProgram(prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.video);
      gl.uniform1i(loc.uSrc, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, src.t);
      gl.uniform1i(loc.uPrev, 1);
      gl.uniform1f(loc.uAlpha, alpha);
      gl.uniform2f(loc.uSrcSize, this.size[0], this.size[1]);
      gl.uniform1f(loc.uCanvasH, ch);
      const vs = views.slice(0, MAX_VIEWS);
      gl.uniform1i(loc.uN, vs.length);
      gl.uniformMatrix2fv(loc.uInv, false, vs.flatMap(({ m: [a, b, c, d] }) => {
        const det = a * d - b * c;
        return [d / det, -c / det, -b / det, a / det];             // M^-1, column by column
      }).concat(Array(4 * (MAX_VIEWS - vs.length)).fill(0)));
      gl.uniform2fv(loc.uOffset, vs.flatMap((v) => v.offset).concat(Array(2 * (MAX_VIEWS - vs.length)).fill(0)));
      gl.uniform1fv(loc.uScale, vs.map(({ m: [a, b, c, d] }) => Math.sqrt(Math.abs(a * d - b * c)))
        .concat(Array(MAX_VIEWS - vs.length).fill(1)));
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    this.cur = 1 - this.cur;
  }

  /** The accumulation on the canvas. */
  present() {
    const gl = this.gl;
    const { prog, loc } = this.presentProg;
    gl.bindVertexArray(this.vao);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.acc[this.cur].t);
    gl.uniform1i(loc.uAcc, 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
