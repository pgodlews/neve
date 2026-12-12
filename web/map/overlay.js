// MapLibre custom layer drawing one hour of a 721 x 1440 lat/lon grid over Web Mercator.
// The grid is a float texture; the fragment shader turns each screen pixel's mercator
// coordinate into latitude/longitude and fetches the nearest ERA5 grid point
// (texelFetch: no resampling, exact cell edges at every zoom), so the reprojection is
// exact and the dateline wraps for free (longitude is taken modulo 360). Colours come
// from a 256-entry lookup table. Needs WebGL2 (MapLibre 3+ uses it).

import { NX, NY } from "./neve.js";

export const MISSING = 3.0e38; // stands for NaN in the texture (no data / not loaded)

const VS = `#version 300 es
uniform mat4 u_matrix;
in vec2 a_pos;
out vec2 v_merc;
void main() { v_merc = a_pos; gl_Position = u_matrix * vec4(a_pos, 0.0, 1.0); }`;

const FS = `#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D u_data;
uniform sampler2D u_lut;
uniform vec2 u_range;
uniform float u_opacity;
in vec2 v_merc;
out vec4 frag;
const float PI = 3.141592653589793;
void main() {
  float lon = fract(v_merc.x) * 360.0;                 // 0..360 east of -180
  lon = lon >= 180.0 ? lon - 180.0 : lon + 180.0;      // 0..360 east of Greenwich
  float lat = degrees(atan(sinh(PI * (1.0 - 2.0 * v_merc.y))));
  int col = int(floor(lon / 0.25 + 0.5)) % ${NX};
  int row = clamp(int(floor((90.0 - lat) / 0.25 + 0.5)), 0, ${NY - 1});
  float v = texelFetch(u_data, ivec2(col, row), 0).r;
  if (v > 1.0e38) discard;
  float t = clamp((v - u_range.x) / (u_range.y - u_range.x), 0.0, 1.0);
  vec3 c = texelFetch(u_lut, ivec2(int(t * 255.0 + 0.5), 0), 0).rgb;
  frag = vec4(c * u_opacity, u_opacity);               // premultiplied alpha
}`;

function shader(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

export class GridOverlay {
  constructor(id = "neve-overlay") {
    this.id = id;
    this.type = "custom";
    this.renderingMode = "2d";
    this.range = [0, 1];
    this.opacity = 0.75;
    this.grid = null;     // Float32Array NY*NX to upload at the next frame
    this.lutData = null;
    this.hasData = false;
  }
  onAdd(map, gl) {
    if (!(gl instanceof WebGL2RenderingContext)) throw new Error("the overlay needs WebGL2");
    this.map = map;
    const p = gl.createProgram();
    gl.attachShader(p, shader(gl, gl.VERTEX_SHADER, VS));
    gl.attachShader(p, shader(gl, gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    this.prog = p;
    this.loc = {
      pos: gl.getAttribLocation(p, "a_pos"),
      matrix: gl.getUniformLocation(p, "u_matrix"),
      data: gl.getUniformLocation(p, "u_data"),
      lut: gl.getUniformLocation(p, "u_lut"),
      range: gl.getUniformLocation(p, "u_range"),
      opacity: gl.getUniformLocation(p, "u_opacity"),
    };
    this.buf = gl.createBuffer();
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.enableVertexAttribArray(this.loc.pos);
    gl.vertexAttribPointer(this.loc.pos, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    const tex = (w, h, ifmt, fmt, type) => {
      const t = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D, 0, ifmt, w, h, 0, fmt, type, null);
      return t;
    };
    this.dataTex = tex(NX, NY, gl.R32F, gl.RED, gl.FLOAT);
    this.lutTex = tex(256, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE);
  }
  onRemove(map, gl) {
    gl.deleteProgram(this.prog);
    gl.deleteBuffer(this.buf);
    gl.deleteVertexArray(this.vao);
    gl.deleteTexture(this.dataTex);
    gl.deleteTexture(this.lutTex);
  }
  setGrid(grid) { this.grid = grid; this.hasData = true; this.map?.triggerRepaint(); }
  setLut(lut) { this.lutData = lut; this.map?.triggerRepaint(); }
  setRange(lo, hi) { this.range = [lo, hi === lo ? lo + 1e-6 : hi]; this.map?.triggerRepaint(); }
  setOpacity(a) { this.opacity = a; this.map?.triggerRepaint(); }

  #upload(gl, tex, w, h, fmt, type, data) {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, fmt, type, data);
  }

  render(gl, args) {
    // MapLibre 4: args is the mercator matrix; MapLibre 5: an object holding it.
    const m = args?.modelViewProjectionMatrix ?? args?.defaultProjectionData?.mainMatrix ?? args;
    if (this.grid) { this.#upload(gl, this.dataTex, NX, NY, gl.RED, gl.FLOAT, this.grid); this.grid = null; }
    if (this.lutData) { this.#upload(gl, this.lutTex, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.lutData); this.lutData = null; }
    if (!this.hasData) return;
    // one quad over the visible longitudes (world copies included), all mercator y
    const b = this.map.getBounds();
    const x0 = (b.getWest() + 180) / 360 - 0.01, x1 = (b.getEast() + 180) / 360 + 0.01;
    gl.useProgram(this.prog);
    gl.bindVertexArray(this.vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([x0, 0, x1, 0, x0, 1, x1, 1]), gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(this.loc.matrix, false, m);
    gl.uniform2f(this.loc.range, this.range[0], this.range[1]);
    gl.uniform1f(this.loc.opacity, this.opacity);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.dataTex);
    gl.uniform1i(this.loc.data, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.lutTex);
    gl.uniform1i(this.loc.lut, 1);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  }
}
