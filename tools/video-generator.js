const themes = [
  ["none", "No animation"], ["classic", "Classic glints"], ["to", "Pulse to target color"], ["gif", "GIF image colors"],
  ["diamond", "Diamond"], ["silver", "Silver"], ["gold", "Gold"], ["bronze", "Bronze"],
  ["ruby", "Ruby"], ["jade", "Jade"], ["sapphire", "Sapphire"], ["emerald", "Emerald"],
  ["rainbow", "Rainbow"], ["fire", "Fire"], ["ice", "Ice"], ["christmas", "Christmas"], ["valentines", "Valentines"],
  ["snow", "Snow"], ["clouds", "Clouds"], ["minecraft", "Minecraft"], ["deidee", "Deidee"],
  ["heart", "Heart"], ["static", "Static"], ["matrix", "Matrix"], ["champagne", "Champagne"],
  ["camo", "Camo"], ["fireworks", "Fireworks"], ["nuke", "Nuke"],
];

const SVG_NS = "http://www.w3.org/2000/svg";
const rgb = (hex) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));
const fireHuesDefault = [200,220,255,300,330,45,70,150].map((h) => h / 360);
const materialDefaults = {
  kind:"hsv",base_hue:null,hue_jitter:0,body_sat_min:0,body_sat_max:0,body_v_min:0,body_v_max:1,body_v_gamma:1,
  body_sat_mul:1,sat_dark_boost:0,hue_tone_amp:0,hue_shimmer_amp:0,val_shimmer_amp:0,amb_base:.05,amb_amp:.03,amb_freq:.025,
  gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.48,spec_scale:.98,sheen_mix:.20,sheen_sat_boost:.15,sheen_hue_shift:0,
  body_hues:null,fire_prob:0,fire_hues:null,fire_hue_jitter:0,fire_hue_drift_amp:.015,fire_hue_drift_freq:.06,fire_gate0:.58,
  fire_sat_base_min:.12,fire_sat_base_max:.28,fire_sat_peak_min:.40,fire_sat_peak_max:.78,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,
  fire_white_mix_min:.48,fire_white_mix_max:.72,
};
const materialConfig = {
  diamond: { kind:"diamond", amb_base:.045,amb_amp:.03,amb_freq:.022,fire_prob:.38,fire_hues:fireHuesDefault,fire_hue_jitter:.02,fire_sat_base_min:.12,fire_sat_base_max:.28,fire_sat_peak_min:.45,fire_sat_peak_max:.85,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.48,fire_white_mix_max:.72 },
  silver: { base_hue:210/360,hue_jitter:.012,body_sat_min:.22,body_sat_max:.55,body_v_min:.22,body_v_max:.92,body_sat_mul:1.06,sat_dark_boost:.10,hue_tone_amp:.012,hue_shimmer_amp:.010,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.24,sheen_sat_boost:.18,sheen_hue_shift:.006,fire_prob:.26,fire_hues:[200,210,225,240].map((h)=>h/360),fire_hue_jitter:.04,fire_sat_base_min:.18,fire_sat_base_max:.40,fire_sat_peak_min:.45,fire_sat_peak_max:.85,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  gold: { base_hue:45/360,hue_jitter:.024,body_sat_min:.60,body_sat_max:1,body_v_min:.20,body_v_max:.92,body_sat_mul:1.08,sat_dark_boost:.10,hue_tone_amp:.018,hue_shimmer_amp:.012,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.22,sheen_sat_boost:.22,sheen_hue_shift:.010,fire_prob:.38,fire_hues:[35,45,55,30,65].map((h)=>h/360),fire_hue_jitter:.05,fire_sat_base_min:.24,fire_sat_base_max:.52,fire_sat_peak_min:.70,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  bronze: { base_hue:28/360,hue_jitter:.030,body_sat_min:.55,body_sat_max:1,body_v_min:.18,body_v_max:.90,body_v_gamma:1.05,body_sat_mul:1.08,sat_dark_boost:.12,hue_tone_amp:.020,hue_shimmer_amp:.012,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.22,sheen_sat_boost:.22,sheen_hue_shift:.010,fire_prob:.34,fire_hues:[20,28,35,12,45].map((h)=>h/360),fire_hue_jitter:.05,fire_sat_base_min:.22,fire_sat_base_max:.52,fire_sat_peak_min:.65,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  ruby: { base_hue:350/360,hue_jitter:.022,body_sat_min:.82,body_sat_max:1,body_v_min:.14,body_v_max:.90,body_v_gamma:1.08,body_sat_mul:1.10,sat_dark_boost:.30,hue_tone_amp:.010,hue_shimmer_amp:.016,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.14,sheen_sat_boost:.30,sheen_hue_shift:0,fire_prob:.46,fire_hues:null,fire_hue_jitter:.06,fire_sat_base_min:.28,fire_sat_base_max:.58,fire_sat_peak_min:.80,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  jade: { base_hue:145/360,hue_jitter:.025,body_sat_min:.70,body_sat_max:1,body_v_min:.16,body_v_max:.92,body_sat_mul:1.08,sat_dark_boost:.25,hue_tone_amp:.010,hue_shimmer_amp:.016,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.14,sheen_sat_boost:.28,sheen_hue_shift:0,fire_prob:.42,fire_hues:[130,145,160,120,175].map((h)=>h/360),fire_hue_jitter:.06,fire_sat_base_min:.26,fire_sat_base_max:.54,fire_sat_peak_min:.75,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  sapphire: { base_hue:220/360,hue_jitter:.025,body_sat_min:.78,body_sat_max:1,body_v_min:.14,body_v_max:.90,body_v_gamma:1.08,body_sat_mul:1.10,sat_dark_boost:.28,hue_tone_amp:.010,hue_shimmer_amp:.018,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.14,sheen_sat_boost:.30,sheen_hue_shift:0,fire_prob:.44,fire_hues:[205,220,240,255,190].map((h)=>h/360),fire_hue_jitter:.06,fire_sat_base_min:.26,fire_sat_base_max:.54,fire_sat_peak_min:.80,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  emerald: { base_hue:140/360,hue_jitter:.025,body_sat_min:.80,body_sat_max:1,body_v_min:.14,body_v_max:.90,body_v_gamma:1.08,body_sat_mul:1.10,sat_dark_boost:.28,hue_tone_amp:.010,hue_shimmer_amp:.018,val_shimmer_amp:.035,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.54,spec_scale:.86,sheen_mix:.14,sheen_sat_boost:.30,sheen_hue_shift:0,fire_prob:.44,fire_hues:[125,140,155,165,110].map((h)=>h/360),fire_hue_jitter:.06,fire_sat_base_min:.26,fire_sat_base_max:.54,fire_sat_peak_min:.80,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.42 },
  rainbow: { base_hue:null,hue_jitter:0,body_sat_min:.82,body_sat_max:1,body_v_min:.18,body_v_max:.92,body_v_gamma:1,body_sat_mul:1.08,sat_dark_boost:.18,hue_tone_amp:0,hue_shimmer_amp:.030,val_shimmer_amp:.040,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.50,spec_scale:.90,sheen_mix:.12,sheen_sat_boost:.32,sheen_hue_shift:0,fire_prob:.80,fire_hues:fireHuesDefault,fire_hue_jitter:.10,fire_sat_base_min:.34,fire_sat_base_max:.70,fire_sat_peak_min:.90,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.06,fire_white_mix_max:.30 },
  fire: { base_hue:25/360,hue_jitter:.070,body_sat_min:.85,body_sat_max:1,body_v_min:.12,body_v_max:.90,body_v_gamma:1.08,body_sat_mul:1.10,sat_dark_boost:.38,hue_tone_amp:.012,hue_shimmer_amp:.020,val_shimmer_amp:.030,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.46,spec_scale:.92,sheen_mix:.10,sheen_sat_boost:.36,sheen_hue_shift:.018,fire_prob:.92,fire_hues:[0,12,25,40,55,65,330].map((h)=>h/360),fire_hue_jitter:.11,fire_sat_base_min:.40,fire_sat_base_max:.80,fire_sat_peak_min:.90,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.05,fire_white_mix_max:.22 },
  ice: { base_hue:205/360,hue_jitter:.055,body_sat_min:.75,body_sat_max:1,body_v_min:.18,body_v_max:.96,body_v_gamma:.95,body_sat_mul:1.08,sat_dark_boost:.16,hue_tone_amp:.010,hue_shimmer_amp:.020,val_shimmer_amp:.040,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.52,spec_scale:.92,sheen_mix:.22,sheen_sat_boost:.30,sheen_hue_shift:-.010,fire_prob:.62,fire_hues:[175,195,210,225,245,275].map((h)=>h/360),fire_hue_jitter:.10,fire_sat_base_min:.25,fire_sat_base_max:.55,fire_sat_peak_min:.75,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.12,fire_white_mix_max:.35 },
  christmas: { body_hues:[350,0,120,140,42].map((h)=>h/360),body_sat_min:.78,body_sat_max:1,body_v_min:.16,body_v_max:.90,body_v_gamma:1.05,body_sat_mul:1.08,sat_dark_boost:.20,hue_tone_amp:.008,hue_shimmer_amp:.018,val_shimmer_amp:.040,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.50,spec_scale:.92,sheen_mix:.18,sheen_sat_boost:.28,sheen_hue_shift:.006,fire_prob:.78,fire_hues:[0,8,35,45,120,145].map((h)=>h/360),fire_hue_jitter:.055,fire_sat_base_min:.24,fire_sat_base_max:.56,fire_sat_peak_min:.72,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.12,fire_white_mix_max:.42 },
  valentines: { base_hue:335/360,hue_jitter:.090,body_sat_min:.78,body_sat_max:1,body_v_min:.22,body_v_max:.98,body_v_gamma:.95,body_sat_mul:1.10,sat_dark_boost:.18,hue_tone_amp:.012,hue_shimmer_amp:.028,val_shimmer_amp:.045,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.50,spec_scale:.92,sheen_mix:.16,sheen_sat_boost:.34,sheen_hue_shift:.010,fire_prob:.78,fire_hues:[350,0,10,330,315,45].map((h)=>h/360),fire_hue_jitter:.10,fire_sat_base_min:.28,fire_sat_base_max:.62,fire_sat_peak_min:.80,fire_sat_peak_max:1,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.10,fire_white_mix_max:.38 },
  snow: { base_hue:205/360,hue_jitter:.05,body_sat_min:.04,body_sat_max:.30,body_v_min:.10,body_v_max:1,body_v_gamma:.90,body_sat_mul:1,sat_dark_boost:.05,hue_tone_amp:.004,hue_shimmer_amp:.010,val_shimmer_amp:.055,amb_base:.06,amb_amp:.025,amb_freq:.025,gl_pulse_w:.86,gl_shim_w:.55,spec_edge0:.52,spec_scale:.96,sheen_mix:.30,sheen_sat_boost:.06,sheen_hue_shift:-.004,fire_prob:.55,fire_hues:[190,205,220,235,255].map((h)=>h/360),fire_hue_jitter:.08,fire_sat_base_min:.10,fire_sat_base_max:.30,fire_sat_peak_min:.25,fire_sat_peak_max:.55,fire_sat_mul_lo:.85,fire_sat_mul_hi:1.25,fire_white_mix_min:.60,fire_white_mix_max:.88 },
};

class PythonRandom {
  constructor(seed) {
    const n = BigInt(Math.abs(Number(seed) || 0));
    const key = [];
    let value = n;
    do {
      key.push(Number(value & 0xffffffffn));
      value >>= 32n;
    } while (value > 0n);
    this.state = new Uint32Array(624);
    this.state[0] = 19650218;
    for (let i = 1; i < 624; i++) {
      this.state[i] = (Math.imul(1812433253, this.state[i - 1] ^ (this.state[i - 1] >>> 30)) + i) >>> 0;
    }
    let i = 1, j = 0;
    for (let k = Math.max(624, key.length); k > 0; k--) {
      const prev = this.state[i - 1] ^ (this.state[i - 1] >>> 30);
      this.state[i] = (this.state[i] ^ Math.imul(prev, 1664525)) + key[j] + j >>> 0;
      i++; j++;
      if (i >= 624) { this.state[0] = this.state[623]; i = 1; }
      if (j >= key.length) j = 0;
    }
    for (let k = 623; k > 0; k--) {
      const prev = this.state[i - 1] ^ (this.state[i - 1] >>> 30);
      this.state[i] = (this.state[i] ^ Math.imul(prev, 1566083941)) - i >>> 0;
      i++;
      if (i >= 624) { this.state[0] = this.state[623]; i = 1; }
    }
    this.state[0] = 0x80000000;
    this.index = 624;
  }

  uint32() {
    if (this.index >= 624) {
      for (let i = 0; i < 624; i++) {
        const y = (this.state[i] & 0x80000000) | (this.state[(i + 1) % 624] & 0x7fffffff);
        this.state[i] = (this.state[(i + 397) % 624] ^ (y >>> 1) ^ ((y & 1) ? 0x9908b0df : 0)) >>> 0;
      }
      this.index = 0;
    }
    let y = this.state[this.index++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= y >>> 18;
    return y >>> 0;
  }

  random() {
    return ((this.uint32() >>> 5) * 67108864 + (this.uint32() >>> 6)) / 9007199254740992;
  }

  randbelow(n) {
    const bits = Math.floor(Math.log2(n)) + 1;
    let value;
    do { value = this.uint32() >>> (32 - bits); } while (value >= n);
    return value;
  }

  uniform(a, b) { return a + (b - a) * this.random(); }
  randint(a, b) { return a + this.randbelow(b - a + 1); }
}

export function browserAnimationRuntime(svg, config) {
  const polys = Array.from(svg.querySelectorAll("polygon"));
  if (!polys.length) throw new Error("The SVG must contain at least one polygon.");
  if (config.theme === "minecraft" && !config.minecraftTexture) throw new Error("Choose a Minecraft texture image first.");
  if (config.theme === "gif" && !config.gifFrames?.length) throw new Error("Choose an animated GIF first.");
  const viewBox = (svg.getAttribute("viewBox") || "0 0 240 240").split(/[ ,]+/).map(Number);
  const [vx, vy, vw, vh] = viewBox.length === 4 && viewBox.every(Number.isFinite) ? viewBox : [0, 0, 240, 240];
  const rootMatrix=svg.getCTM?.();
  const matrixDeterminant=rootMatrix?rootMatrix.a*rootMatrix.d-rootMatrix.b*rootMatrix.c:0;
  const inverseRootMatrix=Math.abs(matrixDeterminant)>1e-12?rootMatrix.inverse():null;
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const fract = (v) => v - Math.floor(v);
  const hash = (i, n = 0) => fract(Math.sin((config.seed + 1) * 127.1 + i * 311.7 + n * 74.7) * 43758.5453);
  const hsv = (h, s, v) => {
    h = fract(h) * 6;
    const i = Math.floor(h), f = h - i, p = v * (1 - s), q = v * (1 - f * s), t = v * (1 - (1 - f) * s);
    const c = [[v,t,p],[q,v,p],[p,v,t],[p,q,v],[t,p,v],[v,p,q]][i % 6];
    return c.map((x) => Math.round(clamp(x) * 255));
  };
  const mix = (a, b, t) => a.map((v, i) => Math.round(v * (1 - clamp(t)) + b[i] * clamp(t)));
  const hex = (c) => `#${c.map((v) => Math.round(clamp(v, 0, 255)).toString(16).padStart(2, "0")).join("")}`;
  const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
  const noise = (x, y, seed) => {
    const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
    const h = (a, b, s) => fract(Math.sin(a * 127.1 + b * 311.7 + s * 74.7) * 43758.5453123);
    const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
    const top = h(ix, iy, seed) * (1 - u) + h(ix + 1, iy, seed) * u;
    const bottom = h(ix, iy + 1, seed) * (1 - u) + h(ix + 1, iy + 1, seed) * u;
    return top * (1 - v) + bottom * v;
  };
  const fbm = (x, y, seed, octaves) => {
    let amp = .55, freq = 1, total = 0, norm = 0;
    for (let octave = 0; octave < octaves; octave++) {
      total += amp * noise(x * freq, y * freq, seed + octave * 9.13);
      norm += amp;
      amp *= .55;
      freq *= 2;
    }
    return norm <= 1e-9 ? 0 : clamp(total / norm);
  };
  const rng = new PythonRandom(config.seed);
  const pulseTheme = ["to"].includes(config.theme) ? "classic" : config.theme;
  const pulses = polys.map(() => {
    if (["deidee","matrix","heart","static","champagne","camo","fireworks","nuke","gif","none","clouds"].includes(pulseTheme)) return [];
    const classic = pulseTheme === "classic";
    const count = classic ? rng.randint(3, 7) : rng.randint(pulseTheme === "minecraft" ? 2 : 1, pulseTheme === "minecraft" ? 4 : 3);
    const generated = [];
    for (let i = 0; i < count; i++) {
      generated.push({
        center: rng.uniform(0, config.duration),
        half: rng.uniform(classic ? .25 : pulseTheme === "minecraft" ? 1.4 : 2.1, classic ? 1.1 : pulseTheme === "minecraft" ? 3.8 : 5.8),
        amp: rng.uniform(classic ? .55 : .7, 1),
        power: classic ? 1 : rng.uniform(1, 1.3),
      });
    }
    if (!classic && rng.random() < .6) {
      generated.push({ center: rng.uniform(0, config.duration), half: rng.uniform(3.5, 7.5), amp: rng.uniform(.06, .14), power: 1 });
    }
    return generated;
  });
  const cloudSeed = config.theme === "clouds" ? rng.randbelow(1 << 30) : null;
  const base = polys.map((poly, i) => {
    const points = (poly.getAttribute("points") || "").match(/[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?/g)?.map(Number) || [];
    let x = 0, y = 0, count = 0;
    for (let p = 0; p + 1 < points.length; p += 2) { x += points[p]; y += points[p + 1]; count++; }
    if (count) {
      x/=count;
      y/=count;
      const elementMatrix=poly.getCTM?.();
      if(inverseRootMatrix&&elementMatrix) {
        const matrix=inverseRootMatrix.multiply(elementMatrix);
        [x,y]=[matrix.a*x+matrix.c*y+matrix.e,matrix.b*x+matrix.d*y+matrix.f];
      } else {
        let node=poly;
        while(node&&node!==svg) {
          const transform=node.getAttribute?.("transform")||"";
          const translated=transform.match(/translate\(\s*([-+\d.eE]+)(?:[ ,]+([-+\d.eE]+))?\s*\)/);
          if(translated) { x+=Number(translated[1]);y+=Number(translated[2]||0); }
          node=node.parentElement||node.parentNode;
        }
      }
    }
    const nx=clamp(((count?x:vx+vw/2)-vx)/(vw||1));
    const ny=clamp(((count?y:vy+vh/2)-vy)/(vh||1));
    context.fillStyle = config.color || getComputedStyle(poly).fill || "#000";
    context.fillRect(0, 0, 1, 1);
    const parsed = context.getImageData(0, 0, 1, 1).data;
    return { nx, ny, color: [parsed[0], parsed[1], parsed[2]], i };
  });
  const originalFills = polys.map((poly) => poly.getAttribute("fill"));
  svg.querySelectorAll("rect").forEach((rect) => {
    const x=Number(rect.getAttribute("x")||0),y=Number(rect.getAttribute("y")||0);
    const width=Number(rect.getAttribute("width")),height=Number(rect.getAttribute("height"));
    if(x===vx&&y===vy&&width===vw&&height===vh) rect.remove();
  });
  if (config.background) {
    const background = document.createElementNS(SVG_NS, "rect");
    svg.insertBefore(background, svg.firstChild);
    background.setAttribute("x", String(vx));
    background.setAttribute("y", String(vy));
    background.setAttribute("width", String(vw));
    background.setAttribute("height", String(vh));
    background.setAttribute("fill", config.background);
  }

  const pulse = (t, i) => pulses[i].reduce((strength, item) => {
    const d = Math.abs(t - item.center);
    if (d >= item.half) return strength;
    const value = item.amp * (0.5 * (1 + Math.cos(Math.PI * d / item.half))) ** item.power;
    return Math.max(strength, value);
  }, 0);
  const shimmer = (t, freq, phase) => {
    const a = .5 + .5 * Math.sin(2 * Math.PI * (freq * t + phase));
    const b = .5 + .5 * Math.sin(2 * Math.PI * (freq * .47 * t + phase * 1.63));
    return clamp((a * b) ** 2);
  };
  const ambient = (cfg, t) => cfg.amb_base + cfg.amb_amp * (.5 + .5 * Math.sin(2 * Math.PI * (cfg.amb_freq * t)));
  const rgbToHsv = (color) => {
    const [r,g,b] = color.map((v) => v / 255);
    const max = Math.max(r,g,b), min = Math.min(r,g,b), d = max - min;
    let h = 0;
    if (d) {
      if (max === r) h = ((g - b) / d) % 6;
      else if (max === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h /= 6;
      if (h < 0) h += 1;
    }
    return [h, max === 0 ? 0 : d / max, max];
  };
  const material = materialConfig[config.theme] ? {...materialDefaults,...materialConfig[config.theme]} : null;
  const overrideHsv = config.color ? rgbToHsv(rgb(config.color)) : null;
  const materialPolys = material ? base.map(() => {
    let tone;
    if (config.theme === "diamond") tone = rng.random() < .52 ? rng.random() ** 2.2 * .28 : 1 - rng.random() ** 2.2 * .28;
    else {
      const u = rng.random();
      tone = u < .86 ? rng.uniform(.38,.70) : u < .97 ? rng.uniform(.30,.78) : rng.uniform(.22,.86);
    }
    const tonePhase = rng.random(), shimmerFreq = rng.uniform(.05,.14), shimmerPhase = rng.random();
    let bodyHue, bodySat;
    if (config.theme === "diamond") {
      bodyHue = 0;
      bodySat = 0;
    } else if (overrideHsv) {
      bodyHue = overrideHsv[0];
      bodySat = clamp(Math.max(overrideHsv[1], rng.uniform(material.body_sat_min, material.body_sat_max)) * .90, material.body_sat_min, material.body_sat_max);
    } else if (material.body_hues) {
      bodyHue=material.body_hues[rng.randbelow(material.body_hues.length)];
      bodySat=rng.uniform(material.body_sat_min,material.body_sat_max);
    } else {
      bodyHue = material.base_hue === null ? rng.random() : (material.base_hue + rng.uniform(-material.hue_jitter, material.hue_jitter) + 1) % 1;
      bodySat = rng.uniform(material.body_sat_min, material.body_sat_max);
    }
    const fireEnabled = rng.random() < material.fire_prob;
    let fireHue = material.fire_hues ? material.fire_hues[rng.randbelow(material.fire_hues.length)] : bodyHue;
    fireHue = (fireHue + rng.uniform(-material.fire_hue_jitter, material.fire_hue_jitter) + 1) % 1;
    return {
      tone, tonePhase, shimmerFreq, shimmerPhase, bodyHue, bodySat, fireEnabled, fireHue,
      fireHuePhase:rng.random(),
      fireSatBase:rng.uniform(material.fire_sat_base_min,material.fire_sat_base_max),
      fireSatPeak:rng.uniform(material.fire_sat_peak_min,material.fire_sat_peak_max),
      fireSatMul:rng.uniform(material.fire_sat_mul_lo,material.fire_sat_mul_hi),
      fireWhiteMix:rng.uniform(material.fire_white_mix_min,material.fire_white_mix_max),
    };
  }) : null;
  const mcTexture = config.theme === "minecraft" ? config.minecraftTexture : null;
  const gifBackground = config.background ? rgb(config.background) : [0,0,0];
  const mcPolys = mcTexture ? base.map(({nx, ny}) => {
    const toneRoll = rng.random();
    const tone = toneRoll < .86 ? rng.uniform(.38,.70) : toneRoll < .97 ? rng.uniform(.30,.78) : rng.uniform(.22,.86);
    const tonePhase = rng.random(), shimmerFreq = rng.uniform(.05,.14), shimmerPhase = rng.random();
    let px = Math.round(nx * (mcTexture.width - 1)), py = Math.round(ny * (mcTexture.height - 1));
    if (rng.random() < .35) {
      px = Math.max(0,Math.min(mcTexture.width-1,px + rng.randint(-1,1)));
      py = Math.max(0,Math.min(mcTexture.height-1,py + rng.randint(-1,1)));
    }
    const coords = [[px,py],[Math.max(0,px-1),py],[Math.min(mcTexture.width-1,px+1),py],[px,Math.max(0,py-1)],[px,Math.min(mcTexture.height-1,py+1)]];
    const samples = coords.map(([x,y]) => Array.from(mcTexture.pixels.slice((y*mcTexture.width+x)*4,(y*mcTexture.width+x)*4+3)));
    const baseColor=samples[0], luma=(color)=>.2126*color[0]+.7152*color[1]+.0722*color[2];
    const lo=samples.reduce((a,b)=>luma(a)<luma(b)?a:b), hi=samples.reduce((a,b)=>luma(a)>luma(b)?a:b);
    const alt=samples[1+rng.randbelow(4)];
    const dirtish=py>=Math.floor(mcTexture.height*.30);
    return {tone,tonePhase,shimmerFreq,shimmerPhase,base:baseColor,hi,lo,alt,
      grain:rng.uniform(dirtish?.84:.90,dirtish?1.22:1.14),
      flickerFreq:rng.uniform(.05,.13),flickerPhase:rng.random()};
  }) : null;
  const deideePolys = config.theme === "deidee" ? base.map(() => {
    const count=rng.randint(4,8), colors=[];
    for(let i=0;i<count;i++) colors.push([
      Math.round(rng.uniform(0,.5)*255),Math.round(rng.uniform(.5,1)*255),Math.round(rng.uniform(0,.75)*255),
    ]);
    return {colors,segment:rng.uniform(.9,2.6),phase:rng.uniform(0,10)};
  }) : null;
  const staticPolys = config.theme === "static" ? base.map(() => ({
    segment:rng.uniform(.05,.13),phase:rng.uniform(0,10),colorProbability:rng.uniform(.06,.14),
  })) : null;
  const matrixState = config.theme === "matrix" ? (() => {
    const cols=Math.max(24,Math.min(64,Math.round(vw/8))), rows=Math.max(24,Math.min(96,Math.round(vh/6)));
    const colHue=Array.from({length:cols},()=>rng.uniform(-.012,.012));
    const colFreq=Array.from({length:cols},()=>rng.uniform(.15,.45));
    const colPhase=Array.from({length:cols},()=>rng.uniform(0,1));
    const drops=Array.from({length:cols},()=>{
      if(rng.random()<.18) return [];
      const count=1+(rng.random()<.28?1:0)+(rng.random()<.07?1:0);
      return Array.from({length:count},()=>({
        speed:rng.uniform(.16,.46),phase:rng.random(),tail:rng.uniform(.10,.28),head:rng.uniform(.020,.060),
        strength:rng.uniform(.55,1)*(rng.random()<.35?.70:1),flickerFreq:rng.uniform(.8,2.4),flickerPhase:rng.random(),
      }));
    });
    const polygons=base.map(({nx,ny})=>({col:Math.min(cols-1,Math.floor(clamp(nx)*cols)),row:Math.min(rows-1,Math.floor(clamp(ny)*rows)),sat:rng.uniform(.92,1.12),hue:rng.uniform(-.010,.010)}));
    return {cols,rows,colHue,colFreq,colPhase,drops,polygons};
  })() : null;
  const champagneState = config.theme === "champagne" ? (() => {
    const count=Math.min(90,Math.max(24,Math.round(Math.sqrt(base.length)*10)));
    const streamX=Array.from({length:rng.randint(4,7)},()=>rng.uniform(.12,.88));
    const bubbles=Array.from({length:count},()=>{
      const x=Math.max(0,Math.min(1,streamX[rng.randbelow(streamX.length)]+rng.uniform(-.06,.06)));
      return {x,y0:rng.uniform(0,1),radius:rng.uniform(.010,.040)*rng.uniform(.8,1.3),speed:rng.uniform(.08,.26),
        wobbleAmp:rng.uniform(.005,.020),wobbleFreq:rng.uniform(.20,.80),wobblePhase:rng.uniform(0,1),strength:rng.uniform(.35,1)};
    });
    return {bubbles,polygons:base.map(()=>({frequency:rng.uniform(.05,.22),phase:rng.uniform(0,1)}))};
  })() : null;
  const camoState = config.theme === "camo" ? {
    seed:Number(config.seed),
    polygons:base.map(()=>({offx:rng.uniform(0,1000),offy:rng.uniform(0,1000),phase:rng.uniform(0,1)})),
  } : null;
  const nukeState = config.theme === "nuke" ? {
    seed:Number(config.seed),offx:base.map(()=>rng.uniform(0,1000)),offy:base.map(()=>rng.uniform(0,1000)),
    freq:base.map(()=>rng.uniform(.20,1.05)),phase:base.map(()=>rng.uniform(0,1)),
  } : null;
  const heartState = config.theme === "heart" ? base.map(()=>({
    hueJitter:rng.uniform(-.030,.030),satJitter:rng.uniform(.92,1.22),shimmerFreq:rng.uniform(.22,.95),
    phase:rng.random(),fireHue:( [350,0,10,330,315,45][rng.randbelow(6)]/360 + rng.uniform(-.06,.06)+1)%1,
  })) : null;
  const fireworksState = config.theme === "fireworks" ? (() => {
    const baseHue = overrideHsv ? overrideHsv[0] : null;
    const hues = [10,20,35,45,60,330].map((h)=>h/360);
    const fireworks = [];
    for (let index=0;index<Math.max(6,Math.round(config.duration/1.35));index++) {
      const t0=rng.uniform(0,config.duration*.86),x0=rng.uniform(.10,.90),y0=1.08;
      const x1=clamp(x0+rng.uniform(-.22,.22)),y1=rng.uniform(.18,.55);
      const tUp=rng.uniform(.85,1.70),tBurst=rng.uniform(1.55,2.85);
      const hue=baseHue===null
        ? rng.random()<.70?hues[rng.randbelow(hues.length)]:rng.random()
        : fract(baseHue+rng.uniform(-.10,.10));
      const rayCount=rng.randint(14,24),rays=[];
      for(let ray=0;ray<rayCount;ray++) {
        const angle=2*Math.PI*(ray/rayCount)+rng.uniform(-.16,.16);
        rays.push({
          dx:Math.cos(angle),dy:Math.sin(angle),speed:rng.uniform(.33,.72),width:rng.uniform(.007,.014),
          hueOffset:rng.uniform(-.09,.09),phase:rng.uniform(0,1),
        });
      }
      fireworks.push({t0,x0,y0,x1,y1,tUp,tBurst,hue,rays,sparklePhase:rng.uniform(0,1)});
    }
    return fireworks;
  })() : null;
  const hash01 = (value) => fract(Math.sin(value)*43758.5453123);
  const cosineEase = (value) => .5-.5*Math.cos(Math.PI*clamp(value));
  const render = (t) => {
    const theme = config.theme;
    base.forEach(({ nx, ny, color, i }) => {
      let out = color;
      const p = pulse(t, i);
      if (theme === "classic" || theme === "to") {
        out = mix(color, theme === "to" ? config.target : [255, 255, 255], p);
      } else if (theme === "clouds") {
        const seed = cloudSeed, speed = .09, scale = 3.2;
        const sky = mix([145,190,245], [215,238,255], ny);
        const bob = .06 * Math.sin(2 * Math.PI * (.035 * t));
        const x = nx * scale + t * speed, y = ny * scale * .92 + bob;
        const wx = fbm(x * .65 + 11.3, y * .65 + 7.7, seed + 17, 3);
        const wy = fbm(x * .65 + 31.1, y * .65 + 19.9, seed + 29, 3);
        const xw = x + .85 * (wx - .5), yw = y + .85 * (wy - .5);
        const n1 = fbm(xw, yw, seed, 5), n2 = fbm(xw * 1.6 + 23, yw * 1.6 + 41, seed + 101, 4);
        const field = clamp(.62 * n1 + .38 * n2 + .18 * (.55 - ny));
        const cloud = smooth(.58, .78, field), core = smooth(.72, .92, field);
        const shade = clamp(.25 + .55 * (1 - ny));
        let cloudColor = mix([220,226,236], [255,255,255], clamp(.35 + .65 * core));
        cloudColor = mix(cloudColor, [220,226,236], (1 - core) * .35 * shade);
        out = mix(sky, cloudColor, cloud);
      } else if (theme === "gif" && config.gifFrames?.length) {
        const frames=config.gifFrames, position=((t%config.gifDuration)+config.gifDuration)%config.gifDuration;
        let elapsed=0, frame=frames[frames.length-1];
        for (const candidate of frames) { elapsed += candidate.duration; if (position < elapsed) { frame=candidate; break; } }
        const px=Math.round(nx*(frame.width-1)), py=Math.round(ny*(frame.height-1)), offset=(py*frame.width+px)*4;
        const alpha=frame.pixels[offset+3]/255;
        out=Array.from(frame.pixels.slice(offset,offset+3),(channel,index)=>Math.round(channel*alpha+gifBackground[index]*(1-alpha)));
      } else if (theme === "minecraft" && mcPolys) {
        const cfg={amb_base:.02,amb_amp:.03,amb_freq:.030,gl_pulse_w:.80,gl_shim_w:.52,spec_edge0:.36,spec_scale:.72};
        const pm=mcPolys[i], tone=clamp(pm.tone+.05*Math.sin(2*Math.PI*(.06*t+pm.tonePhase)));
        const gl=clamp(cfg.gl_pulse_w*p+cfg.gl_shim_w*shimmer(t,pm.shimmerFreq,pm.shimmerPhase));
        const spec=clamp(smooth(cfg.spec_edge0,1,gl)*cfg.spec_scale);
        const flick=(.5+.5*Math.sin(2*Math.PI*(pm.flickerFreq*t+pm.flickerPhase)))**1.8;
        const scale=(color,factor)=>color.map((channel)=>Math.round(clamp(channel*factor,0,255)));
        let body=scale(pm.base,(.62+.78*tone)*pm.grain*(.90+.22*flick)*(.92+.28*smooth(.20,.95,gl)));
        const shadow=.20+.35*smooth(0,.55,1-tone);
        body=mix(body,scale(pm.lo,((.62+.78*tone)*pm.grain*(.90+.22*flick)*(.92+.28*smooth(.20,.95,gl)))*.92),shadow*.35);
        const amb=cfg.amb_base+cfg.amb_amp*(.5+.5*Math.sin(2*Math.PI*(cfg.amb_freq*t)));
        body=mix(body,scale(pm.hi,(.62+.78*tone)*pm.grain*(.90+.22*flick)*(.92+.28*smooth(.20,.95,gl))*1.02),amb);
        const sparkle=smooth(.35,1,gl)*(.15+.55*flick);
        body=mix(body,scale(pm.alt,(.62+.78*tone)*pm.grain*(.90+.22*flick)*(.92+.28*smooth(.20,.95,gl))*1.04),sparkle*.55);
        body=mix(body,scale(pm.hi,(.62+.78*tone)*pm.grain*(.90+.22*flick)*(.92+.28*smooth(.20,.95,gl))*1.22),spec*(.35+.35*flick));
        if(spec>.85) body=mix(body,[255,255,255],(spec-.85)*.10);
        out=body;
      } else if (theme === "deidee" && deideePolys) {
        const state=deideePolys[i], position=(t+state.phase)/state.segment, k=Math.floor(position);
        out=mix(state.colors[((k%state.colors.length)+state.colors.length)%state.colors.length],
          state.colors[((k+1)%state.colors.length+state.colors.length)%state.colors.length],cosineEase(position-k));
        polys[i].setAttribute("fill-opacity","0.500");
      } else if (theme === "static" && staticPolys) {
        const state=staticPolys[i], position=(t+state.phase)/state.segment, k=Math.floor(position), f=position-k, u=cosineEase(f);
        let value=(1-u)*hash01(config.seed*.001+i*12.9898+k*78.233)+u*hash01(config.seed*.001+i*12.9898+(k+1)*78.233);
        value=clamp((value-.5)*1.85+.5);
        let brightness=clamp((.06+.94*value)*(.95+.05*Math.sin(2*Math.PI*(ny*90+t*1.25))));
        const choice=(1-u)*hash01(config.seed*.002+i*3.11+k*9.73)+u*hash01(config.seed*.002+i*3.11+(k+1)*9.73);
        if(choice<state.colorProbability){
          const h=(1-u)*hash01(config.seed*.003+i*.77+k*2.17)+u*hash01(config.seed*.003+i*.77+(k+1)*2.17);
          const saturation=.55+.45*hash01(config.seed*.004+i*1.33+k*6.19);
          out=hsv(h,saturation,.25+.75*brightness);
        } else { const grey=Math.round(brightness*255); out=[grey,grey,grey]; }
      } else if (theme === "matrix" && matrixState) {
        const s=matrixState, poly=s.polygons[i], col=poly.col,row=poly.row;
        let columnFlicker=.90+.10*Math.sin(2*Math.PI*(s.colFreq[col]*t+s.colPhase[col]));
        let rain=0,head=0;
        for(const drop of s.drops[col]){
          const headPos=fract(drop.phase+drop.speed*t), dist=fract(ny-headPos);
          if(dist>drop.tail) continue;
          const headIntensity=1-smooth(0,drop.head,dist);
          const tailIntensity=Math.exp(-dist/(drop.tail*.35+1e-6));
          const flicker=.78+.22*Math.sin(2*Math.PI*(drop.flickerFreq*t+drop.flickerPhase+row*.031));
          rain=Math.max(rain,drop.strength*Math.max(headIntensity,.70*tailIntensity)*flicker*columnFlicker);
          head=Math.max(head,headIntensity*drop.strength);
        }
        rain=clamp(rain);head=clamp(head);
        const bgValue=.02+.04*(.5+.5*Math.sin(2*Math.PI*(.18*t+nx*1.7+ny*.9)));
        const bg=hsv(120/360,.55,bgValue);
        if(rain<=1e-6) out=bg;
        else {
          const rowStep=(row%6)/5;
          let value=clamp((.02+.10*(.10+.90*rowStep))+.96*rain);
          const saturation=clamp((.78+.22*rain)*poly.sat), hue=fract(120/360+s.colHue[col]+poly.hue-.018*head);
          value=clamp(value*(.88+.12*Math.sin(2*Math.PI*(.9*t+col*.037+row*.011))));
          out=mix(bg,hsv(hue,saturation,value),.90);
          out=mix(out,[255,255,255],clamp(.10*value+.42*head)*.55);
          if(head>.55) out=mix(out,hsv(hue+.08,.55,1),(head-.55)*.25);
        }
      } else if (theme === "champagne" && champagneState) {
        const s=champagneState, {phase,frequency}=s.polygons[i];
        const hue=45/360+.010*Math.sin(2*Math.PI*(.04*t+phase));
        const saturation=.18+.12*(.5+.5*Math.sin(2*Math.PI*(frequency*t+phase)));
        let value=.30+.55*(1-ny)+.06*(shimmer(t,.12+frequency,phase)-.5);
        value=clamp(value);
        let color=hsv(hue,saturation,value),bubble=0,edge=0;
        for(const b of s.bubbles){
          const by=fract(b.y0-b.speed*t), bx=clamp(b.x+b.wobbleAmp*Math.sin(2*Math.PI*(b.wobbleFreq*t+b.wobblePhase)));
          const dx=nx-bx,dy=ny-by, influence=Math.exp(-(dx*dx+dy*dy)/(2.2*Math.max(1e-6,b.radius*b.radius)));
          if(influence>1e-6){
            bubble=Math.max(bubble,influence*b.strength);
            edge=Math.max(edge,Math.exp(-(dx*dx+dy*dy)/(2.2*Math.max(1e-6,(b.radius*.60)**2)))*b.strength);
          }
        }
        bubble=clamp(bubble);edge=clamp(edge);
        if(bubble>0){
          color=mix(color,hsv(200/360,.08,1),.70*bubble);
          color=mix(color,[255,255,255],.55*edge);
          const gate=smooth(.30,.90,edge);
          if(gate>0) color=mix(color,hsv(.10+.20*Math.sin(2*Math.PI*(.06*t+nx)),.55,1),.10*gate);
        }
        out=mix(color,[255,255,255],(.05+.03*(.5+.5*Math.sin(2*Math.PI*(.025*t))))*.08);
      } else if (theme === "camo" && camoState) {
        const s=camoState, polygon=s.polygons[i],phase=polygon.phase,driftX=.020*Math.sin(2*Math.PI*(.035*t+phase)),driftY=.018*Math.cos(2*Math.PI*(.030*t+phase*.7));
        const x=nx*3.2+driftX+polygon.offx*.001,y=ny*3.2+driftY+polygon.offy*.001;
        const macro=fbm(x*.85,y*.85,s.seed+1.7,4),mid=fbm(x*2.10,y*2.10,s.seed+7.9,3),micro=fbm(x*9,y*9,s.seed+13.3,2);
        const field=clamp(.62*macro+.28*mid+.10*micro),thresholds=[.12,.24,.40,.56,.72,.86];
        const palette=["#1b2116","#2f3b2a","#4b5636","#6b6a45","#8a7751","#b2a378","#3c2f20"].map(rgb);
        let camoColor;
        if(field<=thresholds[0]) camoColor=palette[0];
        else if(field>=thresholds[5]) camoColor=palette[6];
        else {
          let k=0;while(k<thresholds.length&&field>thresholds[k]) k++;
          const a=Math.max(0,Math.min(palette.length-2,k)),b=a+1;
          const e0=thresholds[a]??thresholds[5],e1=thresholds[b]??thresholds[5];
          camoColor=mix(palette[a],palette[b],clamp((smooth(e0-.045,e0+.045,field)+smooth(e1-.045,e1+.045,field))*.5));
        }
        let shade=.90+.10*Math.sin(2*Math.PI*(.045*t+nx*2.1+ny*1.6));
        shade*=.94+.06*(.5+.5*Math.sin(2*Math.PI*(.11*t+phase)));
        const grain=(noise(nx*120+t*.35,ny*120+t*.27,s.seed+99.1)-.5)*.10;
        out=mix(camoColor.map((channel)=>Math.round(clamp(channel*(clamp(shade)+grain),0,255))),[255,255,255],(.015+.020*(.5+.5*Math.sin(2*Math.PI*(.030*t))))*.04);
      } else if (theme === "heart" && heartState) {
        const beatPhase=fract(t/2.25);
        const bump=(center,width)=>{const distance=Math.abs(fract(beatPhase-center+.5)-.5);return distance>=width?0:.5+.5*Math.cos(Math.PI*distance/width)};
        const raw=clamp(.04+.50*bump(.16,.11)+bump(.33,.15)+.20*(1-smooth(.34,.98,beatPhase)));
        const beat=clamp(.55*raw+.45*cosineEase(raw)), fit={sx:.8869591029599644,sy:.8276086797135728,cx:0,cy:.024183006535947627};
        const heartValue=(x,y)=>{x=Math.abs(x)*1.12;y=y*1.02+.10;const a=x*x+y*y-1;return a*a*a-x*x*y*y*y};
        const maskAt=(x,y)=>{
          const scaledX=(x*2-1)/fit.sx+fit.cx,scaledY=((1-y)*2-1)/fit.sy+fit.cy;
          const value=heartValue(scaledX/(1+.11*beat),scaledY/(1+.11*beat));
          return [1-smooth(-.026,.026,value),Math.exp(-Math.abs(value)*9.5)];
        };
        let mask=0,glow=0;
        for(const [dx,dy] of [[0,0],[.0026,0],[-.0026,0],[0,.0026],[0,-.0026],[.00182,.00182],[-.00182,.00182],[.00182,-.00182],[-.00182,-.00182]]){
          const sample=maskAt(clamp(nx+dx),clamp(ny+dy));mask+=sample[0]/9;glow+=sample[1]/9;
        }
        mask=clamp(mask);glow=clamp(glow);
        const bgHue=300/360+.010*Math.sin(2*Math.PI*(.03*t+nx*.7));
        const vignette=Math.hypot(nx-.5,ny-.5);
        let bgValue=.05+.07*(1-smooth(.15,.95,vignette))+.02*Math.sin(2*Math.PI*(.05*t+nx*1.1+ny*.6));
        let color=hsv(bgHue,.35,clamp(bgValue));
        const state=heartState[i],baseHue=overrideHsv?overrideHsv[0]:335/360;
        const hue=baseHue+.090*(nx-.5)+.040*Math.sin(2*Math.PI*(.09*t+ny*.9))+state.hueJitter;
        const satBreathe=.85+.30*(.5+.5*Math.sin(2*Math.PI*(.12*t+state.phase)));
        const saturation=clamp((.72+.30*mask+.22*glow)*state.satJitter*satBreathe);
        let value=.18+.46*mask+.34*mask*(.18+.82*beat)+.22*glow*(.30+.70*beat);
        color=mix(color,hsv(hue,saturation,clamp(value)),mask);
        const edge=clamp(glow*(.22+.40*beat));
        color=mix(color,[255,255,255],.40*edge);
        const fireGate=smooth(.35,.92,edge);
        if(fireGate>0) color=mix(color,hsv(state.fireHue+.02*Math.sin(2*Math.PI*(.06*t+nx)),clamp(.65+.35*saturation),1),.18*fireGate);
        let tw=shimmer(t,state.shimmerFreq,state.phase)**1.30*mask**1.55;
        const sparkle=clamp(tw*(.06+.22*beat)+mask**2.2*(.02+.06*beat));
        if(sparkle>0){
          color=mix(color,[255,255,255],sparkle);
          color=mix(color,hsv(state.fireHue+.015*Math.sin(2*Math.PI*(.08*t+ny)),.85,1),.10*sparkle);
        }
        out=mix(color,[255,255,255],(.06+.025*(.5+.5*Math.sin(2*Math.PI*(.025*t))))*.10);
      } else if (theme === "fireworks" && fireworksState) {
        const smoothstep=(a,b,value)=>smooth(a,b,value);
        const mixFloat=(a,b,amount)=>a+(b-a)*clamp(amount);
        const segmentDistance=(px,py,ax,ay,bx,by)=>{
          const abx=bx-ax,aby=by-ay,apx=px-ax,apy=py-ay,d=abx*abx+aby*aby;
          const u=d<=1e-12?0:clamp((apx*abx+apy*aby)/d);
          const dx=px-(ax+u*abx),dy=py-(ay+u*aby);
          return {distance2:dx*dx+dy*dy,along:u};
        };
        const additive=[0,0,0];
        for(const firework of fireworksState) {
          const elapsed=t-firework.t0;
          if(elapsed>=0&&elapsed<=firework.tUp) {
            const u=elapsed/firework.tUp,u2=.25*u+.75*(.5-.5*Math.cos(Math.PI*u));
            const hx=mixFloat(firework.x0,firework.x1,u2),hy=mixFloat(firework.y0,firework.y1,u2);
            const dx=firework.x1-firework.x0,dy=firework.y1-firework.y0,length=Math.hypot(dx,dy)||1;
            const ux=dx/length,uy=dy/length,tx=hx-ux*.26,ty=hy-uy*.26;
            const trailPoint=segmentDistance(nx,ny,tx,ty,hx,hy),sigma=.010;
            const trail=Math.exp(-trailPoint.distance2/(2*sigma*sigma))*(.15+.85*trailPoint.along);
            const head=Math.exp(-((nx-hx)**2+(ny-hy)**2)/(2*(sigma*1.75)**2));
            let intensity=clamp(.85*trail+1.30*head);
            intensity*=.65+.35*Math.sin(2*Math.PI*(6*elapsed+firework.sparklePhase));
            const fireColor=hsv(firework.hue+.02,.95,1),hot=mix(fireColor,[255,255,255],clamp(.55*head+.25*trail));
            for(let channel=0;channel<3;channel++) additive[channel]+=intensity*hot[channel];
          }
          const burstTime=t-(firework.t0+firework.tUp);
          if(burstTime<0||burstTime>firework.tBurst) continue;
          const fade=1-smoothstep(0,firework.tBurst,burstTime),rx=nx-firework.x1,ry=ny-firework.y1;
          const coreRadius=.065+.070*(burstTime/firework.tBurst);
          const glow=Math.exp(-(rx*rx+ry*ry)/(2*coreRadius*coreRadius)),core=fade*.42*glow;
          const coreColor=hsv(firework.hue,.35,1);
          for(let channel=0;channel<3;channel++) additive[channel]+=core*coreColor[channel];
          for(const ray of firework.rays) {
            const rayLength=ray.speed*burstTime;
            if(rayLength<=1e-6) continue;
            const projection=rx*ray.dx+ry*ray.dy;
            if(projection<=0) continue;
            const px=rx-projection*ray.dx,py=ry-projection*ray.dy,perpendicular2=px*px+py*py;
            let body=0;
            if(projection<=rayLength) {
              body=Math.exp(-perpendicular2/(2*ray.width*ray.width))*(.25+.75*(1-projection/rayLength));
            }
            const tip=projection-rayLength;
            const head=Math.exp(-perpendicular2/(2*(ray.width*1.9)**2))*Math.exp(-(tip*tip)/(2*(ray.width*2.8)**2));
            const flicker=.70+.30*Math.sin(2*Math.PI*(7*burstTime+ray.phase+.35*projection));
            const intensity=fade*(.70*body+1.35*head)*flicker;
            if(intensity<=1e-6) continue;
            const fireColor=hsv(firework.hue+ray.hueOffset,.95,1),hot=mix(fireColor,[255,255,255],clamp(.70*head));
            for(let channel=0;channel<3;channel++) additive[channel]+=intensity*hot[channel];
          }
        }
        const bgHue=250/360+.015*Math.sin(2*Math.PI*(.03*t+nx*1.3));
        let background=hsv(bgHue,.50,clamp(.03+.08*(1-ny)**1.35+.01*Math.sin(2*Math.PI*(.06*t+nx*.9+ny*.7))));
        const combined=background.map((channel,index)=>channel+additive[index]);
        const hot= Math.max(...combined)/255,hotGate=smoothstep(.85,1.30,hot);
        if(hotGate>0) for(let channel=0;channel<3;channel++) combined[channel]=mixFloat(combined[channel],255,.40*hotGate);
        out=combined.map((channel)=>Math.round(clamp(channel,0,255)));
        const ambient=.05+.03*(.5+.5*Math.sin(2*Math.PI*(.025*t)));
        out=mix(out,[255,255,255],ambient*.04);
      } else if (theme === "nuke" && nukeState) {
        const s=nukeState,tn=clamp(t/config.duration),ox=.50,oy=.86;
        const flash=clamp(Math.exp(-(((tn-.035)/.035)**2)));
        const coreGrow=smooth(.02,.22,tn),coreR=.055+.28*coreGrow,coreY=oy-(.03+.33*smooth(.06,.55,tn));
        const capRise=smooth(.12,.80,tn),capY=oy-(.14+.58*capRise),capRx=.10+.50*smooth(.15,.78,tn),capRy=.07+.22*smooth(.15,.70,tn);
        const stemBuild=smooth(.10,.55,tn),stemR=.030+.080*stemBuild,heatDecay=1-smooth(.10,.82,tn);
        const smokeMul=smooth(.10,.42,tn)*(1-.55*smooth(.72,1,tn));
        const waveT=smooth(.03,.30,tn)*(1-smooth(.30,.62,tn)),waveR=.02+1.10*smooth(.03,.42,tn),waveW=.010+.010*(1-smooth(.03,.42,tn));
        const n0=fbm(nx*3+s.offx[i]*.001+.06*Math.sin(2*Math.PI*(.030*t+s.phase[i])),
          ny*3+s.offy[i]*.001-.08*(.5+.5*Math.sin(2*Math.PI*(.022*t+s.phase[i]*.7))),s.seed+7.1,4);
        const n2=clamp((n0-.5)*1.35+.5);
        const ellipse=(dx,dy,rx,ry,edge)=>{const q=Math.sqrt(dx*dx/(rx*rx)+dy*dy/(ry*ry));return clamp(1-smooth(1,1+edge,q))};
        const core=ellipse(nx-ox,ny-coreY,coreR*(1.05+.22*(n2-.5)),coreR*(.92+.22*(.5-(n2-.5))),.12);
        const cap=ellipse(nx-ox,ny-capY,capRx*(.92+.24*n2),capRy*(.92+.28*(1-n2)),.14);
        const xNorm=Math.abs(nx-ox)/(stemR*(.85+.40*n2)),stem=clamp((1-smooth(1,1.22,xNorm))*smooth(capY-.06,capY+.02,ny)*(1-smooth(oy+.02,oy+.14,ny)));
        const plume=Math.max(core,cap,stem),flick=.85+.15*Math.sin(2*Math.PI*(s.freq[i]*t+s.phase[i]));
        const heat=clamp((1.15*core+.85*stem+.75*cap)*heatDecay*flick);
        let smoke=clamp(smokeMul*(1.10*cap+.75*stem+.25*(plume-core))*(.55+.95*n2));
        let dust=clamp(smooth(oy-.02,oy+.20,ny)*smooth(.08,.30,tn)*smooth(0,.45,Math.abs(nx-ox))*(.55+.75*n2));
        const d0=Math.hypot(nx-ox,ny-oy),glowR=.18+.36*smooth(.02,.25,tn);
        let color=hsv(215/360,.70,clamp(.02+.16*(1-ny)**2+.02*Math.sin(2*Math.PI*(.03*t+nx*.7+ny*.23))));
        const add=(a,b,amount)=>a.map((channel,index)=>Math.round(clamp(channel+b[index]*clamp(amount),0,255)));
        color=add(color,[255,190,95],.35*Math.exp(-d0*d0/(2*glowR*glowR))*clamp(.25+.90*heatDecay+.85*flash));
        let fire=mix(mix(mix([205,65,25],[255,155,55],smooth(.10,.35,heat)),[255,240,190],smooth(.35,.70,heat)),[255,255,255],smooth(.78,1,heat));
        let smokeColor=mix([18,17,16],[96,84,70],clamp(.35+.45*(1-ny)+.25*n2));
        smokeColor=mix(smokeColor,[90,60,35],.45*dust);
        color=add(color,fire,.95*heat);
        if(smoke>0) color=mix(color,smokeColor,.90*smoke);
        if(dust>0) color=mix(color,smokeColor,.55*dust);
        if(flash>1e-4) color=mix(color,[255,255,255],.65*flash*Math.exp(-d0*d0/(2*.2*.2)));
        if(waveT>1e-4){
          const distance=d0,wave=Math.exp(-.5*((distance-waveR)/waveW)**2)*waveT*smooth(oy-.08,oy+.12,ny);
          if(wave>0){color=add(color,[255,240,190],.35*wave);color=mix(color,[255,255,255],.55*wave);}
        }
        out=color;
      } else if (material) {
        const cfg = material, ph = materialPolys[i];
        if (theme === "diamond") {
          const tone = clamp(ph.tone + .08 * Math.sin(2 * Math.PI * (.06 * t + ph.tonePhase)));
          const glint = clamp(cfg.gl_pulse_w * p + cfg.gl_shim_w * shimmer(t, ph.shimmerFreq, ph.shimmerPhase));
          const spec = clamp(smooth(cfg.spec_edge0, 1, glint) * cfg.spec_scale);
          const grey = mix([6,6,8], [255,255,255], tone);
          let body = mix(grey, [255,255,255], ambient(cfg,t));
          if (ph.fireEnabled) {
            const gate = smooth(cfg.fire_gate0, 1, glint);
            const hue = fract(ph.fireHue + cfg.fire_hue_drift_amp * Math.sin(2 * Math.PI * (cfg.fire_hue_drift_freq * t + ph.fireHuePhase)));
            const saturation=clamp((ph.fireSatBase+(ph.fireSatPeak-ph.fireSatBase)*gate)*ph.fireSatMul);
            const fire = mix(hsv(hue,saturation,1),[255,255,255],ph.fireWhiteMix);
            body = mix(body,fire,spec);
          } else body = mix(body,[255,255,255],spec);
          out = body;
        } else {
          const tone = clamp(ph.tone + .05 * Math.sin(2 * Math.PI * (.06*t + ph.tonePhase)));
          const shim = shimmer(t,ph.shimmerFreq,ph.shimmerPhase);
          const gl = clamp(cfg.gl_pulse_w*p + cfg.gl_shim_w*shim);
          const spec = clamp(smooth(cfg.spec_edge0,1,gl)*cfg.spec_scale);
          const hue = fract(ph.bodyHue + cfg.hue_tone_amp*(tone-.5) + cfg.hue_shimmer_amp*(shim-.5));
          let value = cfg.body_v_min+(cfg.body_v_max-cfg.body_v_min)*(tone**cfg.body_v_gamma);
          value = clamp(value+cfg.val_shimmer_amp*(shim-.5));
          const saturation = clamp(ph.bodySat*cfg.body_sat_mul*(1+cfg.sat_dark_boost*(1-tone)));
          let body = mix(hsv(hue,saturation,value),[255,255,255],ambient(cfg,t));
          if (ph.fireEnabled) {
            const gate = smooth(cfg.fire_gate0,1,gl);
            const fireHue = fract(ph.fireHue+cfg.fire_hue_drift_amp*Math.sin(2*Math.PI*(cfg.fire_hue_drift_freq*t+ph.fireHuePhase)));
            const fireSat = clamp((ph.fireSatBase+(ph.fireSatPeak-ph.fireSatBase)*gate)*ph.fireSatMul);
            const fire = mix(hsv(fireHue,fireSat,1),[255,255,255],ph.fireWhiteMix);
            body = mix(body,fire,clamp(smooth(cfg.spec_edge0,1,gl)*cfg.spec_scale));
          } else {
            const [bodyHue,bodySat] = rgbToHsv(body);
            const sheen = mix(hsv(bodyHue+cfg.sheen_hue_shift+.010*(shim-.5),clamp(bodySat*(1+cfg.sheen_sat_boost)),1),[255,255,255],cfg.sheen_mix);
            body = mix(body,sheen,spec);
          }
          out = body;
        }
      } else if (theme === "matrix") {
        const head = fract(hash(Math.floor(nx * 20), 5) + t * (.12 + hash(i, 4) * .2));
        const dist = fract(ny - head);
        const intensity = dist < .05 ? 1 : dist < .35 ? (1 - (dist - .05) / .3) ** 2 : .025;
        out = hsv(.333, .9, .04 + .96 * intensity);
      } else if (theme === "camo" || theme === "clouds") {
        const n = noise(nx * (theme === "camo" ? 8 : 4) + t * .04, ny * (theme === "camo" ? 8 : 4) - t * .03);
        const palette = theme === "camo" ? [[32,47,27],[87,95,52],[154,140,87],[49,64,42]] : [[25,78,155],[85,158,220],[225,238,250],[70,114,180]];
        const k = Math.floor(n * palette.length) % palette.length;
        out = mix(palette[k], palette[(k + 1) % palette.length], fract(n * palette.length));
      } else if (theme === "heart") {
        const x = Math.abs((nx - .5) * 2) * 1.12, y = (1 - ny) * 2 - 1 + .1;
        const a = x*x + y*y - 1, inside = 1 - smooth(-.035, .035, a*a*a - x*x*y*y*y);
        const beat = .5 + .5 * Math.sin(t * 2.8);
        out = mix([20,5,28], hsv(.94 + nx * .04, .8, .25 + .7 * inside * beat), inside);
      } else if (theme === "champagne") {
        out = hsv(.125, .45, .3 + .5 * (1 - ny) + .1 * Math.sin(t + i));
        const bx = fract(hash(i, 12) + t * .04), by = fract(hash(i, 13) - t * (.08 + hash(i, 14) * .04));
        if (Math.hypot(nx - bx, ny - by) < .07) out = mix(out, [255,255,255], .8);
      } else if (theme === "deidee") {
        const palette = [[239,55,95],[255,207,62],[40,182,143],[67,111,231],[176,72,214]];
        const pos = t * .35 + hash(i, 15) * palette.length, k = Math.floor(pos) % palette.length;
        out = mix(palette[k], palette[(k + 1) % palette.length], .5 - .5 * Math.cos(Math.PI * fract(pos)));
      } else if (theme === "static") {
        const val = .08 + .92 * hash(i, Math.floor(t * 12));
        out = [val * 255, val * 255, val * 255];
      } else if (theme === "minecraft") {
        const glint = .86 + .14 * Math.sin(2 * Math.PI * (t * .18 + hash(i, 16)));
        out = mix(color.map((c) => c * glint), [255,255,255], .2 * p);
      } else if (theme === "fireworks") {
        const age = fract(t * .16 + hash(Math.floor(nx * 7 + ny * 11), 18));
        const d = Math.hypot(nx - (.15 + hash(i,19) * .7), ny - (.15 + hash(i,20) * .55));
        const ring = Math.exp(-((d - age * .42) ** 2) / .002) * (1 - age);
        out = mix([5,10,28], hsv(hash(i,21), .9, 1), ring);
      } else if (theme === "nuke") {
        const tn = clamp(t / config.duration);
        const d = Math.hypot(nx - .5, ny - .78);
        const plume = Math.exp(-((d - (.06 + tn * .42)) ** 2) / (.025 + tn * .03)) * (1 - tn * .45);
        out = mix([8,18,45], mix([255,73,20], [255,235,160], clamp(plume)), clamp(plume));
      }
      polys[i].setAttribute("fill", hex(out));
    });
  };

  let frameId = 0, startAt = null, pausedAt = 0;
  const controller = {
    frame(t) { render(((t % config.duration) + config.duration) % config.duration); },
    start() {
      if (frameId) return;
      const tick = (now) => {
        if (startAt === null) startAt = now - pausedAt * 1000;
        const t = ((now - startAt) / 1000) % config.duration;
        controller.frame(t);
        pausedAt = t;
        frameId = requestAnimationFrame(tick);
      };
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) frameId = requestAnimationFrame(tick);
      return controller;
    },
    stop() { if (frameId) cancelAnimationFrame(frameId); frameId = 0; },
    pause() { controller.stop(); },
    restart() { controller.stop(); startAt = null; pausedAt = 0; controller.frame(0); controller.start(); },
    destroy() {
      controller.stop();
      polys.forEach((poly, i) => {
        if (originalFills[i] === null) poly.removeAttribute("fill");
        else poly.setAttribute("fill", originalFills[i]);
      });
    },
  };
  controller.frame(0);
  return controller;
}

function safeSvg(source) {
  const parsed = new DOMParser().parseFromString(source, "image/svg+xml");
  if (parsed.querySelector("parsererror") || parsed.documentElement.localName !== "svg") {
    throw new Error("The selected file is not a valid SVG document.");
  }
  parsed.querySelectorAll("script,foreignObject,iframe,object,embed,style").forEach((node) => node.remove());
  [parsed.documentElement, ...parsed.querySelectorAll("*")].forEach((node) => {
    Array.from(node.attributes).forEach((attr) => {
      const name = attr.name.toLowerCase();
      if (name.startsWith("on")) node.removeAttribute(attr.name);
      if ((name === "href" || name.endsWith(":href")) && !attr.value.startsWith("#") && !attr.value.startsWith("data:image/")) node.removeAttribute(attr.name);
      if (name === "style" && /url\s*\(/i.test(attr.value)) node.removeAttribute(attr.name);
      if (/url\s*\(\s*(['"]?)(?!#)/i.test(attr.value)) node.removeAttribute(attr.name);
    });
  });
  return document.importNode(parsed.documentElement, true);
}

async function decodeTexture(file) {
  const bitmap = await createImageBitmap(file);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 16;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.imageSmoothingEnabled = false;
  context.drawImage(bitmap, 0, 0, 16, 16);
  bitmap.close();
  return { width: 16, height: 16, pixels: context.getImageData(0, 0, 16, 16).data };
}

async function decodeGif(file) {
  if (typeof ImageDecoder === "undefined") throw new Error("Animated GIF upload needs a browser with WebCodecs ImageDecoder support.");
  const decoder = new ImageDecoder({ data: await file.arrayBuffer(), type: "image/gif" });
  await decoder.tracks.ready;
  const track = decoder.tracks.selectedTrack;
  if (!track || track.frameCount < 1) throw new Error("The GIF contains no decodable frames.");
  if (track.frameCount > 300) throw new Error("The GIF has more than 300 frames; reduce it before uploading.");
  const frames = [];
  let totalDuration = 0;
  const pixelsPerFrame = 500000 / track.frameCount;
  for (let index = 0; index < track.frameCount; index++) {
    const { image } = await decoder.decode({ frameIndex: index });
    const scale = Math.min(1,720/Math.max(image.displayWidth,image.displayHeight),Math.sqrt(pixelsPerFrame/(image.displayWidth*image.displayHeight)));
    const width = Math.max(1,Math.round(image.displayWidth*scale)), height = Math.max(1,Math.round(image.displayHeight*scale));
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d", { willReadFrequently: true }).drawImage(image, 0, 0, width, height);
    const duration = Math.max(1, image.duration || 100000) / 1000000;
    const pixels = canvas.getContext("2d").getImageData(0, 0, width, height).data;
    frames.push({ width, height, duration, pixels });
    totalDuration += duration;
    image.close();
  }
  decoder.close();
  return { frames, duration: totalDuration };
}

const $ = (id) => document.getElementById(id);
const themeSelect = $("theme");
themes.forEach(([value, label]) => themeSelect.add(new Option(label, value)));
let sourceSvg = null, currentSvg = null, animation = null;
let minecraftTexture = null, gifSource = null;

function configFromForm() {
  return {
    theme: themeSelect.value,
    seed: Number.parseInt($("seed").value, 10) || 0,
    duration: Math.max(1, Math.min(120, Number($("duration").value) || 12)),
    color: $("use-color").checked ? $("color").value : null,
    target: rgb($("target").value),
    background: $("background-mode").value === "none" ? null : $("background").value,
    minecraftTexture,
    gifFrames: gifSource?.frames || null,
    gifDuration: gifSource?.duration || 0,
  };
}

function refresh() {
  if (!sourceSvg) return;
  animation?.destroy();
  const preview = $("preview");
  preview.replaceChildren();
  currentSvg = sourceSvg.cloneNode(true);
  currentSvg.style.maxWidth = "100%";
  currentSvg.style.maxHeight = "72vh";
  preview.append(currentSvg);
  try {
    animation = browserAnimationRuntime(currentSvg, configFromForm());
    animation.start();
    $("status").textContent = `Playing ${currentSvg.querySelectorAll("polygon").length} polygons · ${themeSelect.selectedOptions[0].text}`;
  } catch (error) {
    $("status").textContent = error.message;
  }
}

function parseCharacters(value) {
  const tokens=value.trim().split(/\s+/);
  if(tokens.length>1&&tokens.every((token)=>/^(?:u\+?[0-9a-f]{1,6}|[0-9a-f]{4,6})$/i.test(token))) {
    return tokens.map((token)=>{
      const digits=token.replace(/^u\+?/i,"");
      const codepoint=Number.parseInt(digits,16);
      if(codepoint>0x10ffff||codepoint<0||codepoint>=0xd800&&codepoint<=0xdfff) throw new Error(`Invalid Unicode code point: ${token}`);
      return String.fromCodePoint(codepoint);
    });
  }
  return Array.from(value);
}

async function buildCharacterGrid(chars, gridSize, gapFlag) {
  const prefix=$("inverse").checked?"inverse":"character";
  const glyphs=await Promise.all(chars.map(async(char)=>{
    const codepoint=char.codePointAt(0).toString(16).padStart(4,"0");
    const response=await fetch(`../src/${prefix}-u${codepoint}.svg`);
    if(!response.ok) throw new Error(`No ${prefix} SVG found for U+${codepoint.toUpperCase()}.`);
    const svg=safeSvg(await response.text());
    const numbers=(svg.getAttribute("viewBox")||"0 0 240 240").match(/[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?/g)?.map(Number)||[];
    const viewBox=numbers.length===4?numbers:[0,0,240,240];
    return {svg,viewBox};
  }));
  const maxWidth=Math.max(...glyphs.map(({viewBox})=>viewBox[2]));
  const maxHeight=Math.max(...glyphs.map(({viewBox})=>viewBox[3]));
  const gapX=gapFlag?maxWidth/8:0,gapY=gapFlag?maxHeight/8:0,padX=gapX,padY=gapY;
  const width=gridSize*maxWidth+(gridSize-1)*gapX+2*padX;
  const height=gridSize*maxHeight+(gridSize-1)*gapY+2*padY;
  const svg=document.createElementNS(SVG_NS,"svg");
  svg.setAttribute("viewBox",`0 0 ${width} ${height}`);
  for(let index=0;index<glyphs.length;index++) {
    const {svg:glyph,viewBox:[minX,minY,glyphWidth,glyphHeight]}=glyphs[index];
    glyph.querySelectorAll("rect").forEach((rect)=>{
      if(Number(rect.getAttribute("x")||0)===0&&Number(rect.getAttribute("y")||0)===0
        &&Number(rect.getAttribute("width"))===glyphWidth&&Number(rect.getAttribute("height"))===glyphHeight
        &&["#fff","#ffffff","white"].includes((rect.getAttribute("fill")||"").toLowerCase())) rect.remove();
    });
    const cellX=padX+(index%gridSize)*(maxWidth+gapX),cellY=padY+Math.floor(index/gridSize)*(maxHeight+gapY);
    const group=document.createElementNS(SVG_NS,"g");
    group.setAttribute("data-glyph-index",String(index+1));
    group.setAttribute("transform",`translate(${cellX+(maxWidth-glyphWidth)/2-minX},${cellY+(maxHeight-glyphHeight)/2-minY})`);
    for(const child of Array.from(glyph.children)) group.append(document.importNode(child,true));
    svg.append(group);
  }
  return svg;
}

async function loadCharacter() {
  const gridSize=Number($("layout").value),chars=parseCharacters($("character").value);
  const required=gridSize===1?1:gridSize*gridSize;
  if(chars.length!==required) throw new Error(gridSize===1?"Enter exactly one character.":`Enter exactly ${required} characters for the ${gridSize} × ${gridSize} matrix.`);
  if(chars.some((char)=>char.length===0)) throw new Error("Enter valid Unicode characters.");
  if(gridSize>1) {
    sourceSvg=await buildCharacterGrid(chars,gridSize,Number($("gap").value));
    refresh();
    return;
  }
  const codepoint = chars[0].codePointAt(0).toString(16).padStart(4, "0");
  const prefix = $("inverse").checked ? "inverse" : "character";
  const response = await fetch(`../src/${prefix}-u${codepoint}.svg`);
  if (!response.ok) throw new Error(`No ${prefix} SVG found for U+${codepoint.toUpperCase()}.`);
  sourceSvg = safeSvg(await response.text());
  refresh();
}

function showError(error) { $("status").textContent = error.message; }

$("character").addEventListener("change", () => loadCharacter().catch(showError));
$("inverse").addEventListener("change", () => loadCharacter().catch(showError));
$("layout").addEventListener("change", () => {
  $("gap-control").hidden=Number($("layout").value)===1;
  loadCharacter().catch(showError);
});
$("gap").addEventListener("change", () => loadCharacter().catch(showError));
$("svg-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    sourceSvg = safeSvg(await file.text());
    refresh();
  } catch (error) { showError(error); }
});
 $("minecraft-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try { minecraftTexture = await decodeTexture(file); refresh(); }
  catch (error) { showError(error); }
});
$("gif-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try { gifSource = await decodeGif(file); refresh(); }
  catch (error) { showError(error); }
});
$("background-mode").addEventListener("change", () => {
  $("background-color-control").hidden=$("background-mode").value==="none";
  refresh();
});
[themeSelect, $("use-color"), $("color"), $("target"), $("background"), $("duration"), $("seed")].forEach((node) => node.addEventListener("change", refresh));
$("pause").addEventListener("click", () => {
  if (!animation) return;
  if ($("pause").textContent === "Pause") {
    animation.pause();
    $("pause").textContent = "Resume";
  } else {
    animation.start();
    $("pause").textContent = "Pause";
  }
});
$("restart").addEventListener("click", () => animation?.restart());

$("download-svg").addEventListener("click", () => {
  if (!currentSvg) return;
  const copy = currentSvg.cloneNode(true);
  const script = document.createElementNS(SVG_NS, "script");
  script.setAttribute("type", "application/ecmascript");
  const serializable = (value) => {
    if (value instanceof Uint8ClampedArray || value instanceof Uint8Array) return Array.from(value);
    if (Array.isArray(value)) return value.map(serializable);
    if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([key, child]) => [key, serializable(child)]));
    return value;
  };
  const code = `const SVG_NS=${JSON.stringify(SVG_NS)};const materialConfig=${JSON.stringify(materialConfig)};const PythonRandom=${PythonRandom.toString()};(${browserAnimationRuntime.toString()})(document.currentScript.ownerSVGElement,${JSON.stringify(serializable(configFromForm()))}).start();`;
  script.textContent = code;
  copy.append(script);
  const blob = new Blob([new XMLSerializer().serializeToString(copy)], { type: "image/svg+xml;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "mmxx-animation.svg";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
});

$("download-png").addEventListener("click", async () => {
  if (!currentSvg) return;
  const image = new Image();
  const pngSvg = currentSvg.cloneNode(true);
  const box = (pngSvg.getAttribute("viewBox") || "0 0 720 720").split(/[ ,]+/).map(Number);
  const width = Math.max(1, Math.round(box[2] || 720));
  const height = Math.max(1, Math.round(box[3] || 720));
  pngSvg.setAttribute("width", String(width));
  pngSvg.setAttribute("height", String(height));
  const blob = new Blob([new XMLSerializer().serializeToString(pngSvg)], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  image.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext("2d");
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((png) => {
      if (!png) { showError(new Error("Could not export this SVG as PNG.")); URL.revokeObjectURL(url); return; }
      const link = document.createElement("a");
      link.href = URL.createObjectURL(png);
      link.download = "mmxx-frame.png";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      URL.revokeObjectURL(url);
    });
  };
  image.onerror = () => { showError(new Error("Could not render this SVG as PNG.")); URL.revokeObjectURL(url); };
  image.src = url;
});

$("gap-control").hidden=Number($("layout").value)===1;
loadCharacter().catch(showError);

export { PythonRandom };
