const themes = [
  ["none", "No animation"], ["classic", "Classic glints"], ["to", "Pulse to target color"],
  ["diamond", "Diamond"], ["silver", "Silver"], ["gold", "Gold"], ["bronze", "Bronze"],
  ["ruby", "Ruby"], ["jade", "Jade"], ["sapphire", "Sapphire"], ["emerald", "Emerald"],
  ["rainbow", "Rainbow"], ["fire", "Fire"], ["ice", "Ice"], ["valentines", "Valentines"],
  ["snow", "Snow"], ["clouds", "Clouds"], ["minecraft", "Minecraft"], ["deidee", "Deidee"],
  ["heart", "Heart"], ["static", "Static"], ["matrix", "Matrix"], ["champagne", "Champagne"],
  ["camo", "Camo"], ["fireworks", "Fireworks"], ["nuke", "Nuke"],
];

const SVG_NS = "http://www.w3.org/2000/svg";
const rgb = (hex) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));

export function browserAnimationRuntime(svg, config) {
  const polys = Array.from(svg.querySelectorAll("polygon"));
  if (!polys.length) throw new Error("The SVG must contain at least one polygon.");
  const viewBox = (svg.getAttribute("viewBox") || "0 0 240 240").split(/[ ,]+/).map(Number);
  const [vx, vy, vw, vh] = viewBox.length === 4 && viewBox.every(Number.isFinite) ? viewBox : [0, 0, 240, 240];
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
  const noise = (x, y) => {
    const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
    const h = (a, b) => fract(Math.sin(a * 127.1 + b * 311.7 + config.seed * 74.7) * 43758.5453);
    const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
    const top = h(ix, iy) * (1 - u) + h(ix + 1, iy) * u;
    const bottom = h(ix, iy + 1) * (1 - u) + h(ix + 1, iy + 1) * u;
    return top * (1 - v) + bottom * v;
  };
  const base = polys.map((poly, i) => {
    const box = poly.getBBox();
    const nx = clamp(((box.x + box.width / 2) - vx) / (vw || 1));
    const ny = clamp(((box.y + box.height / 2) - vy) / (vh || 1));
    context.fillStyle = config.color || getComputedStyle(poly).fill || "#000";
    context.fillRect(0, 0, 1, 1);
    const parsed = context.getImageData(0, 0, 1, 1).data;
    return { nx, ny, color: [parsed[0], parsed[1], parsed[2]], i };
  });
  const originalFills = polys.map((poly) => poly.getAttribute("fill"));
  if (config.background) {
    let background = svg.querySelector(":scope > rect");
    if (!background) {
      background = document.createElementNS(SVG_NS, "rect");
      svg.insertBefore(background, svg.firstChild);
    }
    background.setAttribute("x", String(vx));
    background.setAttribute("y", String(vy));
    background.setAttribute("width", String(vw));
    background.setAttribute("height", String(vh));
    background.setAttribute("fill", config.background);
  }

  const pulse = (t, i) => {
    let strength = 0;
    for (let p = 0; p < 4; p++) {
      const center = hash(i, p * 3) * config.duration;
      const half = 0.3 + hash(i, p * 3 + 1) * 0.8;
      const amp = 0.5 + hash(i, p * 3 + 2) * 0.5;
      const d = Math.abs(t - center) / half;
      if (d < 1) strength = Math.max(strength, amp * (0.5 + 0.5 * Math.cos(Math.PI * d)));
    }
    return strength;
  };
  const materialHue = { silver: .58, gold: .125, bronze: .08, ruby: .97, jade: .40, sapphire: .61, emerald: .39, fire: .04, ice: .57, valentines: .93, snow: .57, diamond: .56 };
  const render = (t) => {
    const theme = config.theme;
    base.forEach(({ nx, ny, color, i }) => {
      let out = color;
      const p = pulse(t, i);
      if (theme === "classic" || theme === "to") {
        out = mix(color, theme === "to" ? config.target : [255, 255, 255], p);
      } else if (materialHue[theme] !== undefined || theme === "rainbow") {
        const hue = theme === "rainbow" ? fract(nx * .75 + ny * .35 + t * .035) : materialHue[theme];
        const shimmer = .5 + .5 * Math.sin((t * .72 + hash(i, 8)) * Math.PI * 2);
        const v = theme === "diamond" || theme === "snow" || theme === "silver" ? .3 + .65 * (1 - ny) : .35 + .5 * hash(i, 9);
        out = hsv(hue + .012 * Math.sin(t + i), theme === "snow" || theme === "diamond" ? .12 : .78, clamp(v + shimmer * .12 + p * .3));
        out = mix(out, [255,255,255], .2 * p);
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

const $ = (id) => document.getElementById(id);
const themeSelect = $("theme");
themes.forEach(([value, label]) => themeSelect.add(new Option(label, value)));
let sourceSvg = null, currentSvg = null, animation = null;

function configFromForm() {
  return {
    theme: themeSelect.value,
    seed: Number.parseInt($("seed").value, 10) || 0,
    duration: Math.max(1, Math.min(120, Number($("duration").value) || 12)),
    color: $("use-color").checked ? $("color").value : null,
    target: rgb($("target").value),
    background: $("background").value,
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

async function loadCharacter() {
  const chars = Array.from($("character").value);
  if (chars.length !== 1 || !chars[0]) throw new Error("Enter exactly one character.");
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
$("svg-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (!file) return;
  try {
    sourceSvg = safeSvg(await file.text());
    refresh();
  } catch (error) { showError(error); }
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
  const code = `(${browserAnimationRuntime.toString()})(document.currentScript.ownerSVGElement,${JSON.stringify(configFromForm())}).start();`;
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

loadCharacter().catch(showError);
