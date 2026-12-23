# MMXX

Constructivist typeface.

## Letter Sample

![](src/sheet.svg)

## Web Fonts

```css
@font-face {
  font-family: "MMXX";
  src:
    url("https://hetcdn.nl/fonts/mmxx.woff2") format("woff2"),
    url("https://hetcdn.nl/fonts/mmxx.woff") format("woff"),
    url("https://hetcdn.nl/fonts/mmxx.ttf") format("truetype");
  font-weight: 400;
  font-style: normal;
  font-display: swap;
}

:root {
    --font-mmxx: "MMXX", system-ui, sans-serif;
}

.font--mmxx {
    font-family: var(--font-mmxx);
    font-variant-ligatures: none;
}
```

### CDN

```html
<link rel="stylesheet" href="https://hetcdn.nl/fonts/mmxx.css">
```

## Logo

![Logo](src/logo.svg)

## Tools

### Generate Video

```bash
# default: NO animation (static video)
python tools/generate-video.py --char=a

# animate toward white (default)
python tools/generate-video.py --char=a --to

# animate toward yellow
python tools/generate-video.py --char=a --to=yellow

# apply clouds theme
python tools/generate-video.py --chars=test --theme=clouds

# apply a theme only to the 2nd character (e in "test")
python tools/generate-video.py --chars=test --theme=matrix --only=2

# apply only to multiple characters (2nd and 4th)
python tools/generate-video.py --chars=test --theme=valentines --only=2,4

# Skip one glyph (keep original for glyph 2)
python tools/generate-video.py --chars=test --theme=classic --colors red - blue pink

# Export first frame as PNG
python tools/generate-video.py --chars=test --theme=clouds --png=0
```

### Browser Generator

Serve the repository root over HTTP and open `tools/video-generator.html` to preview
and export an animated SVG or PNG frame without installing the Python video tools.
The browser generator includes client-side variants of the procedural themes and
defaults to a 2×2 `mmxx` matrix and supports 2×2 through 5×5 character matrices,
with a transparent background option. Use its SVG upload control for custom
polygon SVGs. It also accepts a Minecraft texture image or an animated GIF (in
browsers with WebCodecs `ImageDecoder` support). Use the Python CLI when exact
Python-rendered output is required, or for MP4/WebM rendering.

The seasonal `christmas` theme is available in both the browser generator and
Python CLI (`--theme=christmas`).
