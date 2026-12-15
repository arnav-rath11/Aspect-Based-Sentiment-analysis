// Generates the PWA icons (192, 512, maskable 512, apple-touch 180) from an SVG. Run: npm run icons
import sharp from "sharp";
import { mkdirSync } from "node:fs";

const bars = (pad) => `
  <rect x="${pad + 118}" y="${pad + 270}" width="64" height="124" rx="16" fill="#38bdf8"/>
  <rect x="${pad + 224}" y="${pad + 200}" width="64" height="194" rx="16" fill="#34d399"/>
  <rect x="${pad + 330}" y="${pad + 120}" width="64" height="274" rx="16" fill="#a78bfa"/>`;

const svg = (maskable) => `
<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
  <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#0f172a"/><stop offset="1" stop-color="#1e1b4b"/></linearGradient></defs>
  <rect width="512" height="512" rx="${maskable ? 0 : 112}" fill="url(#g)"/>
  <g transform="translate(${maskable ? 0 : 0},0)">${bars(maskable ? 0 : 0)}</g>
</svg>`;

mkdirSync("public/icons", { recursive: true });
const jobs = [
  ["icon-192.png", 192, false],
  ["icon-512.png", 512, false],
  ["icon-maskable-512.png", 512, true],
  ["apple-touch-icon.png", 180, true],
];
for (const [name, size, maskable] of jobs) {
  await sharp(Buffer.from(svg(maskable))).resize(size, size).png().toFile(`public/icons/${name}`);
  console.log("wrote public/icons/" + name);
}
