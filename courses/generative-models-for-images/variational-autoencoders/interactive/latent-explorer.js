/* Chapter 3: the latent explorer. Two equal squares, the plane of codes of a VAE with k = 2 and the image of the chosen
   code. The decoder (2 -> 256 -> 512 -> 784) runs in the browser. Each digit has a pale outline that darkens while the
   code is inside it. Weights: decoder.bin (int8 with per-row float16 scales), decoder.json, codes.json, all written by
   _dev/figures/vae_lab.py export. Static version: figures/latent-map.png. */
import { svg, html, scale, tex } from "/assets/js/figures.js";

function half(u) {
	const sign = u & 0x8000 ? -1 : 1, e = (u >> 10) & 0x1f, f = u & 0x3ff;
	if (e === 0) return sign * 2 ** -14 * (f / 1024);
	if (e === 31) return f ? NaN : sign * Infinity;
	return sign * 2 ** (e - 15) * (1 + f / 1024);
}

// Decode the int8 weights into float32 layers {W (out x in, row-major), b, n, m}
function layers(buffer, meta) {
	const view = new DataView(buffer);
	return meta.layers.map((L) => {
		const W = new Float32Array(L.out * L.in), b = new Float32Array(L.out);
		for (let r = 0; r < L.out; r++) {
			const s = half(view.getUint16(L.scales + 2 * r, true));
			for (let c = 0; c < L.in; c++) {
				W[r * L.in + c] = view.getInt8(L.weights + r * L.in + c) * s;
			}
			b[r] = half(view.getUint16(L.bias + 2 * r, true));
		}
		return { W, b, n: L.out, m: L.in };
	});
}

function decode(net, z) {
	let h = Float32Array.from(z);
	net.forEach((L, k) => {
		const out = new Float32Array(L.n);
		for (let r = 0; r < L.n; r++) {
			let acc = L.b[r];
			const row = r * L.m;
			for (let c = 0; c < L.m; c++) {
				acc += L.W[row + c] * h[c];
			}
			out[r] = k < net.length - 1 ? Math.max(acc, 0) : 1 / (1 + Math.exp(-acc));
		}
		h = out;
	});
	return h;
}

export default async function mount(root) {
	const base = import.meta.url;
	const [meta, buffer, codes] = await Promise.all([
		fetch(new URL("decoder.json", base)).then((r) => r.json()),
		fetch(new URL("decoder.bin", base)).then((r) => r.arrayBuffer()),
		fetch(new URL("codes.json", base)).then((r) => r.json()),
	]);
	const net = layers(buffer, meta);

	// Latent plane: [-3.2, 3.2]^2, with the circle that holds 95% of the codes of the prior N(0, I)
	const S = 320;
	const x = scale(-3.2, 3.2, 8, S - 8);
	const y = scale(-3.2, 3.2, S - 8, 8);
	const plane = svg("svg", { class: "schematic latent-plane", viewBox: `0 0 ${S} ${S}`, role: "slider", tabindex: 0,
		"aria-label": "Latent code: drag, or use the arrow keys" });
	svg("circle", { class: "latent-prior", cx: x(0), cy: y(0), r: x(2.45) - x(0) }, plane);
	// A few codes of each digit: enough to show the clusters
	const shown = Array(10).fill(0);
	codes.z.forEach(([a, b], i) => {
		const clear = codes.regions.every((r) => Math.hypot(a - r.label[0], b - r.label[1]) > 0.18);
		if (clear && Math.max(Math.abs(a), Math.abs(b)) < 3.1 && shown[codes.label[i]]++ < 30) {
			svg("circle", { class: "sch-muted", cx: x(a).toFixed(1), cy: y(b).toFixed(1), r: 1.2 }, plane);
		}
	});
	// One outline per digit, with the digit beside it
	const unit = x(1) - x(0);
	const regions = codes.regions.map((r) => {
		const cx = x(r.centre[0]), cy = y(r.centre[1]);
		const outline = svg("ellipse", { class: "latent-region", cx, cy, rx: r.radii[0] * unit, ry: r.radii[1] * unit,
			transform: `rotate(${-r.angle} ${cx} ${cy})` }, plane);
		const label = svg("text", { class: "sch-label latent-name", x: x(r.label[0]), y: y(r.label[1]), "text-anchor": "middle", dy: ".36em" }, plane);
		label.textContent = r.digit;
		const a = (r.angle * Math.PI) / 180;
		return { outline, label, holds: ([p, q]) => {
			const u = p - r.centre[0], v = q - r.centre[1];
			return ((u * Math.cos(a) + v * Math.sin(a)) / r.radii[0]) ** 2 + ((v * Math.cos(a) - u * Math.sin(a)) / r.radii[1]) ** 2 <= 1;
		} };
	});
	const handle = svg("circle", { class: "latent-code", r: 6 }, plane);

	// Decoded digit, drawn in the text colour so it follows the theme
	const canvas = document.createElement("canvas");
	canvas.width = canvas.height = 28;
	canvas.className = "latent-digit";
	const ctx = canvas.getContext("2d");
	const code = html("div", { class: "latent-caption" }), image = html("div", { class: "latent-caption" });
	tex(image, "g_\\theta(z)");

	let z = [0, 0];
	function draw() {
		handle.setAttribute("cx", x(z[0]));
		handle.setAttribute("cy", y(z[1]));
		regions.forEach((r) => {
			r.outline.classList.toggle("is-here", r.holds(z));
			r.label.classList.toggle("is-here", r.holds(z));
		});
		const img = decode(net, z);
		const ink = getComputedStyle(canvas).color;
		ctx.clearRect(0, 0, 28, 28);
		ctx.fillStyle = ink;
		for (let i = 0; i < 784; i++) {
			if (img[i] > 0.02) {
				ctx.globalAlpha = Math.min(img[i], 1);
				ctx.fillRect(i % 28, Math.floor(i / 28), 1, 1);
			}
		}
		ctx.globalAlpha = 1;
		const [a, b] = z.map((v) => v.toFixed(2));
		tex(code, `z = (${a},\\ ${b})`);
		plane.setAttribute("aria-valuetext", `${a}, ${b}`);
	}

	// At most one drawing per frame while the point moves
	let waiting = false;
	function redraw() {
		if (!waiting) {
			waiting = true;
			requestAnimationFrame(() => {
				waiting = false;
				draw();
			});
		}
	}

	function moveTo(evt) {
		const box = plane.getBoundingClientRect();
		const px = ((evt.clientX - box.left) / box.width) * S, py = ((evt.clientY - box.top) / box.height) * S;
		const clamp = (v) => Math.max(-3.2, Math.min(3.2, v));
		z = [clamp(-3.2 + ((px - 8) / (S - 16)) * 6.4), clamp(3.2 - ((py - 8) / (S - 16)) * 6.4)];
		redraw();
	}
	let dragging = false;
	plane.addEventListener("pointerdown", (e) => {
		dragging = true;
		plane.classList.add("by-pointer");
		plane.setPointerCapture(e.pointerId);
		moveTo(e);
	});
	plane.addEventListener("pointermove", (e) => dragging && moveTo(e));
	for (const end of ["pointerup", "pointercancel"]) {
		plane.addEventListener(end, () => (dragging = false));
	}
	plane.addEventListener("keydown", (e) => {
		const step = e.shiftKey ? 0.5 : 0.1;
		const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key];
		if (d) {
			e.preventDefault();
			plane.classList.remove("by-pointer");
			z = [Math.max(-3.2, Math.min(3.2, z[0] + d[0])), Math.max(-3.2, Math.min(3.2, z[1] + d[1]))];
			redraw();
		}
	});

	root.append(html("div", { class: "fig-pair" }, [plane, canvas, code, image]));
	draw();
	// The image is painted in the text colour, so it is painted again when the theme changes
	new MutationObserver(redraw).observe(document.body, { attributes: true, attributeFilter: ["class"] });
}
