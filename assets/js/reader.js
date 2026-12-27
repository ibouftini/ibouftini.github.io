"use strict";

/* Chapter reader: reads a chapter aloud and marks what is being read.

   - What is read: every sentence of .post-body, formulas included. Skipped: figures and their captions, tables,
     code, footnotes and references (SKIP below).
   - The marks are painted in a layer over the chapter (.reader-marks) from the text's own rectangles. The chapter's
     HTML is never changed, so links, selection, folds, printing and in-page jumps work as before.
   - Time comes from the chapter's recording, an <audio> element, with the times of every word (data-audio on the
     script tag: NAME for NAME.mp3 and NAME.json; how they are made: _dev/reader/README.md). Without a recording,
     SilentClock has the same interface and plays estimated times, without sound: for the checks only. */
(function () {
	var recording = document.currentScript && document.currentScript.dataset.audio;
	var post = document.querySelector(".post");
	var body = document.querySelector(".post-body");
	var layout = document.querySelector(".post-layout");
	if (!post || !body || !layout || !window.Intl || !Intl.Segmenter) {
		return;
	}
	var SKIP = "figure, .table-scroll, table, pre, .sourceCode, .footnotes, .footnote-ref, #refs, .exercises-card, script, style, " +
		"button, svg, [hidden], [aria-hidden='true']";
	var BLOCK = "p, h2, h3, h4, h5, li, dt, dd, summary, blockquote, .box-tab, .box-heading";
	var RATES = [0.75, 1, 1.25, 1.5, 1.75, 2];
	var reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
	var phone = window.matchMedia("(max-width: 575.98px)");

	/* ----------------------------------------------------------------------
	   Preferences and the place reached, kept in this browser.
	   ---------------------------------------------------------------------- */
	var prefs = { rate: 1, mark: "word", follow: true, extras: false };
	var PLACE = "reader:" + window.location.pathname;
	function load(key) {
		try {
			return JSON.parse(localStorage.getItem(key));
		} catch (e) {
			return null;
		}
	}
	function save(key, value) {
		try {
			localStorage.setItem(key, JSON.stringify(value));
		} catch (e) {}
	}
	(function () {
		var saved = load("reader") || {};
		if (RATES.indexOf(saved.rate) >= 0) { prefs.rate = saved.rate; }
		if (saved.mark === "word" || saved.mark === "sentence") { prefs.mark = saved.mark; }
		["follow", "extras"].forEach(function (k) {
			if (typeof saved[k] === "boolean") { prefs[k] = saved[k]; }
		});
	})();

	/* ----------------------------------------------------------------------
	   The chapter as sentences and words. A word is a run without spaces: text, formulas or both ("(X,").
	   sentence: { words, block, folds, section, start, end }     times in seconds of the source
	   word:     { parts, start, end }     part: { node, from, to } (text) or { math } (a whole formula)
	   ---------------------------------------------------------------------- */
	var sentences = [];
	var sections = [];
	var ofNode = new WeakMap();  // text node or .katex element -> its words, for clicks

	function mathSeconds(math) {
		var n = math.querySelectorAll("mi, mn, mo, mtext").length;
		return 0.25 + 0.27 * n;
	}
	function parse() {
		var blocks = [];
		var current = null;
		var walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT, {
			acceptNode: function (n) {
				if (n.nodeType === 3) {
					return NodeFilter.FILTER_ACCEPT;
				}
				if (n.classList.contains("katex")) {
					return NodeFilter.FILTER_ACCEPT;
				}
				return n.matches(SKIP) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_SKIP;
			}
		});
		var inside = null;  // the formula just taken: its own text nodes are not words
		for (var n = walker.nextNode(); n; n = walker.nextNode()) {
			if (inside && inside.contains(n)) {
				continue;
			}
			var block = n.parentElement.closest(BLOCK);
			if (!block || !body.contains(block)) {
				continue;
			}
			if (!current || current.el !== block) {
				current = { el: block, text: "", runs: [] };
				blocks.push(current);
			}
			var piece;
			if (n.nodeType === 1) {
				inside = n;
				piece = "X";  // a capital letter: a sentence may start or end on a formula
			} else {
				piece = n.data;
			}
			current.runs.push({ node: n, at: current.text.length, size: piece.length });
			current.text += piece;
		}

		var segmenter = new Intl.Segmenter("en", { granularity: "sentence" });
		var section = { title: document.querySelector(".series-banner-title").textContent.trim(), first: 0 };
		sections.push(section);
		var t = 0;
		blocks.forEach(function (b) {
			if (!b.text.trim()) {
				return;
			}
			if (b.el.tagName === "H2") {
				section = { title: b.text.trim().replace(/\s+/g, " "), first: sentences.length };
				sections.push(section);
			}
			var folds = [];
			for (var d = b.el.parentElement; d && d !== body; d = d.parentElement) {
				// The title of a fold is read with the fold, never alone
				if (d.tagName === "DETAILS") { folds.push(d); }
			}
			whole(Array.from(segmenter.segment(b.text))).forEach(function (seg) {
				var words = [];
				var re = /\S+/g;
				for (var m = re.exec(seg.segment); m; m = re.exec(seg.segment)) {
					var from = seg.index + m.index;
					words.push(makeWord(b, from, from + m[0].length, m[0]));
				}
				if (!words.length) {
					return;
				}
				var s = { words: words, block: b.el, folds: folds, section: section, index: sentences.length, start: t };
				words.forEach(function (w) {
					w.start = t;
					t = w.end = t + w.seconds;
					w.sentence = s;
				});
				t += /^H\d$/.test(b.el.tagName) ? 0.8 : 0.35;
				s.end = t;
				sentences.push(s);
			});
			if (sentences.length) {
				t += 0.25;
				sentences[sentences.length - 1].end = t;
			}
		});
	}
	// The segmenter ends a sentence at the abbreviation of "(vol. 338, chap. 6)": none ends in an open parenthesis
	function whole(segments) {
		var out = [];
		segments.forEach(function (seg) {
			var last = out[out.length - 1];
			if (last && last.segment.split("(").length > last.segment.split(")").length) {
				last.segment += seg.segment;
			} else {
				out.push({ segment: seg.segment, index: seg.index });
			}
		});
		return out;
	}
	function makeWord(b, from, to, text) {
		var word = { parts: [], seconds: 0 };
		var letters = 0;
		b.runs.forEach(function (run) {
			var a = Math.max(from, run.at);
			var z = Math.min(to, run.at + run.size);
			if (a >= z) {
				return;
			}
			if (run.node.nodeType === 1) {
				word.parts.push({ math: run.node });
				word.seconds += mathSeconds(run.node);
			} else {
				word.parts.push({ node: run.node, from: a - run.at, to: z - run.at });
				letters += z - a;
			}
			if (!ofNode.has(run.node)) { ofNode.set(run.node, []); }
			ofNode.get(run.node).push(word);
		});
		word.seconds += letters ? 0.13 + 0.047 * letters : 0;
		word.seconds += /[,;:)]$/.test(text) ? 0.18 : 0;
		return word;
	}
	parse();
	sections = sections.filter(function (s, i) {
		var next = sections[i + 1];
		return s.first < (next ? next.first : sentences.length);
	});
	if (!sentences.length) {
		return;
	}
	// For export_units.cjs, which writes the sentences out for the spoken script
	if (window.readerExport) {
		window.readerExport(sentences);
	}

	/* ----------------------------------------------------------------------
	   The source of time: the recording, or the silent clock.
	   ---------------------------------------------------------------------- */
	function SilentClock() {
		var at = 0, since = 0, rate = 1, paused = true;
		function now() {
			return paused ? at : at + (performance.now() - since) / 1000 * rate;
		}
		return {
			get currentTime() { return now(); },
			set currentTime(t) { at = t; since = performance.now(); },
			get playbackRate() { return rate; },
			set playbackRate(r) { at = now(); since = performance.now(); rate = r; },
			get paused() { return paused; },
			play: function () { if (paused) { since = performance.now(); paused = false; } return Promise.resolve(); },
			pause: function () { at = now(); paused = true; }
		};
	}
	var source = SilentClock();
	var version = sentences.length;  // a place kept with other times is not a place in this recording
	var complete = true;                // false: only the beginning of the chapter is recorded

	// The recording's times replace the estimates. A word that is not spoken (a citation) takes no time.
	function useRecording(name, times) {
		if (times.of !== sentences.length) {
			throw new Error("the recording is of another version of the text");
		}
		var byId = {};
		times.units.forEach(function (u) { byId[u.id] = u; });
		sentences.forEach(function (s) {
			var u = byId[s.index];
			s.recorded = !!u;
			s.start = u ? u.start : times.duration;
			s.end = u ? u.end : times.duration;
			complete = complete && s.recorded;
			var next = s.end;
			var known = u && u.words.length === s.words.length;
			for (var i = s.words.length - 1; i >= 0; i--) {
				var w = s.words[i];
				var t = known ? u.words[i] : [s.start + (s.end - s.start) * i / s.words.length, next];
				w.start = t ? t[0] : next;
				w.end = t ? t[1] : next;
				next = w.start;
			}
		});
		version = sentences.length + ":" + times.duration;
		source = new Audio();
		source.preload = "none";  // nothing is downloaded before the first press on Listen
		source.src = name + ".mp3";
		source.addEventListener("ended", function () { if (isOpen) { finish(); } });
		source.addEventListener("play", show);
		source.addEventListener("pause", show);  // also a headset's button or a call
		source.addEventListener("timeupdate", onTime);
		source.addEventListener("play", function () { if (isOpen && !frame) { frame = requestAnimationFrame(tick); } });
	}

	/* ----------------------------------------------------------------------
	   What will be heard. The body of the chapter always: text, definitions, propositions, examples. The extras, which
	   are what the chapter folds (proofs, "Going further" boxes, answers), only when the setting asks for them, or for
	   the one the reader clicked in (invited). Times shown count what will be heard.
	   ---------------------------------------------------------------------- */
	var total = 0;
	var invited = null;
	function included(s) {
		return s.recorded !== false && (prefs.extras || !s.folds.length || s.folds.indexOf(invited) >= 0);
	}
	function plan() {
		total = 0;
		sections.forEach(function (c) { c.length = 0; });
		sentences.forEach(function (s) {
			s.heard = included(s);
			s.at = total;
			if (s.heard) {
				total += s.end - s.start;
				s.section.length += s.end - s.start;
			}
		});
	}
	function step(from, by) {
		for (var i = from + by; i >= 0 && i < sentences.length; i += by) {
			if (sentences[i].heard) {
				return i;
			}
		}
		return -1;
	}

	/* ----------------------------------------------------------------------
	   The player
	   ---------------------------------------------------------------------- */
	// Each icon sits in its square by the centre of its ink's mass, not by its outline: box shifts the view for the
	// icons drawn off it (measured by _dev/reader/check_mass.cjs)
	function icon(paths, box) {
		return '<svg viewBox="' + (box || "0 0") + ' 24 24" aria-hidden="true" focusable="false" fill="none" stroke="currentColor" ' +
			'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' + paths + "</svg>";
	}
	var ICON = {
		listen: icon('<path d="M4 15v-2a8 8 0 0 1 16 0v2"/><rect x="3" y="14" width="4.5" height="6.5" rx="1.6" fill="currentColor"/>' +
			'<rect x="16.5" y="14" width="4.5" height="6.5" rx="1.6" fill="currentColor"/>', "0 2"),
		prev: icon('<path d="M6 6v12"/><path d="M18 6.5v11L10 12z" fill="currentColor"/>', "0.8 0"),
		next: icon('<path d="M18 6v12"/><path d="M6 6.5v11l8-5.5z" fill="currentColor"/>', "-0.8 0"),
		tune: icon('<path d="M4 8h8M18 8h2M4 16h2M12 16h8"/><circle cx="15" cy="8" r="2.6"/><circle cx="9" cy="16" r="2.6"/>'),
		down: icon('<path d="M6 9.5l6 6 6-6"/>'),
		up: icon('<path d="M6 14.5l6-6 6 6"/>'),
		close: icon('<path d="M6.5 6.5l11 11M17.5 6.5l-11 11"/>'),
		arrow: icon('<path d="M12 5v14M6 13l6 6 6-6"/>')
	};
	var PLAY = '<span class="reader-glyph" aria-hidden="true"><span></span><span></span></span>';

	var root = document.createElement("div");
	root.className = "reader";
	root.setAttribute("role", "region");
	root.setAttribute("aria-label", "Chapter reader");
	root.inert = true;
	root.innerHTML =
		'<button class="reader-return-button" type="button" tabindex="-1">' + ICON.arrow + "<span>Back to the reading</span></button>" +
		'<span class="reader-section" aria-hidden="true"></span>' +
		'<div class="reader-panel" id="reader-panel" role="group" aria-label="Reading settings">' +
			'<div class="reader-row"><span id="reader-speed">Speed</span><span class="reader-pair" role="group" aria-labelledby="reader-speed">' +
				'<button class="reader-step-button" type="button" data-slower aria-label="Slower">' + icon('<path d="M6 12h12"/>') + "</button>" +
				'<output data-rate></output>' +
				'<button class="reader-step-button" type="button" data-faster aria-label="Faster">' + icon('<path d="M6 12h12M12 6v12"/>') + "</button></span></div>" +
			'<div class="reader-row"><span id="reader-mark">Highlight</span><span class="reader-pair reader-choice" role="radiogroup" aria-labelledby="reader-mark">' +
				'<label><input type="radio" name="reader-mark" value="word"><span>Word</span></label>' +
				'<label><input type="radio" name="reader-mark" value="sentence"><span>Sentence</span></label></span></div>' +
			'<label class="reader-row"><span>Scroll with the reading</span><input class="reader-switch" type="checkbox" role="switch" data-follow></label>' +
			'<label class="reader-row"><span>Read proofs and extras</span><input class="reader-switch" type="checkbox" role="switch" data-extras></label>' +
		"</div>" +
		'<div class="reader-dock">' +
			'<div class="reader-full">' +
				'<div class="reader-controls">' +
					'<button class="reader-button" type="button" data-prev aria-label="Previous sentence" title="Previous sentence (left arrow)">' + ICON.prev + "</button>" +
					'<button class="reader-play-button" type="button" data-play>' + PLAY + "</button>" +
					'<button class="reader-button" type="button" data-next aria-label="Next sentence" title="Next sentence (right arrow)">' + ICON.next + "</button>" +
				"</div>" +
				'<div class="reader-line"><div class="reader-scrub"><div class="reader-track" aria-hidden="true"></div>' +
					'<input type="range" min="0" step="1" aria-label="Position in the chapter"></div>' +
				'<span class="reader-time"></span></div>' +
				'<button class="reader-button reader-tune-button" type="button" data-tune aria-expanded="false" aria-controls="reader-panel" ' +
					'aria-label="Reading settings" title="Reading settings">' + ICON.tune + "</button>" +
				'<div class="reader-window">' +
					'<button class="reader-button" type="button" data-shrink aria-label="Make the reader smaller" title="Make smaller">' + ICON.down + "</button>" +
					'<button class="reader-button" type="button" data-close aria-label="Close the reader" title="Close">' + ICON.close + "</button>" +
				"</div>" +
			"</div>" +
			'<div class="reader-mini">' +
				'<button class="reader-ring-button" type="button" data-play>' +
					'<svg class="reader-ring" viewBox="0 0 44 44" aria-hidden="true"><circle cx="22" cy="22" r="20"/><circle cx="22" cy="22" r="20" pathLength="1"/></svg>' + PLAY + "</button>" +
				'<button class="reader-grow-button" type="button" data-grow title="Show all controls"><span class="reader-time"></span>' + ICON.up +
					'<span class="visually-hidden">Show all controls</span></button>' +
			"</div>" +
		"</div>";

	function $(selector) {
		return root.querySelector(selector);
	}
	var dock = $(".reader-dock"), full = $(".reader-full"), mini = $(".reader-mini");
	var panel = $(".reader-panel"), tune = $("[data-tune]"), back = $(".reader-return-button");
	var track = $(".reader-track"), range = $("input[type=range]"), title = $(".reader-section");
	document.body.appendChild(root);

	sections.forEach(function (c) {
		c.el = document.createElement("span");
		c.el.appendChild(document.createElement("i"));
		track.appendChild(c.el);
	});

	/* The buttons that open it: in the banner, beside the contents (desktop) and in the bar at the top (phones) */
	var openers = [];
	var loaded = false;
	var asked = null;  // a press before the times have arrived: answered when they do
	function opener(parent, className, label) {
		var b = document.createElement("button");
		b.type = "button";
		b.className = className;
		b.innerHTML = ICON.listen + (label ? "<span>" + label + "</span>" : "");
		if (!label) {
			b.setAttribute("aria-label", "Listen from here");
			b.title = "Listen from here";
		}
		b.addEventListener("click", function (e) {
			asked = function () { open(!label, e.detail === 0 ? b : null); };
			if (loaded) { asked(); }
		});
		parent.appendChild(b);
		openers.push(b);
		return b;
	}
	var banner = document.querySelector(".post-banner");
	var start = null;
	if (banner) {
		// One row with the back button, so the two share their lines whatever the text size
		var row = document.createElement("div");
		row.className = "reader-banner-row";
		banner.insertBefore(row, banner.firstChild);
		var backLink = banner.querySelector(".series-banner-back");
		if (backLink) { row.appendChild(backLink); }
		start = opener(row, "reader-start-button", "Listen");
	}
	var rail = document.querySelector(".post-toc-rail");
	if (rail) { opener(rail, "reader-rail-button"); }
	if (document.querySelector(".post-toc-bar")) { opener(document.body, "reader-bar-button"); }

	/* ----------------------------------------------------------------------
	   The marks
	   ---------------------------------------------------------------------- */
	var marks = document.createElement("div");
	marks.className = "reader-marks";
	marks.setAttribute("aria-hidden", "true");
	var hoverMark = document.createElement("div");
	var wordMark = document.createElement("div");
	hoverMark.className = "reader-hover";
	wordMark.className = "reader-word";
	marks.appendChild(hoverMark);
	marks.appendChild(wordMark);
	post.appendChild(marks);
	var sentenceMark = null;

	// Rectangles of words in window coordinates, one per line of text and formula
	function rects(words) {
		var out = [];
		words.forEach(function (w) {
			w.parts.forEach(function (p) {
				var list;
				var clip = null;
				if (p.math) {
					list = [];
					p.math.querySelectorAll(".katex-html > .base, .katex-html > .newline").forEach(function (b) {
						list.push(b.getBoundingClientRect());
					});
					var display = p.math.closest(".katex-display");
					if (display) {
						clip = display.getBoundingClientRect();
						// The number of an equation, large operators and roots reach out of .base: take the whole height
						list = [union(list.concat(Array.from(p.math.querySelectorAll(".katex-html .vlist > span")).map(function (e) {
							return e.getBoundingClientRect();
						}).filter(function (r) { return r.width && r.top >= clip.top && r.bottom <= clip.bottom; })))];
					}
				} else {
					var r = document.createRange();
					r.setStart(p.node, p.from);
					r.setEnd(p.node, p.to);
					list = Array.from(r.getClientRects());
				}
				list.forEach(function (r) {
					var left = clip ? Math.max(r.left, clip.left) : r.left;
					var right = clip ? Math.min(r.right, clip.right) : r.right;
					if (right - left > 0.5 && r.height) {
						out.push({ left: left, right: right, top: r.top, bottom: r.bottom });
					}
				});
			});
		});
		// Join what sits on one line
		var lines = [];
		out.forEach(function (r) {
			var last = lines[lines.length - 1];
			if (last) {
				var shared = Math.min(last.bottom, r.bottom) - Math.max(last.top, r.top);
				if (shared > 0.5 * Math.min(last.bottom - last.top, r.bottom - r.top) && r.right > last.left) {
					last.left = Math.min(last.left, r.left);
					last.right = Math.max(last.right, r.right);
					last.top = Math.min(last.top, r.top);
					last.bottom = Math.max(last.bottom, r.bottom);
					return;
				}
			}
			lines.push(r);
		});
		return lines;
	}
	function union(list) {
		return list.reduce(function (a, r) {
			return { left: Math.min(a.left, r.left), right: Math.max(a.right, r.right), top: Math.min(a.top, r.top),
				bottom: Math.max(a.bottom, r.bottom), width: 1, height: 1 };
		}, { left: Infinity, right: -Infinity, top: Infinity, bottom: -Infinity });
	}
	function place(el, r, origin, x, y) {
		el.style.transform = "translate(" + (r.left - origin.left - x).toFixed(1) + "px," + (r.top - origin.top - y).toFixed(1) + "px)";
		el.style.width = (r.right - r.left + 2 * x).toFixed(1) + "px";
		el.style.height = (r.bottom - r.top + 2 * y).toFixed(1) + "px";
	}
	function fill(box, lines, origin) {
		while (box.children.length > lines.length) { box.lastChild.remove(); }
		while (box.children.length < lines.length) { box.appendChild(document.createElement("div")); }
		lines.forEach(function (r, i) { place(box.children[i], r, origin, 4, 2); });
	}
	function paintSentence(fresh) {
		if (fresh || !sentenceMark) {
			if (sentenceMark) {
				var old = sentenceMark;
				old.classList.remove("is-on");
				setTimeout(function () { old.remove(); }, 260);
			}
			sentenceMark = document.createElement("div");
			sentenceMark.className = "reader-sentence";
			marks.insertBefore(sentenceMark, wordMark);
		}
		fill(sentenceMark, rects(sentences[at.s].words), marks.getBoundingClientRect());
		if (fresh) {
			sentenceMark.getBoundingClientRect();  // start the fade from the hidden state
		}
		sentenceMark.classList.add("is-on");
	}
	var lastWordTop = null;
	function paintWord(glide) {
		if (at.s < 0) {
			return;
		}
		var lines = prefs.mark === "word" ? rects([sentences[at.s].words[at.w]]) : [];
		if (!lines.length) {
			wordMark.classList.remove("is-on");
			lastWordTop = null;
			return;
		}
		var origin = marks.getBoundingClientRect();
		// A word cut over two lines is marked on the longer part
		var r = lines.reduce(function (a, b) { return b.right - b.left > a.right - a.left ? b : a; });
		var middle = (r.top + r.bottom) / 2 - origin.top;
		var same = lastWordTop !== null && Math.abs(middle - lastWordTop) < 16;
		wordMark.classList.toggle("is-jump", !(glide && same));  // glides along a line, never across the page
		place(wordMark, r, origin, 3, 1);
		if (!(glide && same)) {
			wordMark.getBoundingClientRect();
		}
		wordMark.classList.add("is-on");
		lastWordTop = middle;
	}
	function repaint() {
		if (isOpen && at.s >= 0) {
			paintSentence(false);
			paintWord(false);
			paintHover(null);
		}
	}
	function clearMarks() {
		if (sentenceMark) {
			sentenceMark.remove();
			sentenceMark = null;
		}
		wordMark.classList.remove("is-on");
		lastWordTop = null;
		paintHover(null);
	}

	/* ----------------------------------------------------------------------
	   Reading
	   ---------------------------------------------------------------------- */
	var at = { s: -1, w: 0 };
	var isOpen = false;
	var ended = false;
	var frame = 0;

	/* Between two sentences the recording is silent for about 0.48 s, and a sentence starts 0.05 s before its first
	   sound. A jump at the end of a sentence would come a moment late, and the first letters of the proof left out would
	   be heard. So a jump leaves CUT seconds before the end, and lands LEAD seconds before the sentence it goes to: both
	   in the silence. check_cuts.cjs records what is heard. */
	var CUT = 0.32;
	var LEAD = 0.25;
	var cutTimer = 0;
	function leaves(i) {
		var next = sentences[i + 1];
		return sentences[i].end - (next && !next.heard ? CUT : 0);
	}
	function landing(i) {
		return Math.max(0, sentences[i].start - LEAD);
	}

	function wordAt(s, t) {
		var w = 0;
		while (w < s.words.length - 1 && t >= s.words[w + 1].start) { w++; }
		return w;
	}
	function enter(i, w) {
		var fresh = i !== at.s;
		var s = sentences[i];
		at.s = i;
		at.w = w;
		if (fresh) {
			var opened = false;
			s.folds.forEach(function (d) {
				if (!d.open) {
					d.open = true;
					opened = true;
				}
			});
			if (opened) { plan(); segments(); }
			paintSentence(true);
		}
		paintWord(!fresh);
		keepInView();
		pan.moved = pan.moved && !fresh;
		showReturn();
		show();
	}
	function tick() {
		frame = 0;
		if (!isOpen || source.paused) {
			return;
		}
		advance();
		if (!source.paused) {
			frame = requestAnimationFrame(tick);
		}
	}
	// Moves on to the word of the source's time, over the sentences that are left out
	function advance() {
		var t = source.currentTime;
		var i = at.s;
		while (i < sentences.length && t >= leaves(i)) {
			var n = step(i, 1);
			if (n < 0) {
				finish();
				return;
			}
			if (n > i + 1 && t < landing(n)) {  // later already: the sound was moved from outside, by media keys
				t = landing(n);
				source.currentTime = t;
			}
			i = n;
		}
		var w = wordAt(sentences[i], t);
		if (i !== at.s || w !== at.w) {
			enter(i, w);
		}
		pan(t);
	}
	// The same without frames: a tab in the background or a locked phone draws none, and the sound goes on. The browser
	// tells the time about four times a second; the end of a sentence that comes before the next time gets its own timer.
	function onTime() {
		clearTimeout(cutTimer);
		if (!isOpen || source.paused || at.s < 0) {
			return;
		}
		advance();
		var wait = (leaves(at.s) - source.currentTime) / prefs.rate;
		if (!source.paused && wait < 0.6) {
			cutTimer = setTimeout(onTime, Math.max(wait, 0.004) * 1000);
		}
	}
	// A display formula wider than the screen slides along while it is read, unless the reader moves it
	function pan(t) {
		var word = sentences[at.s].words[at.w];
		var math = word.parts[0].math;
		var box = math && math.closest(".katex-display");
		var room = box ? box.scrollWidth - box.clientWidth : 0;
		if (room > 4 && !pan.moved && !reduced.matches) {
			var k = Math.min(Math.max((t - word.start) / (word.end - word.start), 0), 1);
			box.scrollLeft = room * k * k * (3 - 2 * k);
		}
	}
	function go(i) {
		ended = false;
		source.currentTime = landing(i);
		enter(i, 0);
	}
	function play() {
		if (ended) {
			go(sentences[0].heard ? 0 : step(0, 1));
			following = true;
			keepInView(true);
		}
		source.playbackRate = prefs.rate;
		source.play().catch(function (e) {
			if (e.name !== "AbortError") { show(); }  // refused or not loaded: the button says "Play" again
		});
		show();
		if (!frame) { frame = requestAnimationFrame(tick); }
	}
	function pause() {
		source.pause();
		keepPlace();
		show();
	}
	function toggle() {
		if (source.paused) { play(); } else { pause(); }
	}
	/* The place reached, kept for the next visit. Opening again starts a little before it: at the beginning of the
	   sentence read BACK seconds earlier, so there is always some context and never half a sentence. */
	var BACK = 5;
	function keepPlace() {
		if (at.s >= 0 && !ended) {
			save(PLACE, { t: source.currentTime, of: version });
		}
	}
	function placeToResume() {
		var saved = load(PLACE);
		if (!saved || saved.of !== version || !(saved.t > sentences[0].end)) {
			return -1;
		}
		var i = 0;
		while (i < sentences.length - 1 && sentences[i].end <= saved.t) { i++; }
		if (!sentences[i].heard) { return step(i, -1); }
		var before = step(i, -1);
		return saved.t - sentences[i].start < BACK && before >= 0 ? before : i;
	}
	window.addEventListener("pagehide", function () { if (isOpen) { keepPlace(); } });
	document.addEventListener("visibilitychange", function () { if (isOpen && document.hidden) { keepPlace(); } });
	function finish() {
		source.pause();
		ended = true;
		save(PLACE, null);
		show();
	}
	function skip(by) {
		// "Previous" first goes back to the start of the sentence, as music players do
		var again = by < 0 && source.currentTime - sentences[at.s].start > 1.5;
		var i = again ? at.s : step(at.s, by);
		if (i >= 0) {
			follow();
			go(i);
			keepInView();
		}
	}

	/* ----------------------------------------------------------------------
	   Following: the page moves only when the word read leaves the comfortable part of the window. The reader's own
	   scrolling always wins: the page stops following as soon as the sentence is out of view, and follows again
	   when it is back in view or when "Back to the reading" is pressed.
	   ---------------------------------------------------------------------- */
	var following = true;
	var hand = 0;    // a timer while the reader scrolls by hand: each scroll event renews it
	var moving = 0;  // the same while the page moves to the reading
	var shrunkByScroll = false;

	function limits() {
		var top = stickyTop();
		var bottom = window.innerHeight - (window.innerHeight - dock.getBoundingClientRect().top > 0 ? dock.offsetHeight + 24 : 0);
		return { top: top, bottom: Math.max(bottom, top + 80) };
	}
	function wordRect() {
		var s = sentences[at.s];
		return s && rects([s.words[at.w]])[0];
	}
	function keepInView(now) {
		if (!following || !prefs.follow && !now || moving && !now || hand) {
			return;
		}
		var r = wordRect();
		if (!r) {
			return;
		}
		var l = limits();
		var room = l.bottom - l.top;
		if (now || r.top < l.top || r.bottom > l.top + room * 0.72) {
			var end = document.documentElement.scrollHeight - window.innerHeight;
			var y = Math.min(Math.max(0, window.scrollY + r.top - l.top - room * 0.2), end);
			var far = y - window.scrollY;
			if (Math.abs(far) > 4) {
				// A long way: straight to a third of a screen from there, then the short glide that shows the direction
				if (Math.abs(far) > 1.5 * window.innerHeight) {
					window.scrollTo({ top: y - Math.sign(far) * window.innerHeight / 3, behavior: "instant" });
				}
				clearTimeout(moving);
				moving = setTimeout(arrive, 1000);
				window.scrollTo({ top: y, behavior: reduced.matches ? "instant" : "smooth" });
			}
		}
	}
	function inView() {
		var r = wordRect();
		var l = limits();
		return !r || r.bottom > l.top && r.top < l.bottom;
	}
	function setFollowing(on) {
		if (on === following) {
			return;
		}
		following = on;
		if (!on && phone.matches && !shrunk) {
			shrunkByScroll = true;
			shrink(true);
		} else if (on && shrunkByScroll) {
			shrunkByScroll = false;
			shrink(false);
		}
	}
	function follow() {
		clearTimeout(hand);
		clearTimeout(moving);
		hand = moving = 0;
		setFollowing(true);
		showReturn();
	}
	function byHand(ms) {
		if (!isOpen) {
			return;
		}
		clearTimeout(moving);
		clearTimeout(hand);
		moving = 0;
		hand = setTimeout(function () {
			hand = 0;
			if (isOpen) {
				setFollowing(inView());
				showReturn();
			}
		}, ms > 0 ? ms : 700);
	}
	window.addEventListener("wheel", function () { byHand(); }, { passive: true });
	window.addEventListener("touchmove", function () { byHand(); }, { passive: true });
	window.addEventListener("pointerdown", function (e) {
		if (e.clientX >= document.documentElement.clientWidth) { byHand(); }  // the scrollbar
	}, { passive: true });
	document.addEventListener("click", function (e) {
		var a = e.target.closest && e.target.closest('a[href^="#"], .back-to-top');
		if (a) { byHand(1500); }
	}, true);
	var settle = 0;
	window.addEventListener("scroll", function () {
		if (!isOpen) {
			return;
		}
		if (moving) {
			clearTimeout(moving);
			moving = setTimeout(arrive, 140);
			return;
		}
		if (hand) {
			byHand(300);  // a flick of the finger goes on without it
			setFollowing(inView());
		}
		showReturn();
		clearTimeout(settle);
		settle = setTimeout(showReturn, 250);
	}, { passive: true });

	// The page has stopped: figures that loaded on the way may have moved the text, so look again
	function arrive() {
		moving = 0;
		if (!isOpen) {
			return;
		}
		keepInView();
		showReturn();
	}
	function showReturn() {
		var on = isOpen && !ended && at.s >= 0 && !moving && !inView();
		if (on) {
			back.classList.toggle("is-up", wordRect().top < limits().top);
		}
		back.classList.toggle("is-on", on);
		back.tabIndex = on ? 0 : -1;
	}
	back.addEventListener("click", function () {
		follow();
		keepInView(true);
		back.classList.remove("is-on");
		back.tabIndex = -1;
	});

	/* ----------------------------------------------------------------------
	   What the player shows
	   ---------------------------------------------------------------------- */
	var scrubbing = false;
	var shown = {};

	function set(key, value, apply) {
		if (shown[key] !== value) {
			shown[key] = value;
			apply(value);
		}
	}
	function left(seconds) {
		var s = Math.max(0, seconds) / prefs.rate;
		if (s >= 60) { return Math.round(s / 60) + " min left"; }
		return s > 5 ? Math.ceil(s / 10) * 10 + " s left" : "Almost done";
	}
	function heardAt() {
		var s = sentences[at.s];
		return s ? s.at + Math.min(Math.max(source.currentTime - s.start, 0), s.end - s.start) : 0;
	}
	function sentenceAt(t) {
		var found = -1;
		for (var i = 0; i < sentences.length; i++) {
			if (sentences[i].heard) {
				if (sentences[i].at > t) { break; }
				found = i;
			}
		}
		return found;
	}
	function segments() {
		sections.forEach(function (c) {
			c.el.style.flexGrow = Math.max(c.length, total * 0.012).toFixed(1);
			c.el.hidden = !c.length;
		});
		range.max = Math.round(total);
	}
	function showPlace(t, section) {
		set("time", ended ? (complete ? "End of the chapter" : "End of the recording") : left(total - t), function (v) {
			root.querySelectorAll(".reader-time").forEach(function (e) {
				e.textContent = v;
			});
		});
		range.setAttribute("aria-valuetext", section.title + ", " + shown.time);
	}
	function show() {
		var playing = !source.paused;
		set("playing", playing, function () {
			root.classList.toggle("is-playing", playing);
		});
		set("playLabel", ended ? "Read again" : playing ? "Pause" : "Play", function (v) {
			root.querySelectorAll("[data-play]").forEach(function (b) {
				b.setAttribute("aria-label", v);
				b.title = v + " (space)";
			});
		});
		if (at.s < 0) {
			return;
		}
		var t = ended ? total : heardAt();
		progress(t);
		if (!scrubbing) {
			range.value = Math.round(t);
			showPlace(t, sentences[at.s].section);
		}
	}
	function progress(t) {
		var before = 0;
		sections.forEach(function (c) {
			var k = c.length ? Math.min(Math.max((t - before) / c.length, 0), 1) : 0;
			before += c.length;
			c.el.firstChild.style.transform = "scaleX(" + k.toFixed(4) + ")";
			c.el.classList.toggle("is-current", c === sentences[at.s].section);
		});
		root.style.setProperty("--reader-done", (total ? t / total : 0).toFixed(4));
	}
	function showPrefs() {
		root.querySelectorAll("[data-rate]").forEach(function (e) { e.textContent = String(prefs.rate) + "×"; });
		$("[data-slower]").disabled = prefs.rate === RATES[0];
		$("[data-faster]").disabled = prefs.rate === RATES[RATES.length - 1];
		root.querySelectorAll("[name=reader-mark]").forEach(function (r) { r.checked = r.value === prefs.mark; });
		$("[data-follow]").checked = prefs.follow;
		$("[data-extras]").checked = prefs.extras;
	}

	// The name of a section, above the bar, while the pointer is on it or the position is being changed
	function name(section, x) {
		title.classList.toggle("is-on", !!section);
		if (section) {
			var r = root.getBoundingClientRect();
			title.textContent = section.title;
			var half = title.offsetWidth / 2;
			title.style.left = Math.min(Math.max(x - r.left, half), Math.max(r.width - half, half)) + "px";
		}
	}
	range.addEventListener("input", function () {
		scrubbing = true;
		track.classList.add("is-scrubbing");
		var t = +range.value;
		var r = range.getBoundingClientRect();
		var section = sentences[sentenceAt(t)].section;
		progress(t);
		showPlace(t, section);
		name(section, r.left + r.width * t / total);
	});
	range.addEventListener("change", function () {
		scrubbing = false;
		track.classList.remove("is-scrubbing");
		name(null);
		var i = sentenceAt(+range.value);
		follow();
		go(i);
		keepInView(true);
	});
	// Pointing at the bar names the section under the pointer
	range.addEventListener("pointermove", function (e) {
		if (e.pointerType !== "mouse" || scrubbing) {
			return;
		}
		var hit = sections.filter(function (c) {
			var r = c.el.getBoundingClientRect();
			return r.width && e.clientX >= r.left - 2 && e.clientX <= r.right + 2;
		})[0];
		sections.forEach(function (c) { c.el.classList.toggle("is-hover", c === hit); });
		name(hit, e.clientX);
	});
	range.addEventListener("pointerleave", function () {
		sections.forEach(function (c) { c.el.classList.remove("is-hover"); });
		if (!scrubbing) { name(null); }
	});

	/* ----------------------------------------------------------------------
	   Opening, shrinking, closing
	   ---------------------------------------------------------------------- */
	var shrunk = false;
	var openedBy = null;

	/* The player and the back-to-top button are one row: the same top and bottom lines, the button on the right.
	   Desktop: the player on the edges of the text column, shorter on the right where the button needs the room.
	   Tablets: the player under the contents bar, the button under the three dots, on their edges.
	   Phones: the player across the screen; the button shows with the small form only. */
	function measure() {
		if (!isOpen) {
			return;
		}
		var css = document.documentElement.style;
		var W = document.documentElement.clientWidth;
		var text = sentences[0].block.getBoundingClientRect();
		var left = 12, right = W - 12;
		root.classList.toggle("is-narrow", phone.matches);
		if (W >= 992) {
			left = text.left;
			right = Math.min(text.right, W - 24 - full.offsetHeight - 12);
		} else if (!phone.matches) {
			right = W - 20 - (parseFloat(css.getPropertyValue("--bar-height")) || 50);
		}
		root.style.setProperty("--reader-x", (left + right) / 2 + "px");
		full.style.width = right - left + "px";
		var target = shrunk ? mini : full;
		dock.style.width = target.offsetWidth + "px";
		dock.style.height = target.offsetHeight + "px";
		root.style.setProperty("--reader-height", target.offsetHeight + "px");
		css.setProperty("--reader-row", target.offsetHeight + "px");
		layout.style.setProperty("--reader-room", full.offsetHeight + 24 + "px");
	}
	function shrink(on) {
		var focused = root.contains(document.activeElement) && document.activeElement !== back;
		shrunk = on;
		root.classList.toggle("is-mini", on);
		document.body.classList.toggle("reader-is-mini", on);
		full.inert = on;
		mini.inert = !on;
		if (on) { setPanel(false); }
		measure();
		if (focused) { $(on ? "[data-grow]" : "[data-shrink]").focus({ preventScroll: true }); }
	}
	function setPanel(on) {
		root.classList.toggle("has-panel", on);
		document.body.classList.toggle("reader-has-panel", on);
		panel.inert = !on;
		tune.setAttribute("aria-expanded", String(on));
	}
	function firstOnScreen() {
		var line = stickyTop();
		for (var i = 0; i < sentences.length; i++) {
			var s = sentences[i];
			// A block with no box sits in a closed fold
			if (s.heard && s.block.getClientRects().length && s.block.getBoundingClientRect().bottom > line) {
				var r = rects(s.words);
				if (r.length && r[0].top >= line - 4) { return i; }
			}
		}
		return -1;
	}
	function open(here, focusFrom) {
		invited = null;
		plan();
		segments();
		isOpen = true;
		openedBy = focusFrom;
		root.inert = false;
		document.body.classList.add("reader-open");
		openers.forEach(function (b) { b.inert = true; });
		shrunk = false;
		shrunkByScroll = false;
		shrink(false);
		root.classList.add("is-open");
		var i = here ? firstOnScreen() : -1;
		if (i < 0) { i = Math.max(placeToResume(), 0); }
		if (!sentences[i].heard) { i = Math.max(step(i, 1), 0); }
		follow();
		at.s = -1;
		go(i);
		keepInView();
		play();
		if (focusFrom) { full.querySelector("[data-play]").focus({ preventScroll: true }); }
	}
	function close() {
		pause();
		isOpen = false;
		at.s = -1;
		root.classList.remove("is-open");
		setPanel(false);
		showReturn();
		root.inert = true;
		clearMarks();
		document.body.classList.remove("reader-open");
		document.documentElement.style.removeProperty("--reader-row");
		openers.forEach(function (b) { b.inert = false; });
		showStart();
		if (openedBy) { openedBy.focus({ preventScroll: true }); }
	}
	function showStart() {
		if (start) {
			start.querySelector("span").textContent = placeToResume() > 0 ? "Resume" : "Listen";
		}
	}

	root.addEventListener("click", function (e) {
		var b = e.target.closest("button");
		if (!b) {
			return;
		}
		if (b.matches("[data-play]")) { toggle(); }
		if (b.matches("[data-prev]")) { skip(-1); }
		if (b.matches("[data-next]")) { skip(1); }
		if (b.matches("[data-tune]")) { setPanel(!root.classList.contains("has-panel")); }
		if (b.matches("[data-shrink]")) { shrunkByScroll = false; shrink(true); }
		if (b.matches("[data-grow]")) { shrunkByScroll = false; shrink(false); }
		if (b.matches("[data-close]")) { close(); }
		if (b.matches("[data-slower], [data-faster]")) {
			prefs.rate = RATES[RATES.indexOf(prefs.rate) + (b.matches("[data-faster]") ? 1 : -1)] || prefs.rate;
			source.playbackRate = prefs.rate;
			changed();
		}
	});
	panel.addEventListener("change", function () {
		prefs.mark = panel.querySelector("[name=reader-mark]:checked").value;
		prefs.follow = $("[data-follow]").checked;
		prefs.extras = $("[data-extras]").checked;
		changed();
		paintWord(false);
		if (prefs.follow) { follow(); keepInView(); }
	});
	function changed() {
		save("reader", prefs);
		showPrefs();
		plan();
		segments();
		show();
	}
	document.addEventListener("pointerdown", function (e) {
		if (!e.target.closest(".reader-panel, [data-tune]")) { setPanel(false); }
	});

	/* Keys: space plays and pauses, the arrows move by a sentence, Escape closes the settings, then shrinks.
	   Only while the player is open, and never where the key already means something. */
	var SCROLL_KEYS = ["PageUp", "PageDown", "Home", "End", "ArrowUp", "ArrowDown"];
	document.addEventListener("keydown", function (e) {
		if (!isOpen || e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented) {
			return;
		}
		var el = e.target;
		if (e.key === "Escape") {
			if (root.classList.contains("has-panel")) {
				setPanel(false);
				if (panel.contains(document.activeElement) || document.activeElement === document.body) { tune.focus({ preventScroll: true }); }
			} else if (!shrunk) {
				shrink(true);
			}
			return;
		}
		if (el.closest("input, textarea, select, [contenteditable], figure")) {
			return;
		}
		if (SCROLL_KEYS.indexOf(e.key) >= 0) { byHand(); }
		if (e.key === " " && !e.shiftKey && !el.closest("button, a, summary")) {
			e.preventDefault();
			toggle();
		}
		if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && !el.closest("[data-scroll-x], .katex-display, .table-scroll")) {
			e.preventDefault();
			skip(e.key === "ArrowLeft" ? -1 : 1);
		}
	});

	/* ----------------------------------------------------------------------
	   A click on a sentence reads from there
	   ---------------------------------------------------------------------- */
	function sentenceUnder(x, y, target) {
		if (!target.closest || !body.contains(target) || target.closest("a, button, summary, input, label, " + SKIP.replace(", [aria-hidden='true']", ""))) {
			return null;
		}
		var words;
		var math = target.closest(".katex");
		if (math) {
			words = ofNode.get(math);
		} else {
			var node, offset;
			if (document.caretPositionFromPoint) {
				var c = document.caretPositionFromPoint(x, y);
				node = c && c.offsetNode;
				offset = c && c.offset;
			} else if (document.caretRangeFromPoint) {
				var r = document.caretRangeFromPoint(x, y);
				node = r && r.startContainer;
				offset = r && r.startOffset;
			}
			words = node && ofNode.get(node);
			words = words && words.filter(function (w) {
				return w.parts.some(function (p) { return p.node === node && offset <= p.to; });
			}).slice(0, 1);
		}
		if (!words || !words.length) {
			return null;
		}
		var s = words[0].sentence;
		if (s.recorded === false) {
			return null;
		}
		return rects(s.words).some(function (r) {
			return x >= r.left - 6 && x <= r.right + 6 && y >= r.top - 6 && y <= r.bottom + 6;
		}) ? s : null;
	}
	var hovered = null;
	function paintHover(s) {
		if (s === hovered) {
			return;
		}
		hovered = s;
		body.classList.toggle("reader-can-pick", !!s);
		if (s) { fill(hoverMark, rects(s.words), marks.getBoundingClientRect()); }
		hoverMark.classList.toggle("is-on", !!s);
	}
	var pointer = 0;
	body.addEventListener("pointermove", function (e) {
		if (!isOpen || e.pointerType !== "mouse" || pointer) {
			return;
		}
		pointer = requestAnimationFrame(function () {
			pointer = 0;
			var s = isOpen && !e.buttons ? sentenceUnder(e.clientX, e.clientY, e.target) : null;
			paintHover(s && s.index !== at.s ? s : null);
		});
	});
	body.addEventListener("pointerleave", function () { paintHover(null); });
	body.addEventListener("click", function (e) {
		if (!isOpen || e.defaultPrevented || !window.getSelection().isCollapsed) {
			return;
		}
		var s = sentenceUnder(e.clientX, e.clientY, e.target);
		if (s) {
			paintHover(null);
			follow();
			var fold = s.folds[s.folds.length - 1] || null;
			if (fold !== invited) {
				invited = fold;
				plan();
				segments();
			}
			go(s.index);
			play();
		}
	});

	/* ----------------------------------------------------------------------
	   Changes of the page: folds, figures that load, window size, fonts
	   ---------------------------------------------------------------------- */
	body.addEventListener("toggle", function (e) {
		if (!isOpen || e.target.tagName !== "DETAILS") {
			return;
		}
		if (!e.target.open && e.target === invited) { invited = null; }
		plan();
		segments();
		var s = sentences[at.s];
		if (s && !e.target.open && s.folds.indexOf(e.target) >= 0) {
			// The reader folded what is being read: go on after it
			var i = at.s;
			while (i >= 0 && sentences[i].folds.indexOf(e.target) >= 0) { i = step(i, 1); }
			if (i >= 0) { go(i); } else { finish(); }
		}
		repaint();
		show();
	}, true);
	body.addEventListener("scroll", function () { repaint(); }, true);  // a wide formula or table moved sideways
	["touchstart", "wheel"].forEach(function (type) {
		body.addEventListener(type, function (e) {
			if (e.target.closest(".katex-display")) { pan.moved = true; }
		}, { passive: true });
	});
	var ro = new ResizeObserver(function () {
		measure();
		repaint();
		if (isOpen && at.s >= 0) { keepInView(); }
	});
	ro.observe(body);
	ro.observe(full);
	ro.observe(mini);
	window.addEventListener("resize", function () { measure(); repaint(); showReturn(); });
	if (document.fonts) { document.fonts.ready.then(repaint); }
	// Typing a comment on a phone: the player makes room for the keyboard
	document.addEventListener("focusin", function (e) {
		if (isOpen && phone.matches && e.target.matches("textarea, input[type=text]") && !shrunk) { shrink(true); }
	});
	window.addEventListener("beforeprint", function () { if (isOpen) { pause(); } });

	function ready() {
		setPanel(false);
		mini.inert = true;
		plan();
		showPrefs();
		showStart();
		document.body.classList.add("has-reader");
		loaded = true;
		if (asked) { asked(); }
	}
	if (recording) {
		fetch(recording + ".json", { priority: "low" }).then(function (r) {
			if (!r.ok) { throw new Error(r.status); }
			return r.json();
		}).then(function (times) {
			useRecording(recording, times);
			ready();
		}).catch(function () {
			// No times, or times of another text: no reader rather than a wrong one
			openers.forEach(function (b) { b.remove(); });
		});
	} else {
		ready();
	}
})();
