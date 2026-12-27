"use strict";

/* Blog post pages (built by _dev/build_blog.py), loaded after custom.js. */

/* --------------------------------------------------------------------------
   Copy buttons on code blocks, the citation, and the "Copy link" button.
   -------------------------------------------------------------------------- */
(function () {
	function copy(text, button, doneLabel) {
		var icon = button.querySelector("i");
		var label = button.querySelector("span");
		var before = label ? label.textContent : null;
		function done() {
			if (label && doneLabel) {
				// The button keeps its width under the shorter label, so its row keeps its lines
				button.style.minWidth = button.getBoundingClientRect().width + "px";
				button.style.justifyContent = "center";
			}
			if (icon) {
				icon.className = "bi bi-check2";
			}
			if (label && doneLabel) {
				label.textContent = doneLabel;
			}
			setTimeout(function () {
				if (icon) {
					icon.className = button.dataset.icon;
				}
				if (label && before !== null) {
					label.textContent = before;
					button.style.minWidth = button.style.justifyContent = "";
				}
			}, 1600);
		}
		if (navigator.clipboard) {
			navigator.clipboard.writeText(text).then(done);
		}
	}

	document.querySelectorAll(".post-body div.sourceCode, .post-cite .code-block").forEach(function (block) {
		var button = document.createElement("button");
		button.type = "button";
		button.className = "code-copy";
		button.setAttribute("aria-label", "Copy code");
		button.dataset.icon = "bi bi-clipboard";
		button.innerHTML = '<i class="bi bi-clipboard"></i>';
		button.addEventListener("click", function () {
			copy(block.querySelector("pre").innerText, button);
		});
		block.appendChild(button);
	});

	var share = document.querySelector("[data-copy-link]");
	if (share) {
		share.dataset.icon = "bi bi-link-45deg";
		share.addEventListener("click", function () {
			copy(window.location.href.split("#")[0], share, "Copied");
		});
	}

	// System share sheet (phones, some desktops): reaches Instagram, WhatsApp, Bluesky and other apps
	// that have no web share link. The button stays hidden where the browser cannot do it.
	var nativeShare = document.querySelector("[data-native-share]");
	if (nativeShare && navigator.share) {
		nativeShare.hidden = false;
		nativeShare.addEventListener("click", function () {
			navigator.share({ title: document.title, url: window.location.href.split("#")[0] }).catch(function () {});
		});
	}
})();

/* --------------------------------------------------------------------------
   Learn with your AI: copies the chapter's study prompt (study-prompt.txt, written by _dev/build_blog.py from
   _dev/study-prompt.txt), to paste into any chat assistant.
   -------------------------------------------------------------------------- */
(function () {
	var button = document.querySelector("[data-study-prompt]");
	if (!button) {
		return;
	}
	var url = button.getAttribute("data-study-prompt");
	var icon = button.querySelector("i");
	var done = document.querySelector("[data-study-done]");
	var failed = document.querySelector("[data-study-failed]");
	var text = null;
	var loading = null;

	function load() {
		if (!loading) {
			loading = fetch(url).then(function (response) {
				if (!response.ok) {
					throw new Error("HTTP " + response.status);
				}
				return response.text();
			}).then(function (t) {
				text = t;
				return t;
			});
			loading.catch(function () {
				loading = null;  // a later click tries again
			});
		}
		return loading;
	}

	// Fetch the text before the click when the pointer or focus comes to the button: a browser allows a copy only
	// while it handles the click, and a text already here is copied at once.
	["pointerenter", "focus", "touchstart"].forEach(function (name) {
		button.addEventListener(name, function () {
			load().catch(function () {});
		}, { once: true, passive: true });
	});

	function show(ok) {
		done.hidden = !ok;
		failed.hidden = ok;
		if (ok && icon) {
			icon.className = "bi bi-check2";
			setTimeout(function () {
				icon.className = "bi bi-chat-square-text";
			}, 1600);
		}
	}

	button.addEventListener("click", function () {
		var clip = navigator.clipboard;
		var copied;
		if (clip && text !== null) {
			copied = clip.writeText(text);
		} else if (clip && clip.write && window.ClipboardItem) {
			// The text arrives after the click: Safari keeps the permission for a copy whose content is a promise
			copied = clip.write([new ClipboardItem({ "text/plain": load().then(function (t) {
				return new Blob([t], { type: "text/plain" });
			}) })]);
		} else if (clip) {
			copied = load().then(function (t) {
				return clip.writeText(t);
			});
		} else {
			copied = Promise.reject(new Error("no clipboard"));
		}
		copied.then(function () {
			show(true);
		}, function () {
			show(false);
		});
	});
})();

/* --------------------------------------------------------------------------
   Reading progress bar and current section in the table of contents.
   -------------------------------------------------------------------------- */
(function () {
	var bar = document.querySelector(".reading-progress");
	var article = document.querySelector(".post");
	var tocLinks = document.querySelectorAll(".post-toc-rail a");
	var barLinks = document.querySelectorAll(".post-toc-bar a");
	var barCurrent = document.querySelector(".post-toc-bar-current");
	var headings = Array.prototype.map.call(tocLinks, function (a) {
		return document.getElementById(decodeURIComponent(a.hash.slice(1)));
	});

	function update() {
		if (bar && article) {
			var rect = article.getBoundingClientRect();
			var total = rect.height - window.innerHeight;
			var done = total > 0 ? Math.min(Math.max(-rect.top / total, 0), 1) : 1;
			bar.style.transform = "scaleX(" + done + ")";
		}
		// The section being read (readingIndex in custom.js), or the one just picked in the contents. Above the
		// first heading, none.
		var current = picked >= 0 ? picked : readingIndex(headings);
		if (picked < 0 && current >= 0 && headings[current] &&
				headings[current].getBoundingClientRect().top > stickyTop() + (window.innerHeight - stickyTop()) * 0.3 &&
				window.innerHeight + window.scrollY < document.documentElement.scrollHeight - 2) {
			current = -1;
		}
		tocLinks.forEach(function (a, i) {
			a.classList.toggle("active", i === current);
		});
		barLinks.forEach(function (a, i) {
			a.classList.toggle("active", i === current);
		});
		if (barCurrent) {
			barCurrent.textContent = current >= 0 ? tocLinks[current].textContent : "";
		}
	}

	// The contents bar (phones and tablets) folds up again after a jump.
	barLinks.forEach(function (a) {
		a.addEventListener("click", function () {
			a.closest("details").open = false;
		});
	});

	// A section picked in the contents stays marked until the reader scrolls by hand (custom.js).
	var picked = -1;
	[tocLinks, barLinks].forEach(function (list) {
		Array.prototype.forEach.call(list, function (a, i) {
			a.addEventListener("click", function () {
				picked = i;
				update();
			});
		});
	});
	onHandScroll(function () {
		picked = -1;
	});

	window.addEventListener("scroll", update, { passive: true });
	window.addEventListener("resize", update);
	update();
})();

/* --------------------------------------------------------------------------
   In-page jumps (contents, cross-references such as "Proposition 3", links
   opened with a #target). The browser fixes where a jump ends when it starts,
   but interactive figures and images on the way change height afterwards
   (a static image gives way to the live figure). Until the target sits where
   its scroll-margin puts it (--sticky-top, custom.css), each scroll stop and
   each change of the page's height puts it back, for up to 4 seconds.
   Scrolling by hand ends this. Tested by _dev/check_anchors.py.
   -------------------------------------------------------------------------- */
(function () {
	var jump = null;
	var timer = 0;

	function targetOf(hash) {
		return hash.length > 1 ? document.getElementById(decodeURIComponent(hash.slice(1))) : null;
	}
	function finish() {
		if (!jump) {
			return;
		}
		if (Date.now() > jump.until) {
			jump = null;
			return;
		}
		var margin = parseFloat(getComputedStyle(jump.target).scrollMarginTop) || 0;
		var off = jump.target.getBoundingClientRect().top - margin;
		var atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
		if (Math.abs(off) > 2 && !(off > 0 && atBottom)) {
			jump.target.scrollIntoView();
		}
	}
	function later(ms) {
		clearTimeout(timer);
		timer = setTimeout(finish, ms);
	}
	function start(target) {
		if (target) {
			jump = { target: target, until: Date.now() + 4000 };
			later(400);
		}
	}

	document.addEventListener("click", function (e) {
		var a = e.target.closest ? e.target.closest('a[href^="#"]') : null;
		if (a && a.pathname === window.location.pathname) {
			start(targetOf(a.hash));
		}
	});
	window.addEventListener("hashchange", function () {
		start(targetOf(window.location.hash));
	});
	if (window.location.hash) {
		start(targetOf(window.location.hash));
	}
	window.addEventListener("scroll", function () {
		if (jump) {
			later(150);
		}
	}, { passive: true });
	if ("ResizeObserver" in window) {
		new ResizeObserver(function () {
			if (jump) {
				later(60);
			}
		}).observe(document.body);
	}
	["wheel", "touchstart", "keydown"].forEach(function (type) {
		window.addEventListener(type, function () {
			jump = null;
		}, { passive: true });
	});
})();

/* --------------------------------------------------------------------------
   Folds and links: a link to something inside a closed fold opens it. Printing
   opens every fold, then restores them.
   -------------------------------------------------------------------------- */
(function () {
	function reveal() {
		if (!window.location.hash) {
			return;
		}
		var target = document.getElementById(decodeURIComponent(window.location.hash.slice(1)));
		var opened = false;
		for (var el = target; el; el = el.parentElement) {
			if (el.tagName === "DETAILS" && !el.open) {
				el.open = true;
				opened = true;
			}
		}
		if (opened) {
			target.scrollIntoView();
		}
	}
	window.addEventListener("hashchange", reveal);
	reveal();

	var saved = [];
	window.addEventListener("beforeprint", function () {
		saved = [];
		document.querySelectorAll(".post-body details").forEach(function (d) {
			saved.push([d, d.open]);
			d.open = true;
		});
	});
	window.addEventListener("afterprint", function () {
		saved.forEach(function (pair) {
			pair[0].open = pair[1];
		});
	});
})();

/* --------------------------------------------------------------------------
   Printing (the browser's print, and _dev/build_pdfs.py, which makes the PDF
   that the PDF buttons download). The printed layout is assets/css/print.css;
   this script gives it what CSS cannot know (running head, URL, date) and
   prints in the light theme with the citation and changelog open, then puts
   the page back as it was.
   -------------------------------------------------------------------------- */
(function () {
	var canonical = document.querySelector('link[rel="canonical"]');
	var url = (canonical ? canonical.href : window.location.href.split("#")[0]).replace(/^https?:\/\//, "");
	var heading = document.querySelector(".series-banner-title");
	var title = heading ? heading.textContent : document.title;

	function cssString(text) {
		return '"' + text.trim().replace(/\s+/g, " ").replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"';
	}
	var page = document.createElement("style");
	page.media = "print";
	// The first page keeps its empty head: restated here because a later @page rule wins over :first in Chromium.
	page.textContent = "@page { @top-left { content: " + cssString(title) + "; } @bottom-left { content: " +
		cssString(url) + "; } } @page :first { @top-left { content: \"\"; } }";
	document.head.appendChild(page);

	var printDate = document.querySelector("[data-print-date]");
	var state = null;
	window.addEventListener("beforeprint", function () {
		state = {
			dark: document.body.classList.contains("theme-dark"),
			scheme: document.documentElement.style.colorScheme,
			folds: []
		};
		document.body.classList.remove("theme-dark");
		document.documentElement.style.colorScheme = "light";
		document.querySelectorAll(".post-cite, .post-changelog").forEach(function (d) {
			state.folds.push([d, d.open]);
			d.open = true;
		});
		if (printDate) {
			printDate.textContent = "Retrieved " + new Date().toLocaleDateString("en-US",
				{ month: "short", day: "numeric", year: "numeric" });
		}
	});
	window.addEventListener("afterprint", function () {
		if (!state) {
			return;
		}
		document.body.classList.toggle("theme-dark", state.dark);
		document.documentElement.style.colorScheme = state.scheme;
		state.folds.forEach(function (pair) {
			pair[0].open = pair[1];
		});
		state = null;
	});
})();

/* --------------------------------------------------------------------------
   Interactive figures (::: interactive in a post). The static image shows until
   the figure scrolls near the screen; then its module (an ES module next to the
   post, default export mount(root, context)) is imported and mounted. If that
   fails, the static image simply stays. The text's formulas are typeset at
   build time; figures typeset theirs live, so KaTeX loads with the first one.
   -------------------------------------------------------------------------- */
(function () {
	var figures = document.querySelectorAll("figure.interactive[data-src]");
	if (!figures.length) {
		return;
	}

	var katexReady;
	function loadKatex() {
		if (!katexReady) {
			katexReady = new Promise(function (done) {
				var script = document.createElement("script");
				script.src = "/assets/plugins/katex/katex.min.js";
				script.onload = script.onerror = done;
				document.head.appendChild(script);
			});
		}
		return katexReady;
	}

	function load(figure) {
		var url = new URL(figure.dataset.src, window.location.href).href;
		loadKatex().then(function () {
			return import(url);
		}).then(function (module) {
			var stage = figure.querySelector(".interactive-stage");
			var root = document.createElement("div");
			root.className = "interactive-live";
			stage.appendChild(root);
			return Promise.resolve(module.default(root, { figure: figure, base: url })).then(function () {
				figure.classList.add("is-live");
			});
		}).catch(function (e) {
			console.warn("Interactive figure failed, keeping the static image:", url, e);
		});
	}

	if ("IntersectionObserver" in window) {
		var observer = new IntersectionObserver(function (entries) {
			entries.forEach(function (entry) {
				if (entry.isIntersecting) {
					observer.unobserve(entry.target);
					load(entry.target);
				}
			});
		}, { rootMargin: "400px 0px" });
		figures.forEach(function (f) {
			observer.observe(f);
		});
	} else {
		figures.forEach(load);
	}
})();

/* Formulas, tables and code wider than the column scroll sideways. While they do, the Tab key reaches them, so that the
   arrow keys can scroll them without a mouse or a touch screen (WCAG 2.1.1). */
(function () {
	var names = [[".katex-display", "Formula, scrolls sideways"], [".table-scroll", "Table, scrolls sideways"], ["pre", "Code, scrolls sideways"]];

	function update() {
		names.forEach(function (n) {
			document.querySelectorAll(".post-body " + n[0]).forEach(function (el) {
				var wide = el.scrollWidth > el.clientWidth + 1 && /auto|scroll/.test(getComputedStyle(el).overflowX);
				if (wide) {
					el.tabIndex = 0;
					el.setAttribute("role", "group");
					el.setAttribute("aria-label", n[1]);
				} else if (el.tabIndex === 0) {
					el.removeAttribute("tabindex");
					el.removeAttribute("role");
					el.removeAttribute("aria-label");
				}
			});
		});
	}

	var timer;
	function later() {
		clearTimeout(timer);
		timer = setTimeout(update, 150);
	}
	window.addEventListener("load", later);
	window.addEventListener("resize", later);
	document.addEventListener("toggle", later, true);  // a fold that opens
	document.fonts.ready.then(later);
})();
