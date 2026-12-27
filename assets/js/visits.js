/* Anonymous visit counts (see legal.html and _dev/analytics/README.md). No cookie, nothing kept in the browser except a visitor's choice not to be
   counted. Sent to the collector: the page opened, then the time read, how far, and which buttons were used.

   Runs on the published site only: a local preview counts nothing (data-test and data-api are for tests).
   Not counted: visitors who said no on the legal page, browsers that send Global Privacy Control, automated browsers.
   The owner opens any page once with ?visits=off in each of their browsers. */
(function () {
	"use strict";
	var KEY = "visits-off", script = document.currentScript, test = script.hasAttribute("data-test");
	var api = script.getAttribute("data-api") || "https://site-visits.ibouftini.workers.dev/visit";
	function off() { try { return localStorage.getItem(KEY) === "1"; } catch (e) { return false; } }
	function choose(no) { try { if (no) { localStorage.setItem(KEY, "1"); } else { localStorage.removeItem(KEY); } } catch (e) { /* storage refused */ } }
	var asked = /[?&]visits=(on|off)\b/.exec(location.search);
	if (asked) { choose(asked[1] === "off"); }

	// The choice on the legal page: a button that says what a press will do.
	Array.prototype.forEach.call(document.querySelectorAll("[data-visits-choice]"), function (button) {
		function show() {
			button.textContent = off() ? "Count my visits again" : "Do not count my visits";
			button.setAttribute("aria-pressed", String(off()));
		}
		button.hidden = false;
		button.addEventListener("click", function () { choose(!off()); show(); });
		show();
	});
	if (!test && (location.hostname !== "ibouftini.github.io" || navigator.webdriver) || navigator.globalPrivacyControl) { return; }

	var IDLE = 60000;  // a minute without a sign of life is not reading
	var view, active, depth, section, load, sent, last = Date.now(), playing = [];

	function send(message) {
		if (off()) { return; }
		message.v = view;
		var body = JSON.stringify(message);
		// Text, so that the browser needs no permission request first. A beacon still leaves when the page closes.
		if (!(navigator.sendBeacon && navigator.sendBeacon(api, body))) {
			fetch(api, { method: "POST", body: body, keepalive: true, credentials: "omit" }).catch(function () {});
		}
	}
	function open() {
		var bytes = crypto.getRandomValues(new Uint8Array(16)), from = "";
		view = Array.prototype.map.call(bytes, function (b) { return (b < 16 ? "0" : "") + b.toString(16); }).join("");
		active = depth = 0;
		section = sent = "";
		try { from = new URL(document.referrer).hostname; } catch (e) { /* opened directly */ }
		send({ t: "view", p: location.pathname, r: from === location.hostname ? "" : from, s: screen.width });
	}
	function end() {
		var now = [active, depth, section].join();
		if (now === sent) { return; }
		sent = now;
		send({ t: "end", a: active, d: depth, h: section, l: load });
	}

	/* Reading: the furthest point of the text, and the last section whose title has come into view.
	   scripts/pages.py lists the same sections. */
	var text = document.querySelector("article.post");  // elsewhere, the whole page
	var titles = document.querySelectorAll(text ? "article.post h2[id]:not(#comments-title)" : ".section-box[id]");
	function look() {
		var box = text && text.getBoundingClientRect();
		var share = box ? (innerHeight - box.top) / Math.max(1, box.height) : (scrollY + innerHeight) / document.documentElement.scrollHeight;
		depth = Math.max(depth, Math.min(100, Math.max(0, Math.round(100 * share))));
		for (var i = titles.length - 1; i >= 0; i--) {
			// At the very end of the page the last section counts, even if it is too short to reach the middle.
			if (share > .99 || titles[i].getBoundingClientRect().top < innerHeight * .6) {
				if (i > reached) { reached = i; section = titles[i].id; }
				break;
			}
		}
	}
	var reached = -1, waiting = false;
	function alive() { last = Date.now(); }
	addEventListener("scroll", function () {
		alive();
		if (!waiting) { waiting = true; setTimeout(function () { waiting = false; look(); }, 200); }
	}, { passive: true });
	["pointerdown", "pointermove", "keydown", "touchstart"].forEach(function (type) { addEventListener(type, alive, { passive: true }); });

	// The chapter reader plays a sound that is not in the page: listening counts, even with the tab in the background.
	var play = HTMLMediaElement.prototype.play;
	HTMLMediaElement.prototype.play = function () {
		if (playing.indexOf(this) < 0) { playing.push(this); }
		return play.apply(this, arguments);
	};
	setInterval(function () {
		var listening = playing.some(function (m) { return !m.paused; });
		if (listening || document.visibilityState === "visible" && Date.now() - last < IDLE) { active++; }
	}, 1000);

	if (window.PerformanceObserver) {
		try {
			new PerformanceObserver(function (list) {
				list.getEntries().forEach(function (e) { load = Math.round(e.startTime); });
			}).observe({ type: "largest-contentful-paint", buffered: true });
		} catch (e) { /* not measured by this browser */ }
	}

	var BUTTONS = [
		[".reader-start-button, .reader-rail-button, .reader-bar-button", "listen"], ["[data-study-prompt]", "learn_with_ai"], ["a[data-pdf]", "pdf"],
		[".share-icon, [data-copy-link]", "share"], [".series-step", "next"],
		["a[href='https://github.com/ibouftini']", "github"], ["a[href*='linkedin.com/in/']", "linkedin"], ["a[href^='mailto:']", "email"]
	];
	function used(e) {
		var target = e.target instanceof Element ? e.target : null;
		if (!target || e.type === "auxclick" && e.button !== 1) { return; }  // the middle button opens a new tab
		var found = BUTTONS.filter(function (b) { return target.closest(b[0]); })[0];
		if (found) { send({ t: "act", n: found[1] }); return; }
		// Another site, a PDF, a notebook, or a separate site of mine (opened in a new tab): which one, without anything after ? or #.
		// The pages of this site count themselves.
		var link = target.closest("a[href]"), own = link && link.host === location.host;
		if (!link || (own ? !(/\.(pdf|ipynb)$/.test(link.pathname) || link.target === "_blank") : link.protocol !== "https:")) { return; }
		send({ t: "act", n: "link", u: (own ? "ibouftini.github.io" : link.host) + link.pathname });
	}
	document.addEventListener("click", used, true);
	document.addEventListener("auxclick", used, true);
	document.addEventListener("play", function (e) {
		if (e.target instanceof HTMLVideoElement) {
			if (playing.indexOf(e.target) < 0) { playing.push(e.target); }
			send({ t: "act", n: "demo" });
		}
	}, true);
	document.addEventListener("submit", function (e) {
		if (e.target instanceof Element && e.target.closest(".post-comments")) { send({ t: "act", n: "comment" }); }
	}, true);

	document.addEventListener("visibilitychange", function () {
		if (document.visibilityState === "hidden") { look(); end(); } else { alive(); }
	});
	addEventListener("pagehide", end);
	addEventListener("pageshow", function (e) { if (e.persisted) { reached = -1; load = 0; open(); look(); } });
	open();
	look();
})();
