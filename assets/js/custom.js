"use strict";

/* Where in-page jumps stop: --sticky-top in custom.css (below the fixed bar on phones, below the header on desktop). */
function stickyTop() {
	return parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--sticky-top")) || 24;
}

/* The part of the page being read, as an index into targets (sections or headings, in page order): the last one
   whose top has passed a line 30% down the window below --sticky-top. Once the page cannot scroll any further,
   the last one whose top is on screen, since a short last part never reaches the line. Targets side by side
   share a top: the first of them wins. Used by every nav that marks where the reader is (here and post.js). */
function readingIndex(targets) {
	var top = stickyTop();
	var line = top + (window.innerHeight - top) * 0.3;
	var atBottom = window.scrollY > 0 &&
		window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 2;
	var active = -1;
	var best = -Infinity;
	targets.forEach(function (el, i) {
		if (!el) {
			return;
		}
		var y = el.getBoundingClientRect().top;
		var reached = y <= line || (atBottom && y < window.innerHeight);
		if (active < 0 || (reached && y > best + 1)) {
			active = i;
			best = y;
		}
	});
	return active;
}

/* A part picked in a nav stays marked until the reader scrolls by hand: the jump to it can stop short of the
   reading line (near the end of the page) or show the next part as well. The callback runs on that first
   scroll by hand (wheel, touch, key or mouse button). */
function onHandScroll(callback) {
	["wheel", "touchstart", "keydown", "mousedown"].forEach(function (type) {
		window.addEventListener(type, callback, { passive: true });
	});
}

/* --------------------------------------------------------------------------
   Theme toggle
   assets/js/theme-init.js, loaded at the top of <body>, applies the theme
   before the first paint. This file wires up the toggle buttons and keeps
   everything in sync.
   Default: follow the visitor's system setting. A click stores an explicit
   choice; picking the system theme again goes back to following the system.
   -------------------------------------------------------------------------- */
(function () {
	var KEY = "theme";
	var body = document.body;
	var system = window.matchMedia("(prefers-color-scheme: dark)");
	var buttons = document.querySelectorAll(".theme-button");
	var themeColor = document.querySelector('meta[name="theme-color"]');

	function systemTheme() {
		return system.matches ? "dark" : "light";
	}

	function savedTheme() {
		try {
			var t = localStorage.getItem(KEY);
			return t === "light" || t === "dark" ? t : null;
		} catch (e) {
			return null;
		}
	}

	function saveTheme(theme) {
		try {
			if (theme === systemTheme()) {
				localStorage.removeItem(KEY);
			} else {
				localStorage.setItem(KEY, theme);
			}
		} catch (e) {}
	}

	function apply(theme) {
		var dark = theme === "dark";
		body.classList.toggle("theme-dark", dark);
		document.documentElement.style.colorScheme = theme;
		if (themeColor) {
			themeColor.content = dark ? "#000000" : "#f2f5f8";
		}
		// Images with a dark-theme variant: <img src="light.png" data-src-dark="dark.png">
		document.querySelectorAll("img[data-src-dark]").forEach(function (img) {
			if (!img.dataset.srcLight) {
				img.dataset.srcLight = img.getAttribute("src");
			}
			img.setAttribute("src", dark ? img.dataset.srcDark : img.dataset.srcLight);
		});
		buttons.forEach(function (button) {
			button.setAttribute("aria-pressed", dark ? "true" : "false");
			button.title = dark ? "Switch to light theme" : "Switch to dark theme";
		});
	}

	// Reveal the new theme as a circle growing from the button that was clicked.
	function switchTheme(theme, origin) {
		var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
		if (!document.startViewTransition || reduceMotion || !origin) {
			apply(theme);
			return;
		}
		var rect = origin.getBoundingClientRect();
		var x = rect.left + rect.width / 2;
		var y = rect.top + rect.height / 2;
		var radius = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
		document.startViewTransition(function () {
			apply(theme);
		}).ready.then(function () {
			document.documentElement.animate(
				{ clipPath: ["circle(0px at " + x + "px " + y + "px)", "circle(" + radius + "px at " + x + "px " + y + "px)"] },
				{ duration: 550, easing: "cubic-bezier(.4, 0, .2, 1)", pseudoElement: "::view-transition-new(root)" }
			);
		});
	}

	apply(savedTheme() || systemTheme());

	buttons.forEach(function (button) {
		button.addEventListener("click", function () {
			var next = body.classList.contains("theme-dark") ? "light" : "dark";
			saveTheme(next);
			switchTheme(next, button);
		});
	});

	system.addEventListener("change", function () {
		if (!savedTheme()) {
			apply(systemTheme());
		}
	});

	// Keep other open tabs in sync.
	window.addEventListener("storage", function (e) {
		if (e.key === KEY) {
			apply(savedTheme() || systemTheme());
		}
	});
})();

/* --------------------------------------------------------------------------
   Side menu: the three dots open it; the close button or a click anywhere
   outside closes it.
   -------------------------------------------------------------------------- */
(function () {
	var menu = document.querySelector(".toggle-menu");
	var dots = document.querySelector(".menu-dots");
	var close = document.querySelector(".toggle-close");
	if (!menu || !dots) {
		return;
	}
	function setOpen(open) {
		menu.classList.toggle("show", open);
		dots.classList.toggle("active", open);
	}
	dots.addEventListener("click", function () {
		setOpen(!menu.classList.contains("show"));
	});
	if (close) {
		close.addEventListener("click", function () {
			setOpen(false);
		});
	}
	document.addEventListener("click", function (e) {
		if (!e.target.closest(".toggle-menu, .menu-dots")) {
			setOpen(false);
		}
	});
})();

/* --------------------------------------------------------------------------
   Section pages (homepage, CV, project pages: [data-spy]): the section nav
   marks the section being read (readingIndex above), or the one just picked
   in it. Its links jump to just below the header (desktop) or the fixed bar
   (phones and tablets) and leave the address bar alone.
   -------------------------------------------------------------------------- */
(function () {
	if (!document.querySelector("[data-spy]")) {
		return;
	}
	var links = Array.prototype.slice.call(document.querySelectorAll('.section-nav a[href^="#"]'));
	var sections = links.map(function (link) {
		return document.getElementById(link.hash.slice(1));
	});
	var current = -1;
	var picked = -1;

	function mark(i) {
		if (i === current) {
			return;
		}
		current = i;
		links.forEach(function (link, j) {
			link.classList.toggle("active", j === i);
		});
	}
	links.forEach(function (link, i) {
		link.addEventListener("click", function (e) {
			e.preventDefault();
			if (sections[i]) {
				window.scrollTo(0, sections[i].getBoundingClientRect().top + window.scrollY - stickyTop());
				picked = i;
				mark(i);
			}
		});
	});
	onHandScroll(function () {
		picked = -1;
	});

	function spy() {
		if (picked < 0) {
			mark(readingIndex(sections));
		}
	}
	window.addEventListener("scroll", spy, { passive: true });
	window.addEventListener("resize", spy);
	spy();
})();

/* --------------------------------------------------------------------------
   Close the side menu after following one of its in-page links.
   -------------------------------------------------------------------------- */
(function () {
	var menu = document.querySelector(".toggle-menu");
	var dots = document.querySelector(".menu-dots");
	if (!menu) {
		return;
	}
	menu.querySelectorAll('a[href*="#"]').forEach(function (link) {
		link.addEventListener("click", function () {
			menu.classList.remove("show");
			if (dots) {
				dots.classList.remove("active");
			}
		});
	});
})();

/* --------------------------------------------------------------------------
   Contact card: email, phone, LinkedIn and GitHub, always shown together.
   Every [data-contact-card] element is filled from CONTACTS below, so the
   side menu, the homepage and the CV page list the same three rows.
   The email address is public and shown as soon as the page loads. It is
   stored here reversed and base64 encoded, so bots that search the source for
   addresses find nothing.
   -------------------------------------------------------------------------- */
(function () {
	var CONTACTS = [
		{ key: "email", label: "Email", icon: "bi-envelope-fill", data: "bW9jLmxpYW1nQG9ycC5pbml0ZnVvYmVkYW1p", name: "email" },
		{ key: "linkedin", label: "LinkedIn", icon: "bi-linkedin", href: "https://www.linkedin.com/in/imade-bouftini", text: "imade-bouftini" },
		{ key: "github", label: "GitHub", icon: "bi-github", href: "https://github.com/ibouftini", text: "ibouftini" }
	];
	var canCopy = !!(navigator.clipboard && window.isSecureContext);

	function decode(data) {
		return atob(data).split("").reverse().join("");
	}

	function copyButton(value, name) {
		var copy = document.createElement("button");
		copy.type = "button";
		copy.className = "copy-button";
		copy.title = "Copy " + name;
		copy.setAttribute("aria-label", "Copy " + name);
		copy.innerHTML = '<i class="bi bi-copy" aria-hidden="true"></i>';
		copy.addEventListener("click", function () {
			navigator.clipboard.writeText(value).then(function () {
				copy.classList.add("copied");
				copy.title = "Copied";
				copy.firstChild.className = "bi bi-check2";
				setTimeout(function () {
					copy.classList.remove("copied");
					copy.title = "Copy " + name;
					copy.firstChild.className = "bi bi-copy";
				}, 1600);
			});
		});
		return copy;
	}

	function emailLink(contact) {
		var value = decode(contact.data);
		var wrap = document.createElement("span");
		var link = document.createElement("a");
		wrap.className = "contact-email";
		link.href = "mailto:" + value;
		link.textContent = value;
		wrap.appendChild(link);
		if (canCopy) {
			wrap.appendChild(copyButton(value, contact.name));
		}
		return wrap;
	}

	function row(contact) {
		var item = document.createElement("li");
		var value = document.createElement("span");
		item.className = "contact-item";
		item.innerHTML = '<span class="contact-icon" aria-hidden="true"><i class="bi ' + contact.icon + '"></i></span>' +
			'<span class="contact-label">' + contact.label + "</span>";
		value.className = "contact-value";
		if (contact.href) {
			value.innerHTML = '<a href="' + contact.href + '" target="_blank" rel="noopener me">' + contact.text + "</a>";
		} else {
			value.appendChild(emailLink(contact));
		}
		item.appendChild(value);
		return item;
	}

	document.querySelectorAll("[data-contact-card]").forEach(function (card) {
		var list = document.createElement("ul");
		list.className = "contact-list";
		CONTACTS.forEach(function (contact) {
			list.appendChild(row(contact));
		});
		card.appendChild(list);
	});

})();

/* --------------------------------------------------------------------------
   Navigation that follows the reader, on every page and at every width:
   - phones and tablets: the in-page bar (sections, index or contents)
     sticks to the top once the header has scrolled away, and follows
     resizes.
   - phones and tablets: a copy of the three dots sits at the end of that
     bar, so the pages menu is always one tap away.
   (Desktop: the header with the page links stays at the top of the window
   and the floating dots are hidden, custom.css; in-page navigation is the
   sticky left column.)
   -------------------------------------------------------------------------- */
(function () {
	var header = document.getElementById("header");
	var dots = header && header.querySelector(".menu-dots");
	var menu = document.querySelector(".toggle-menu");
	if (!dots || !menu) {
		return;
	}
	var root = document.documentElement;
	var bars = document.querySelectorAll(".section-nav, .post-toc-bar");
	var narrow = window.matchMedia("(max-width: 991.98px)");
	var float = dots.cloneNode(true);
	float.classList.add("menu-dots-float");
	float.classList.remove("active");
	float.setAttribute("tabindex", "-1");
	float.addEventListener("click", function (e) {
		e.stopPropagation();
		dots.click();
	});
	document.body.appendChild(float);

	// Mirror the open state of the menu, whichever control opened or closed it.
	new MutationObserver(function () {
		float.classList.toggle("active", menu.classList.contains("show"));
	}).observe(menu, { attributes: true, attributeFilter: ["class"] });

	function measureBars() {
		bars.forEach(function (bar) {
			// Closed height only: an open contents bar is as tall as its list, and the dots would cover it
			if (bar.offsetHeight && !bar.open) {
				root.style.setProperty("--bar-height", bar.offsetHeight + "px");
			}
		});
	}
	function measure() {
		root.style.setProperty("--dots-right", (root.clientWidth - dots.getBoundingClientRect().right) + "px");
		measureBars();
		update();
	}
	// The floating dots take the bar's height whenever it changes, not only on a window resize: the bar can
	// still be settling when the resize event fires.
	if (window.ResizeObserver) {
		var watch = new ResizeObserver(measureBars);
		bars.forEach(function (bar) {
			watch.observe(bar);
		});
	}
	function update() {
		var floating = window.scrollY >= header.offsetHeight;
		document.body.classList.toggle("menu-floating", floating);
		bars.forEach(function (bar) {
			bar.classList.toggle("fixed", floating && narrow.matches);
		});
		float.setAttribute("tabindex", floating ? "0" : "-1");
		float.setAttribute("aria-hidden", floating ? "false" : "true");
	}
	window.addEventListener("scroll", update, { passive: true });
	window.addEventListener("resize", measure);
	measure();
})();

/* --------------------------------------------------------------------------
   Listing pages (courses.html, blog.html): the index in the left column and
   in the sticky bar highlights where the reader is, and its links (and a
   link from another page, such as courses.html#course-generative-models)
   land below the sticky bar on phones and tablets.
   -------------------------------------------------------------------------- */
(function () {
	var page = document.querySelector(".listing");
	if (!page) {
		return;
	}
	var navs = document.querySelectorAll("[data-index]");
	var picked = null;  // the entry just picked in an index, marked until the reader scrolls by hand

	function scrollToTarget(el) {
		window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - stickyTop());
		picked = el;
		spy();
	}

	navs.forEach(function (nav) {
		nav.querySelectorAll('a[href^="#"]').forEach(function (link) {
			link.addEventListener("click", function (e) {
				var target = document.getElementById(link.hash.slice(1));
				if (target) {
					e.preventDefault();
					scrollToTarget(target);
					history.replaceState(null, "", link.hash);
				}
			});
		});
	});
	onHandScroll(function () {
		picked = null;
	});

	// Mark the index entry of the part of the page being read (readingIndex), or the one just picked, unless the
	// cards slide: then the card in view (.is-current, set by the slider below) wins.
	function spy() {
		navs.forEach(function (nav) {
			var links = Array.prototype.slice.call(nav.querySelectorAll('a[href^="#"]'));
			var targets = links.map(function (link) {
				return document.getElementById(link.hash.slice(1));
			});
			var active = picked ? targets.indexOf(picked) : readingIndex(targets);
			targets.forEach(function (target, i) {
				if (target && target.classList.contains("is-current")) {
					active = i;
				}
			});
			links.forEach(function (link, i) {
				link.classList.toggle("active", i === active);
			});
		});
	}
	window.addEventListener("scroll", spy, { passive: true });
	document.addEventListener("projectslide", spy);
	spy();

	var hashTarget = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
	if (hashTarget) {
		requestAnimationFrame(function () {
			scrollToTarget(hashTarget);
		});
	}
})();

/* --------------------------------------------------------------------------
   Page transition, after the template's fade. Each page opens under a layer
   in the page colour that fades out (pure CSS, see custom.css). Following a
   link to another page in the same tab fades the layer back in while the
   next page loads. In-page links, new tabs, downloads, PDFs, mailto: and
   tel: links are left alone.
   -------------------------------------------------------------------------- */
(function () {
	var root = document.documentElement;
	var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
	var timer;
	document.addEventListener("click", function (e) {
		if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || reduce.matches) {
			return;
		}
		var link = e.target.closest("a[href]");
		if (!link || (link.target && link.target !== "_self") || link.hasAttribute("download")) {
			return;
		}
		var url = new URL(link.href, location.href);
		if (!/^https?:$/.test(url.protocol) || /\.pdf$/i.test(url.pathname)) {
			return;
		}
		if (url.origin === location.origin && url.pathname === location.pathname && url.search === location.search && url.hash) {
			return;
		}
		root.classList.add("page-leaving");
		// If the browser stays on this page after all, uncover it.
		clearTimeout(timer);
		timer = setTimeout(function () {
			root.classList.remove("page-leaving");
		}, 5000);
	});
	// Back/forward cache: the page comes back covered, so fade it in again.
	window.addEventListener("pageshow", function (e) {
		if (e.persisted) {
			clearTimeout(timer);
			root.classList.remove("page-leaving");
		}
	});
})();

/* --------------------------------------------------------------------------
   Back-to-top button, shown after one screen of scrolling (style: custom.css).
   -------------------------------------------------------------------------- */
(function () {
	var button = document.createElement("button");
	button.type = "button";
	button.className = "back-to-top";
	button.title = "Back to top";
	button.setAttribute("aria-label", "Back to top");
	button.innerHTML = '<i class="bi bi-arrow-up" aria-hidden="true"></i>';
	document.body.appendChild(button);

	var footer = document.querySelector(".site-footer");
	function update() {
		button.classList.toggle("is-visible", window.scrollY > window.innerHeight);
		// Near the end of the page the button rises with the footer instead of covering its links.
		var lift = footer ? Math.max(0, window.innerHeight - footer.getBoundingClientRect().top) : 0;
		button.style.setProperty("--footer-lift", Math.round(lift) + "px");
	}
	button.addEventListener("click", function () {
		var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
		window.scrollTo({ top: 0, behavior: reduce ? "auto" : "smooth" });
	});
	window.addEventListener("scroll", update, { passive: true });
	window.addEventListener("resize", update);
	update();
})();

/* --------------------------------------------------------------------------
   Project cards (projects.html, homepage): on phones and tablets the cards
   form a row that slides sideways one card at a time (CSS scroll snap, so
   swiping works without this script). This wires the round arrows on each
   side (hidden at either end), marks the card in view (.is-current, for the
   index of projects.html) and slides to a card when a link points at it.
   On desktop the cards stand two by two and the arrows are hidden.
   -------------------------------------------------------------------------- */
(function () {
	var reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
	var narrow = window.matchMedia("(max-width: 991.98px)");
	document.querySelectorAll(".project-grid").forEach(function (grid) {
		var track = grid.querySelector(".project-cards");
		var cards = track ? Array.prototype.slice.call(track.children) : [];
		var prev = grid.querySelector('[data-step="-1"]');
		var next = grid.querySelector('[data-step="1"]');
		if (!cards.length || !prev || !next) {
			return;
		}
		grid.classList.add("has-slider");

		function centre(card) {
			return card.offsetLeft + card.offsetWidth / 2;
		}
		function current() {
			var middle = track.scrollLeft + track.clientWidth / 2;
			var best = 0;
			cards.forEach(function (card, i) {
				if (Math.abs(centre(card) - middle) < Math.abs(centre(cards[best]) - middle)) {
					best = i;
				}
			});
			return best;
		}
		function go(i) {
			var card = cards[Math.max(0, Math.min(cards.length - 1, i))];
			track.scrollTo({ left: centre(card) - track.clientWidth / 2, behavior: reduce.matches ? "auto" : "smooth" });
		}
		function update() {
			var i = current();
			cards.forEach(function (card, j) {
				card.classList.toggle("is-current", narrow.matches && j === i);
			});
			prev.disabled = i === 0;
			next.disabled = i === cards.length - 1;
			document.dispatchEvent(new Event("projectslide"));
		}

		prev.addEventListener("click", function () {
			go(current() - 1);
		});
		next.addEventListener("click", function () {
			go(current() + 1);
		});
		document.addEventListener("click", function (e) {
			var link = e.target.closest('a[href^="#"]');
			var i = link ? cards.findIndex(function (card) {
				return card.id && "#" + card.id === link.hash;
			}) : -1;
			if (i >= 0 && narrow.matches) {
				go(i);
			}
		});

		var queued = false;
		track.addEventListener("scroll", function () {
			if (!queued) {
				queued = true;
				requestAnimationFrame(function () {
					queued = false;
					update();
				});
			}
		}, { passive: true });
		window.addEventListener("resize", update);
		var start = location.hash ? cards.findIndex(function (card) {
			return card.id && "#" + card.id === decodeURIComponent(location.hash);
		}) : -1;
		if (start > 0 && narrow.matches) {
			track.scrollLeft = centre(cards[start]) - track.clientWidth / 2;
		}
		update();
	});
})();
