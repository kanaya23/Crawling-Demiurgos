/* ==========================================================================
   DEMIURGOS / CRAWLER ART LAYER
   Loads the generated plate catalog, drives the hero plate deck, the canvas
   row-reveal, the nine-plate matrix, terminal tabs and scroll reveals.
   ========================================================================== */

(function () {
  'use strict';

  var catalogUrl = '/static/art/catalog.json';
  var reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var state = {
    catalog: null,
    style: 'math_circuit',
    columns: 140,
    autoIndex: 0,
    autoTimer: null,
    paused: false,
    userSelected: false,
    asciiCache: Object.create(null),
    revealFrame: 0
  };

  function $(id) { return document.getElementById(id); }

  function findStyle(styleId) {
    if (!state.catalog) return null;
    return state.catalog.styles.filter(function (item) { return item.id === styleId; })[0] || null;
  }

  function findPlate(styleId, columns) {
    if (!state.catalog) return null;
    var plates = state.catalog.plates.filter(function (item) {
      return item.style === styleId && item.columns === columns;
    });
    if (plates.length) return plates[0];
    var fallback = state.catalog.plates.filter(function (item) { return item.style === styleId; });
    return fallback[0] || state.catalog.plates[0] || null;
  }

  function plateFor(styleId, columns) {
    var plate = findPlate(styleId, columns);
    return plate ? plate.file : '/static/art/crawler_math_circuit_140w.png';
  }

  function labelFor(styleId) {
    var style = findStyle(styleId);
    return style ? style.label : styleId.replace(/_/g, ' ');
  }

  function paletteFor(styleId) {
    var style = findStyle(styleId);
    return style ? style.palette : '';
  }

  // ---------------------------------------------------------------------
  // ASCII
  // ---------------------------------------------------------------------
  function asciiPath(styleId, columns) {
    var plate = findPlate(styleId, columns);
    return plate && plate.ascii ? plate.ascii : null;
  }

  function loadAscii(styleId, columns) {
    var path = asciiPath(styleId, columns);
    if (!path) return Promise.resolve('');
    if (state.asciiCache[path]) return Promise.resolve(state.asciiCache[path]);
    return fetch(path, { cache: 'force-cache' })
      .then(function (res) { return res.ok ? res.text() : ''; })
      .then(function (text) {
        state.asciiCache[path] = text;
        return text;
      })
      .catch(function () { return ''; });
  }

  function paintAscii(target, styleId, columns) {
    if (!target) return;
    loadAscii(styleId, columns).then(function (text) {
      if (text) target.textContent = text;
    });
  }

  // ---------------------------------------------------------------------
  // Hero plate deck
  // ---------------------------------------------------------------------
  function buildStyleRail() {
    var rail = $('plate-styles');
    if (!rail || !state.catalog) return;
    rail.innerHTML = '';
    state.catalog.styles.forEach(function (style) {
      var thumb = findPlate(style.id, 38);
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'plate-style';
      button.setAttribute('role', 'tab');
      button.setAttribute('aria-label', style.label);
      button.setAttribute('title', style.label + ' / ' + style.palette);
      button.dataset.style = style.id;
      if (thumb) {
        var image = document.createElement('img');
        image.src = thumb.file;
        image.alt = '';
        image.loading = 'lazy';
        image.decoding = 'async';
        button.appendChild(image);
      } else {
        button.textContent = style.label.slice(0, 2);
      }
      button.addEventListener('click', function () {
        state.userSelected = true;
        stopAutoCycle();
        setHeroPlate(style.id, state.columns, true);
      });
      rail.appendChild(button);
    });
    updateStyleSelection();
  }

  function buildSizeRail() {
    var rail = $('plate-sizes');
    if (!rail || !state.catalog) return;
    rail.innerHTML = '';
    state.catalog.sizes.forEach(function (columns) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'plate-size';
      button.dataset.columns = String(columns);
      button.setAttribute('role', 'tab');
      button.textContent = String(columns);
      button.addEventListener('click', function () {
        state.userSelected = true;
        stopAutoCycle();
        setHeroPlate(state.style, Number(columns), true);
      });
      rail.appendChild(button);
    });
    updateSizeSelection();
  }

  function updateStyleSelection() {
    var rail = $('plate-styles');
    if (!rail) return;
    Array.prototype.forEach.call(rail.querySelectorAll('.plate-style'), function (button) {
      var active = button.dataset.style === state.style;
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
    });
  }

  function updateSizeSelection() {
    var rail = $('plate-sizes');
    if (!rail) return;
    Array.prototype.forEach.call(rail.querySelectorAll('.plate-size'), function (button) {
      var active = Number(button.dataset.columns) === Number(state.columns);
      button.classList.toggle('is-active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
    });
  }

  function setHeroPlate(styleId, columns, animate) {
    state.style = styleId;
    state.columns = Number(columns);
    var image = $('plate-img');
    var plate = findPlate(styleId, state.columns);
    if (!image || !plate) return;
    image.src = plate.file;
    image.alt = '';
    $('plate-caption').textContent = labelFor(styleId).toUpperCase();
    $('plate-columns').textContent = state.columns + ' COLUMNS';
    $('plate-stamp-style').textContent = labelFor(styleId).toUpperCase();
    $('plate-eyebrow').textContent = 'PLATE ' + String(state.catalog.styles.findIndex(function (s) { return s.id === styleId; }) + 1).padStart(2, '0') + ' / CRAWLER MATRIX';
    updateStyleSelection();
    updateSizeSelection();
    paintAscii($('hero-ascii'), styleId, 38);
    paintAscii($('specimen-ascii'), styleId, 70);
    if (animate !== false) revealPlate(image);
  }

  function revealPlate(image) {
    var canvas = $('plate-canvas');
    if (!canvas || !image) return;
    if (reduceMotion) {
      image.style.opacity = '1';
      return;
    }
    var frame = canvas.parentElement;
    if (!frame) return;
    var start = function () {
      var rect = frame.getBoundingClientRect();
      if (rect.width < 10 || rect.height < 10) return;
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(rect.width * dpr);
      canvas.height = Math.floor(rect.height * dpr);
      canvas.style.padding = '0';
      var ctx = canvas.getContext('2d');
      if (!ctx) return;
      var pad = Math.min(rect.width, rect.height) * 0.05;
      var availW = rect.width - pad * 2;
      var availH = rect.height - pad * 2;
      var scale = Math.min(availW / image.naturalWidth, availH / image.naturalHeight);
      var drawW = image.naturalWidth * scale;
      var drawH = image.naturalHeight * scale;
      var dx = (rect.width - drawW) / 2;
      var dy = (rect.height - drawH) / 2;
      image.style.opacity = '0';
      var duration = 950;
      var started = performance.now();
      if (state.revealFrame) cancelAnimationFrame(state.revealFrame);
      var draw = function (now) {
        var progress = Math.min(1, (now - started) / duration);
        var visible = drawH * progress;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, rect.width, rect.height);
        ctx.save();
        ctx.beginPath();
        ctx.rect(dx, dy, drawW, Math.max(0, visible));
        ctx.clip();
        ctx.drawImage(image, dx, dy, drawW, drawH);
        ctx.restore();
        if (progress < 1) {
          var scanY = dy + visible;
          ctx.fillStyle = 'rgba(242,242,242,0.5)';
          ctx.fillRect(dx, scanY, drawW, 1);
          state.revealFrame = requestAnimationFrame(draw);
        } else {
          image.style.opacity = '1';
          ctx.clearRect(0, 0, rect.width, rect.height);
          state.revealFrame = 0;
        }
      };
      state.revealFrame = requestAnimationFrame(draw);
    };
    if (image.complete && image.naturalWidth) {
      start();
    } else {
      image.addEventListener('load', start, { once: true });
    }
  }

  function startAutoCycle() {
    if (reduceMotion || state.autoTimer) return;
    var sequence = ['math_circuit', 'unicode_blocks', 'solid_silhouette', 'directional_vectors'];
    state.autoTimer = window.setInterval(function () {
      if (state.paused || state.userSelected || document.hidden) return;
      state.autoIndex = (state.autoIndex + 1) % sequence.length;
      setHeroPlate(sequence[state.autoIndex], state.columns, true);
    }, 8000);
  }

  function stopAutoCycle() {
    if (state.autoTimer) {
      window.clearInterval(state.autoTimer);
      state.autoTimer = null;
    }
  }

  // ---------------------------------------------------------------------
  // Art matrix
  // ---------------------------------------------------------------------
  function buildPlateGrid() {
    var grid = $('plate-grid');
    if (!grid || !state.catalog) return;
    grid.innerHTML = '';
    state.catalog.styles.forEach(function (style) {
      var plate = findPlate(style.id, 70);
      var card = document.createElement('article');
      card.className = 'plate-card';
      card.setAttribute('role', 'button');
      card.setAttribute('tabindex', '0');
      card.setAttribute('aria-label', style.label + ' plate');
      card.innerHTML =
        '<div class="plate-card__frame">' +
          '<img src="' + (plate ? plate.file : '') + '" alt="" loading="lazy" decoding="async">' +
        '</div>' +
        '<div class="plate-card__meta">' +
          '<span class="plate-card__name">' + style.label + '</span>' +
          '<span class="plate-card__palette">' + style.palette + '</span>' +
        '</div>' +
        '<div class="plate-card__foot">' +
          '<span class="label label-dim">' + style.note + '</span>' +
          '<span class="label label-dim">70W</span>' +
        '</div>';
      var open = function () { openViewer(style.id, 140); };
      card.addEventListener('click', open);
      card.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          open();
        }
      });
      grid.appendChild(card);
    });
  }

  // ---------------------------------------------------------------------
  // Plate viewer
  // ---------------------------------------------------------------------
  var viewerStyle = 'math_circuit';
  var viewerColumns = 140;

  function openViewer(styleId, columns) {
    var modal = $('plate-viewer');
    if (!modal) return;
    viewerStyle = styleId;
    viewerColumns = Number(columns);
    buildViewerSizes();
    updateViewer();
    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
    document.body.classList.add('is-locked');
    var close = $('plate-viewer-close');
    if (close) close.focus();
  }

  function closeViewer() {
    var modal = $('plate-viewer');
    if (!modal) return;
    modal.classList.remove('is-open');
    modal.setAttribute('aria-hidden', 'true');
    if (!$('drawer-backdrop').classList.contains('is-open')) document.body.classList.remove('is-locked');
  }

  function buildViewerSizes() {
    var rail = $('plate-viewer-sizes');
    if (!rail || !state.catalog) return;
    rail.innerHTML = '';
    state.catalog.sizes.forEach(function (columns) {
      var button = document.createElement('button');
      button.type = 'button';
      button.className = 'plate-size';
      button.textContent = String(columns);
      button.addEventListener('click', function () {
        viewerColumns = Number(columns);
        updateViewer();
      });
      rail.appendChild(button);
    });
  }

  function updateViewer() {
    var plate = findPlate(viewerStyle, viewerColumns);
    var image = $('plate-viewer-img');
    if (plate && image) {
      image.src = plate.file;
      image.alt = '';
    }
    var name = $('plate-viewer-name');
    if (name) name.textContent = labelFor(viewerStyle).toUpperCase();
    var meta = $('plate-viewer-meta');
    if (meta) meta.textContent = viewerColumns + ' COLUMNS / ' + (plate ? plate.width + ' x ' + plate.height : '--');
    var caption = $('plate-viewer-caption');
    if (caption) caption.textContent = 'INK: PAPER / SOURCE: CRAWLER ART ARCHIVE / STYLE: ' + paletteFor(viewerStyle);
    var ascii = $('plate-viewer-ascii');
    if (ascii) {
      loadAscii(viewerStyle, 70).then(function (text) { if (text) ascii.textContent = text; });
    }
    var rail = $('plate-viewer-sizes');
    if (rail) {
      Array.prototype.forEach.call(rail.querySelectorAll('.plate-size'), function (button) {
        button.classList.toggle('is-active', Number(button.textContent) === viewerColumns);
      });
    }
  }

  // ---------------------------------------------------------------------
  // Terminal tabs / copy
  // ---------------------------------------------------------------------
  function initTerminal() {
    var tabs = document.querySelectorAll('.terminal__tab');
    var command = $('terminal-cmd');
    Array.prototype.forEach.call(tabs, function (tab) {
      tab.setAttribute('aria-selected', tab.classList.contains('is-active') ? 'true' : 'false');
      tab.addEventListener('click', function () {
        Array.prototype.forEach.call(tabs, function (other) {
          other.classList.remove('is-active');
          other.setAttribute('aria-selected', 'false');
        });
        tab.classList.add('is-active');
        tab.setAttribute('aria-selected', 'true');
        if (command) command.textContent = tab.dataset.command || '';
      });
    });
    var copy = $('terminal-copy');
    if (copy) {
      copy.addEventListener('click', function () {
        var text = command ? command.textContent : '';
        var done = function () {
          copy.textContent = 'COPIED';
          window.setTimeout(function () { copy.textContent = 'COPY'; }, 1200);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done).catch(function () {});
        } else {
          var area = document.createElement('textarea');
          area.value = text;
          area.style.position = 'fixed';
          area.style.opacity = '0';
          document.body.appendChild(area);
          area.select();
          try { document.execCommand('copy'); done(); } catch (error) {}
          area.remove();
        }
      });
    }
  }

  // ---------------------------------------------------------------------
  // Reveals and masthead
  // ---------------------------------------------------------------------
  function initReveals() {
    var targets = document.querySelectorAll('[data-reveal]');
    if (reduceMotion || !('IntersectionObserver' in window)) {
      Array.prototype.forEach.call(targets, function (element) { element.classList.add('is-in'); });
      return;
    }
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-in');
          observer.unobserve(entry.target);
        }
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    Array.prototype.forEach.call(targets, function (element, index) {
      element.style.transitionDelay = Math.min(index % 3, 2) * 70 + 'ms';
      var rect = element.getBoundingClientRect();
      if (rect.top < window.innerHeight * 0.98) {
        element.classList.add('is-in');
      } else {
        observer.observe(element);
      }
    });
  }

  function initMasthead() {
    var masthead = $('masthead');
    if (!masthead) return;
    var onScroll = function () {
      masthead.classList.toggle('is-stuck', window.scrollY > 48);
    };
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
  }

  function initProtocolAscii() {
    var blocks = document.querySelectorAll('[data-ascii-style]');
    Array.prototype.forEach.call(blocks, function (block) {
      var style = block.dataset.asciiStyle;
      loadAscii(style, 38).then(function (text) { if (text) block.textContent = text; });
    });
  }

  // ---------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------
  function init() {
    fetch(catalogUrl, { cache: 'force-cache' })
      .then(function (response) {
        if (!response.ok) throw new Error('catalog HTTP ' + response.status);
        return response.json();
      })
      .then(function (catalog) {
        state.catalog = catalog;
        buildStyleRail();
        buildSizeRail();
        buildPlateGrid();
        setHeroPlate(state.style, state.columns, true);
        startAutoCycle();
      })
      .catch(function (error) {
        console.warn('[DemiUrgos] Art catalog unavailable:', error);
        var image = $('plate-img');
        if (image) image.src = '/static/art/crawler_math_circuit_140w.png';
        paintAscii($('hero-ascii'), 'math_circuit', 38);
      });

    initTerminal();
    initReveals();
    initMasthead();
    initProtocolAscii();

    var stage = $('plate-stage');
    if (stage) {
      stage.addEventListener('pointerenter', function () { state.paused = true; });
      stage.addEventListener('pointerleave', function () { state.paused = false; });
      stage.addEventListener('focusin', function () { state.paused = true; });
      stage.addEventListener('focusout', function () { state.paused = false; });
    }

    var viewer = $('plate-viewer');
    if (viewer) {
      viewer.addEventListener('click', function (event) {
        if (event.target === viewer) closeViewer();
      });
      var close = $('plate-viewer-close');
      if (close) close.addEventListener('click', closeViewer);
    }

    document.addEventListener('keydown', function (event) {
      if (event.key !== 'Escape') return;
      if (viewer && viewer.classList.contains('is-open')) closeViewer();
    });

    window.addEventListener('resize', function () {
      if (!state.revealFrame) {
        var image = $('plate-img');
        if (image) image.style.opacity = '1';
      }
    });
  }

  window.CrawlerArt = {
    getCatalog: function () { return state.catalog; },
    setHeroStyle: function (styleId) {
      if (findStyle(styleId)) {
        stopAutoCycle();
        state.userSelected = true;
        setHeroPlate(styleId, state.columns, true);
      }
    },
    openPlate: openViewer
  };

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
