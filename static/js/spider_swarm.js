/**
 * DemiUrgos Workstation — ASCII Spider Swarm Motion Engine
 * Procedural ASCII arachnid locomotion, swarm cloning & Scarface blimp LED matrix.
 * Native HTML5 Canvas 2D engine with zero external dependencies.
 */
(function () {
  'use strict';

  var canvas = document.getElementById('hero-spider-canvas');
  if (!canvas) return;

  var ctx = canvas.getContext('2d');
  if (!ctx) return;

  // ============================================================================
  // 1. EXACT ASCII SPIDER ART (35 ROWS x 70 COLS)
  // ============================================================================
  var RAW_SPIDER_LINES = [
    "                                                                      ",
    "                                                                      ",
    "                                                                      ",
    "                                                                      ",
    "                      ::::                  ::::                      ",
    "                      ;;;;                  ;;;;                      ",
    "                      ;;;;                  ;;;;                      ",
    "                      ;;;;                  ;;;;                      ",
    "                      ;;;;                  ;;;;                      ",
    "                  xxxx+;;;                  ;;;+xxxxx                 ",
    "                xxxxxxx+;;;                ;;;+xxxxxxx                ",
    "              xxxx   xxxx+;;;   xxxxxx   ;;;+xxxx   xxxx              ",
    "            xxxx       xxx++;;+xxxxxxxx+;;;+xxx       xxxx            ",
    "          :;xx           xxx++xx;:  :;xx++xxx           xx+:          ",
    "         ::::              xxxxx :::: xxxxx              ::::         ",
    "                             xxx :::: xxx                             ",
    "                ;;;;;;;;;;;;;+xx  ::  xx+;;;;;;;;;;;;;                ",
    "               ;;;;;;;;;;;;;;+xxxx::xxxx+;;;;;;;;;;;;;;               ",
    "             ;;;;           xxxxxx;;xxxxxx           ;;;;             ",
    "           ;;;;           xxxx  ;;;;;;  xxxx           ;;;;           ",
    "        ::;;;           xxxx  ;;;;::;;;;  xxxx           ;;;::        ",
    "        ::::          xxxxx;;;;;  ::; ;;;;;xxxxx          ::::        ",
    "                     xxxx;;;;; xxx;;xxx ;;;;+xxxx                     ",
    "                    xxxx +;;  xxx;::;xxx  ;;; xxxx                    ",
    "                    xxxx +;;  xx :::: xx  ;;; xxxx                    ",
    "                    xxxx +;;  xx :::: xx  ;;; xxxx                    ",
    "                    xxxx +;;  xx  ::  xx  ;;; xxxx                    ",
    "                    xxxx ;;;;  xxx  xxx  ;;;+ xxxx                    ",
    "                    xxxx  ;;;;  xxxxxx  ;;;;  xxxx                    ",
    "                    xxxx    ;;;;  xx  ;;;;    xxxx                    ",
    "                    :::::     ;;;;  ;;;;;     ::::                    ",
    "                    ::::       ;;;;;;;;       ::::                    ",
    "                                ;;;;;;                                ",
    "                                                                      ",
    "                                                                      "
  ];

  var SPIDER_ROWS = RAW_SPIDER_LINES.length;
  var SPIDER_COLS = RAW_SPIDER_LINES[0].length;

  var SPIDER_CHARS = [];
  for (var r = 0; r < SPIDER_ROWS; r++) {
    var line = RAW_SPIDER_LINES[r];
    for (var c = 0; c < line.length; c++) {
      var ch = line[c];
      if (ch !== ' ') {
        var normX = (c - SPIDER_COLS / 2) / (SPIDER_COLS / 2);
        var normY = (r - SPIDER_ROWS / 2) / (SPIDER_ROWS / 2);
        var distFromCenter = Math.hypot(normX, normY);
        var isLegTip = Math.abs(normX) > 0.35 || normY < -0.55 || normY > 0.65;
        var side = normX < 0 ? -1 : 1;

        var legGroup = 0;
        if (normY < -0.45) legGroup = 1;
        else if (normY < -0.1) legGroup = 2;
        else if (normY < 0.3) legGroup = 3;
        else legGroup = 4;

        SPIDER_CHARS.push({
          ch: ch,
          r: r,
          c: c,
          normX: normX,
          normY: normY,
          distFromCenter: distFromCenter,
          isLegTip: isLegTip,
          side: side,
          legGroup: legGroup
        });
      }
    }
  }

  // ============================================================================
  // 2. PRE-RENDERED SPRITE FRAMES & HIGH-RES SPRITE CACHE
  // ============================================================================
  var WALK_FRAME_COUNT = 16;
  var WALK_SPRITES = [];
  var IDLE_FRAME_COUNT = 8;
  var IDLE_SPRITES = [];
  var HIGH_RES_SPRITE = null;

  function getThemeColors() {
    var styles = window.getComputedStyle(document.documentElement);
    var ink = (styles.getPropertyValue('--spider-ink') || '').trim() || '#0B57D0';
    var glow = (styles.getPropertyValue('--spider-glow') || '').trim() || 'rgba(11, 87, 208, 0.16)';
    return { ink: ink, glow: glow };
  }

  function morphAsciiChar(ch, phase, r, c, intensity) {
    var wave = Math.sin(phase * 2 + r * 0.65 + c * 0.45);
    if (wave < 0.35 - intensity * 0.25) return ch;
    if (ch === ':') return ';';
    if (ch === ';') return wave > 0.72 ? '+' : ':';
    if (ch === '+') return wave > 0.65 ? 'x' : ';';
    if (ch === 'x' && wave > 0.84) return '+';
    return ch;
  }

  function generateSpiderSprites() {
    WALK_SPRITES.length = 0;
    IDLE_SPRITES.length = 0;

    var charW = 8;
    var charH = 13;
    var pad = 28;
    var spriteW = SPIDER_COLS * charW + pad * 2;
    var spriteH = SPIDER_ROWS * charH + pad * 2;

    var themeColors = getThemeColors();
    for (var f = 0; f < WALK_FRAME_COUNT; f++) {
      var phase = (f / WALK_FRAME_COUNT) * Math.PI * 2;
      var offCanvas = document.createElement('canvas');
      offCanvas.width = spriteW;
      offCanvas.height = spriteH;
      var octx = offCanvas.getContext('2d');

      octx.fillStyle = themeColors.ink;
      octx.font = 'bold 13px "Roboto Mono", ui-monospace, "Cascadia Mono", monospace';
      octx.textBaseline = 'middle';
      octx.textAlign = 'center';

      var bodySwayX = Math.sin(phase) * 3.8;
      var bodyBobY = Math.cos(phase * 2) * 2.8;

      for (var i = 0; i < SPIDER_CHARS.length; i++) {
        var cell = SPIDER_CHARS[i];
        var absX = Math.abs(cell.normX);

        var legPhase = phase + (cell.legGroup * Math.PI * 0.65) + (cell.side > 0 ? Math.PI : 0);
        var legReach = Math.max(0, (absX - 0.12) / 0.88);
        var frontBackReach = cell.normY < -0.35
          ? Math.abs(cell.normY + 0.35) * 1.45
          : (cell.normY > 0.35 ? (cell.normY - 0.35) * 1.35 : 0);

        var limbWeight = Math.min(1.6, Math.pow(legReach, 1.15) * 1.45 + frontBackReach);
        var strideY = Math.sin(legPhase) * limbWeight * 13.5;
        var clawExtendX = Math.cos(legPhase) * limbWeight * 8.2 * cell.side;
        var whipWave = Math.sin(legPhase - absX * 2.6) * limbWeight * 4.5;

        var coreWeight = Math.max(0, 1 - legReach * 1.5);
        var abdomenPulse = cell.normY > 0.1
          ? Math.sin(phase * 2 + cell.normY * 3) * 3.2 * cell.normX
          : 0;
        var fangPinch = cell.normY < -0.45 && absX < 0.45
          ? Math.sin(phase * 2) * 3.5 * -cell.side
          : 0;
        var spineRippleX = Math.sin(phase * 2 - cell.normY * 3.5) * 2.6 * coreWeight;

        var dx = clawExtendX + (bodySwayX + spineRippleX + abdomenPulse) * coreWeight + fangPinch;
        var dy = strideY + whipWave + bodyBobY * coreWeight;
        var liveChar = morphAsciiChar(cell.ch, phase, cell.r, cell.c, 0.9);

        var x = pad + cell.c * charW + charW / 2 + dx;
        var y = pad + cell.r * charH + charH / 2 + dy;
        octx.fillText(liveChar, x, y);
      }

      WALK_SPRITES.push(offCanvas);
    }

    for (var f2 = 0; f2 < IDLE_FRAME_COUNT; f2++) {
      var phase2 = (f2 / IDLE_FRAME_COUNT) * Math.PI * 2;
      var offCanvas2 = document.createElement('canvas');
      offCanvas2.width = spriteW;
      offCanvas2.height = spriteH;
      var octx2 = offCanvas2.getContext('2d');

      octx2.fillStyle = themeColors.ink;
      octx2.font = 'bold 13px "Roboto Mono", ui-monospace, "Cascadia Mono", monospace';
      octx2.textBaseline = 'middle';
      octx2.textAlign = 'center';

      for (var i2 = 0; i2 < SPIDER_CHARS.length; i2++) {
        var cell2 = SPIDER_CHARS[i2];
        var absX2 = Math.abs(cell2.normX);
        var legReach2 = Math.max(0, (absX2 - 0.15) / 0.85);

        var breathX = cell2.normX * Math.sin(phase2) * 2.2 * (1 - legReach2 * 0.5);
        var breathY = cell2.normY * Math.cos(phase2) * 1.8 + Math.sin(phase2 + cell2.legGroup) * legReach2 * 3.2;
        var liveChar2 = morphAsciiChar(cell2.ch, phase2, cell2.r, cell2.c, 0.35);

        var x2 = pad + cell2.c * charW + charW / 2 + breathX;
        var y2 = pad + cell2.r * charH + charH / 2 + breathY;
        octx2.fillText(liveChar2, x2, y2);
      }

      IDLE_SPRITES.push(offCanvas2);
    }

    var hiCharW = 22;
    var hiCharH = 36;
    var hiPad = 48;
    var hiCanvas = document.createElement('canvas');
    hiCanvas.width = SPIDER_COLS * hiCharW + hiPad * 2;
    hiCanvas.height = SPIDER_ROWS * hiCharH + hiPad * 2;
    var hctx = hiCanvas.getContext('2d');

    hctx.fillStyle = themeColors.ink;
    hctx.font = 'bold 35px "Roboto Mono", ui-monospace, "Cascadia Mono", monospace';
    hctx.textBaseline = 'middle';
    hctx.textAlign = 'center';

    for (var i3 = 0; i3 < SPIDER_CHARS.length; i3++) {
      var cell3 = SPIDER_CHARS[i3];
      var hx = hiPad + cell3.c * hiCharW + hiCharW / 2;
      var hy = hiPad + cell3.r * hiCharH + hiCharH / 2;
      hctx.fillText(cell3.ch, hx, hy);
    }
    HIGH_RES_SPRITE = hiCanvas;
  }

  function drawLiveHeroSpider(targetCtx, t, width, height, awakeningFactor) {
    var scaleX = width / (SPIDER_COLS * 22);
    var scaleY = height / (SPIDER_ROWS * 36);

    targetCtx.save();
    targetCtx.scale(scaleX, scaleY);
    targetCtx.fillStyle = getThemeColors().ink;
    targetCtx.font = 'bold 34px "Roboto Mono", ui-monospace, "Cascadia Mono", monospace';
    targetCtx.textBaseline = 'middle';
    targetCtx.textAlign = 'center';

    var phase = t * (5.5 + awakeningFactor * 14.0);

    for (var i = 0; i < SPIDER_CHARS.length; i++) {
      var cell = SPIDER_CHARS[i];
      var absX = Math.abs(cell.normX);
      var legReach = Math.max(0, (absX - 0.12) / 0.88);
      var legPhase = phase + (cell.legGroup * Math.PI * 0.65) + (cell.side > 0 ? Math.PI : 0);

      var idleAmp = 0.22 + awakeningFactor * 1.15;
      var dx = (Math.cos(legPhase) * legReach * 16 * cell.side + Math.sin(phase + cell.normY * 2) * 3.5) * idleAmp;
      var dy = (Math.sin(legPhase) * legReach * 22 + Math.cos(phase * 1.5 + cell.normX * 2) * 3.0) * idleAmp;

      var liveChar = awakeningFactor > 0.05
        ? morphAsciiChar(cell.ch, phase, cell.r, cell.c, awakeningFactor)
        : cell.ch;

      var x = (cell.c - SPIDER_COLS / 2 + 0.5) * 22 + dx;
      var y = (cell.r - SPIDER_ROWS / 2 + 0.5) * 36 + dy;
      targetCtx.fillText(liveChar, x, y);
    }
    targetCtx.restore();
  }

  // ============================================================================
  // 3. SCARFACE BLIMP & "THE WORLD IS YOURS..." SAMPLING ENGINE
  // ============================================================================
  var swarmSpiders = [];
  var loopTargetSpiderIndex = 0;
  var worldBounds = { width: 4200, height: 1950 };

  var PIXEL_FONT_5X7 = {
    'T': ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    'H': ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    'E': ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    'W': ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    'O': ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    'R': ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    'L': ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    'D': ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    'I': ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    'S': ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    'Y': ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    'U': ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    '.': ["000", "000", "000", "000", "000", "011", "011"],
    ' ': ["000", "000", "000", "000", "000", "000", "000"]
  };

  function drawPixelTextToContext(targetCtx, text, centerX, centerY, pixelSize, charSpacing) {
    var totalCols = 0;
    for (var i = 0; i < text.length; i++) {
      var glyph = PIXEL_FONT_5X7[text[i]] || PIXEL_FONT_5X7[' '];
      totalCols += glyph[0].length + (i < text.length - 1 ? charSpacing : 0);
    }
    var totalW = totalCols * pixelSize;
    var totalH = 7 * pixelSize;
    var cursorX = centerX - totalW / 2;
    var startY = centerY - totalH / 2;

    for (var j = 0; j < text.length; j++) {
      var g = PIXEL_FONT_5X7[text[j]] || PIXEL_FONT_5X7[' '];
      var cols = g[0].length;
      for (var r = 0; r < 7; r++) {
        for (var c = 0; c < cols; c++) {
          if (g[r][c] === '1') {
            targetCtx.fillRect(
              cursorX + c * pixelSize,
              startY + r * pixelSize,
              pixelSize + 0.8,
              pixelSize + 0.8
            );
          }
        }
      }
      cursorX += (cols + charSpacing) * pixelSize;
    }
  }

  function buildSwarmTargets() {
    var sampleCanvas = document.createElement('canvas');
    var sW = 1600;
    var sH = 760;
    sampleCanvas.width = sW;
    sampleCanvas.height = sH;
    var sctx = sampleCanvas.getContext('2d');

    sctx.fillStyle = '#000000';
    sctx.fillRect(0, 0, sW, sH);

    // Scarface blimp tilted ~10.6 degrees
    sctx.save();
    sctx.translate(sW * 0.49, sH * 0.50);
    sctx.rotate(0.185);

    function traceHullPath(ctxPath, scaleX, scaleY) {
      ctxPath.beginPath();
      ctxPath.moveTo(-640 * scaleX, 0);
      ctxPath.bezierCurveTo(-640 * scaleX, -135 * scaleY, -310 * scaleX, -168 * scaleY, -30 * scaleX, -160 * scaleY);
      ctxPath.bezierCurveTo(280 * scaleX, -150 * scaleY, 540 * scaleX, -82 * scaleY, 655 * scaleX, 0);
      ctxPath.bezierCurveTo(540 * scaleX, 82 * scaleY, 280 * scaleX, 150 * scaleY, -30 * scaleX, 160 * scaleY);
      ctxPath.bezierCurveTo(-310 * scaleX, 168 * scaleY, -640 * scaleX, 135 * scaleY, -640 * scaleX, 0);
      ctxPath.closePath();
    }

    sctx.strokeStyle = 'rgb(255, 0, 0)';
    sctx.lineWidth = 26;
    traceHullPath(sctx, 1.0, 1.0);
    sctx.stroke();

    sctx.lineWidth = 12;
    traceHullPath(sctx, 0.94, 0.86);
    sctx.stroke();

    sctx.save();
    traceHullPath(sctx, 0.98, 0.95);
    sctx.clip();
    sctx.fillStyle = 'rgb(255, 0, 0)';
    sctx.beginPath();
    sctx.arc(-535, 0, 150, 0, Math.PI * 2);
    sctx.fill();
    sctx.beginPath();
    sctx.arc(520, 0, 155, 0, Math.PI * 2);
    sctx.fill();

    sctx.lineWidth = 7;
    sctx.beginPath();
    sctx.ellipse(-20, 0, 560, 122, 0, 0, Math.PI * 2);
    sctx.stroke();
    sctx.restore();

    // Upper Tail Fin
    sctx.fillStyle = 'rgb(255, 0, 0)';
    sctx.beginPath();
    sctx.moveTo(415, -72);
    sctx.lineTo(485, -162);
    sctx.lineTo(605, -154);
    sctx.lineTo(590, -34);
    sctx.closePath();
    sctx.fill();

    // Lower Tail Fin
    sctx.beginPath();
    sctx.moveTo(425, 68);
    sctx.lineTo(475, 160);
    sctx.lineTo(595, 150);
    sctx.lineTo(582, 34);
    sctx.closePath();
    sctx.fill();

    // Rear Rudder
    sctx.beginPath();
    sctx.moveTo(575, -34);
    sctx.lineTo(695, -6);
    sctx.lineTo(680, 16);
    sctx.lineTo(575, 32);
    sctx.closePath();
    sctx.fill();

    // Gondola
    sctx.beginPath();
    sctx.moveTo(-210, 148);
    sctx.lineTo(-195, 204);
    sctx.lineTo(-75, 214);
    sctx.lineTo(-20, 178);
    sctx.lineTo(5, 152);
    sctx.closePath();
    sctx.fill();

    sctx.beginPath();
    sctx.arc(-102, 226, 12, 0, Math.PI * 2);
    sctx.fill();

    // Green channel: LED Pixel Text
    sctx.fillStyle = 'rgb(0, 255, 0)';
    drawPixelTextToContext(sctx, 'THE WORLD', -55, -46, 12.2, 2);
    drawPixelTextToContext(sctx, 'IS YOURS...', -20, 48, 12.2, 2);

    sctx.restore();

    var imgData = sctx.getImageData(0, 0, sW, sH).data;
    var rawPoints = [];

    // Dense sampling for sharp LED letters
    var textStep = 10;
    for (var y = 0; y < sH; y += textStep) {
      for (var x = 0; x < sW; x += textStep) {
        var idx = (y * sW + x) * 4;
        if (imgData[idx + 1] > 140) {
          rawPoints.push({
            x: (x - sW / 2) * 2.65,
            y: (y - sH / 2) * 2.65,
            role: 'text'
          });
        }
      }
    }

    // Organic sampling for airship hull structure
    var hullStep = 16;
    for (var y2 = 0; y2 < sH; y2 += hullStep) {
      for (var x2 = 0; x2 < sW; x2 += hullStep) {
        var jx = Math.min(sW - 1, Math.max(0, Math.round(x2 + Math.sin(y2 * 0.5) * 3)));
        var jy = Math.min(sH - 1, Math.max(0, Math.round(y2 + Math.cos(x2 * 0.5) * 3)));
        var idx2 = (jy * sW + jx) * 4;
        if (imgData[idx2] > 140 && imgData[idx2 + 1] < 100) {
          rawPoints.push({
            x: (jx - sW / 2) * 2.65,
            y: (jy - sH / 2) * 2.65,
            role: 'blimp'
          });
        }
      }
    }

    worldBounds.width = sW * 2.65;
    worldBounds.height = sH * 2.65;

    swarmSpiders = rawPoints.map(function (pt, index) {
      var seed = (index * 9301 + 49297) % 233280;
      var rand1 = seed / 233280;
      var rand2 = ((seed * 7 + 13) % 233280) / 233280;
      var rand3 = ((seed * 31 + 101) % 233280) / 233280;

      var isOriginalSpider = index === 0;
      var burstAngle = rand1 * Math.PI * 2;
      var burstRadius = isOriginalSpider ? 0 : (140 + rand2 * 980);
      var midX = Math.cos(burstAngle) * burstRadius + pt.x * 0.34;
      var midY = Math.sin(burstAngle) * burstRadius + pt.y * 0.34;

      var spawnDelay = isOriginalSpider ? 0 : (Math.pow(rand3, 1.3) * 1.15);
      var walkDuration = 3.8 + rand1 * 3.1;

      return {
        index: index,
        isOriginalSpider: isOriginalSpider,
        role: pt.role,
        targetX: pt.x,
        targetY: pt.y,
        midX: midX,
        midY: midY,
        spawnDelay: spawnDelay,
        walkDuration: walkDuration,
        scurryFreq: 4.5 + rand2 * 5.0,
        scurryAmp: 18 + rand3 * 42,
        phaseOffset: rand1 * Math.PI * 2,
        scaleMultiplier: isOriginalSpider ? 1.0 : (pt.role === 'text' ? (0.94 + rand2 * 0.14) : (0.86 + rand2 * 0.18))
      };
    });

    // Find the spider in the center of the LED text to zoom into for the seamless loop
    var bestDist = Infinity;
    for (var i = 0; i < swarmSpiders.length; i++) {
      if (swarmSpiders[i].role !== 'text') continue;
      var d = Math.hypot(swarmSpiders[i].targetX, swarmSpiders[i].targetY);
      if (d < bestDist) {
        bestDist = d;
        loopTargetSpiderIndex = i;
      }
    }
    if (swarmSpiders[loopTargetSpiderIndex]) {
      swarmSpiders[loopTargetSpiderIndex].scaleMultiplier = 1.0;
    }
  }

  // ============================================================================
  // 4. MATHEMATICAL CURVE FUNCTIONS
  // ============================================================================
  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeInOutCubic(t) {
    var c = clamp(t, 0, 1);
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  }

  function quadBezier(p0, p1, p2, t) {
    var inv = 1 - t;
    return inv * inv * p0 + 2 * inv * t * p1 + t * t * p2;
  }

  function quadBezierTangent(p0, p1, p2, t) {
    return 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1);
  }

  // ============================================================================
  // 5. ANIMATION STATE & RENDER
  // ============================================================================
  var isPlaying = true;
  var currentTime = 0; // Starts at 0:00 with the majestic upright hero spider
  var TOTAL_DURATION = 20.0;
  var lastFrameTimestamp = performance.now();
  var animationId = null;
  var enableGlow = true;

  var isIntersecting = true;
  var isDocVisible = !document.hidden;
  var prefersReduced = false;

  if (window.matchMedia) {
    var mql = window.matchMedia('(prefers-reduced-motion: reduce)');
    prefersReduced = mql.matches;
    if (mql.addEventListener) {
      mql.addEventListener('change', function (e) {
        prefersReduced = e.matches;
        updateRunningState();
        if (prefersReduced) renderScene(0);
      });
    }
  }

  function resizeCanvas() {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var rect = canvas.getBoundingClientRect();
    var cssW = rect.width || canvas.clientWidth || 600;
    var cssH = rect.height || canvas.clientHeight || 460;
    var w = Math.floor(cssW * dpr);
    var h = Math.floor(cssH * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function renderScene(t) {
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var vw = canvas.width / dpr;
    var vh = canvas.height / dpr;

    // 100% transparent clear — seamless void ground integration
    ctx.clearRect(0, 0, vw, vh);

    var fitRatio = Math.min(vw / (worldBounds.width * 1.08), vh / (worldBounds.height * 1.15));
    var baseSpiderWorldWidth = 44;
    var baseSpiderWorldHeight = baseSpiderWorldWidth * (SPIDER_ROWS / SPIDER_COLS) * 1.62;
    var singleSpiderFitZoom = Math.min((vw * 0.72) / baseSpiderWorldWidth, (vh * 0.72) / baseSpiderWorldHeight);

    var camZoom = singleSpiderFitZoom;
    var camRotation = 0;
    var camFocusX = 0;
    var camFocusY = 0;

    // ------------------------------------------------------------------------
    // CAMERA CHOREOGRAPHY:
    // 0:00 - 0:03.5: Upright, centered majestic DemiUrgos hero spider
    // 0:03.5 - 0:12.5: Swarm burst & smooth exponential camera zoom-out
    // 0:12.5 - 0:15.5: Full Scarface blimp floating in void
    // 0:15.5 - 0:20.0: Smooth camera zoom into target spider for seamless loop
    // ------------------------------------------------------------------------
    if (t <= 3.5) {
      camZoom = singleSpiderFitZoom;
      camRotation = 0;
      camFocusX = 0;
      camFocusY = 0;
    } else if (t <= 12.5) {
      var p2 = clamp((t - 3.5) / 9.0, 0, 1);
      var zoomCurve = 1 - Math.pow(1 - p2, 1.85);
      camZoom = singleSpiderFitZoom * Math.pow(fitRatio / singleSpiderFitZoom, zoomCurve);
      camRotation = 0;
      camFocusX = 0;
      camFocusY = 0;
    } else if (t <= 15.5) {
      camZoom = fitRatio;
      camRotation = 0;
      camFocusX = 0;
      camFocusY = 0;
    } else {
      var p3 = clamp((t - 15.5) / 4.5, 0, 1);
      var panEase = easeInOutCubic(p3);
      var zoomEase = Math.pow(p3, 2.2);

      var targetSpider = swarmSpiders[loopTargetSpiderIndex] || { targetX: 0, targetY: 0 };
      camFocusX = lerp(0, targetSpider.targetX, panEase);
      camFocusY = lerp(0, targetSpider.targetY, panEase);
      camZoom = fitRatio * Math.pow(singleSpiderFitZoom / fitRatio, zoomEase);
      camRotation = 0;
    }

    ctx.save();
    ctx.translate(vw / 2, vh / 2);
    ctx.rotate(camRotation);
    ctx.scale(camZoom, camZoom);
    ctx.translate(-camFocusX, -camFocusY);

    if (t < 3.5) {
      // Single Hero Spider: upright, centered, iconic DemiUrgos glyph
      var awakeningFactor = t < 1.5 ? 0.0 : clamp((t - 1.5) / 2.0, 0, 1);

      if (enableGlow) {
        ctx.shadowColor = getThemeColors().glow;
        ctx.shadowBlur = 12;
      }

      if (awakeningFactor < 0.05) {
        // Pixel-identical pristine glyph for seamless loop match at t=0
        ctx.drawImage(
          HIGH_RES_SPRITE,
          -baseSpiderWorldWidth / 2,
          -baseSpiderWorldHeight / 2,
          baseSpiderWorldWidth,
          baseSpiderWorldHeight
        );
      } else {
        drawLiveHeroSpider(ctx, t, baseSpiderWorldWidth, baseSpiderWorldHeight, awakeningFactor);
      }

      ctx.shadowBlur = 0;
    } else {
      // Swarm mode
      var scrambleElapsed = t - 3.5;
      var nonTargetFade = t > 18.2 ? (1 - clamp((t - 18.2) / 1.6, 0, 1)) : 1.0;

      for (var i = 0; i < swarmSpiders.length; i++) {
        var sp = swarmSpiders[i];
        var localT = scrambleElapsed - sp.spawnDelay;
        if (localT < 0) continue;

        var rawWalkProgress = clamp(localT / sp.walkDuration, 0, 1);
        var walkEase = easeInOutCubic(rawWalkProgress);
        var isWalking = rawWalkProgress < 0.995;

        var x = 0;
        var y = 0;
        var angle = 0;
        var squashX = 1.0;
        var stretchY = 1.0;

        if (isWalking) {
          var bx = quadBezier(0, sp.midX, sp.targetX, walkEase);
          var by = quadBezier(0, sp.midY, sp.targetY, walkEase);

          var damp = Math.sin(rawWalkProgress * Math.PI);
          var zig = Math.sin(localT * sp.scurryFreq + sp.phaseOffset) * sp.scurryAmp * damp;

          var tx = quadBezierTangent(0, sp.midX, sp.targetX, walkEase);
          var ty = quadBezierTangent(0, sp.midY, sp.targetY, walkEase);
          var tLen = Math.hypot(tx, ty) || 1;
          var nx = -ty / tLen;
          var ny = tx / tLen;

          x = bx + nx * zig;
          y = by + ny * zig;

          var headingAngle = Math.atan2(ty, tx) + Math.PI / 2;
          var rockOsc = Math.sin(t * 28 + sp.index * 1.7) * 0.22 * (1 - rawWalkProgress * 0.7);
          var settleBlend = Math.pow(rawWalkProgress, 3.2);
          angle = (headingAngle + rockOsc) * (1 - settleBlend);

          var stridePulse = Math.sin(t * 32 + sp.phaseOffset) * 0.08 * damp;
          squashX = 1.0 - stridePulse;
          stretchY = 1.0 + stridePulse * 1.25;
        } else {
          x = sp.targetX;
          y = sp.targetY;
          var loopSettle = t > 15.0 ? (1 - clamp((t - 15.0) / 1.5, 0, 1)) : 1.0;
          var idlePulse = Math.sin(t * 4.2 + sp.phaseOffset) * 0.045 * loopSettle;
          angle = idlePulse;
        }

        var isTargetLoopSpider = (i === loopTargetSpiderIndex);

        var sprite = null;
        if (isTargetLoopSpider && t > 15.5) {
          sprite = HIGH_RES_SPRITE;
        } else if (isWalking) {
          var speedFactor = 26 + (sp.scurryFreq * 1.8);
          var frameIdx = Math.floor((t * speedFactor + sp.index * 3) % WALK_SPRITES.length);
          sprite = WALK_SPRITES[frameIdx];
        } else if (t < 16.2) {
          var idleIdx = Math.floor((t * 10 + sp.index * 2) % IDLE_SPRITES.length);
          sprite = IDLE_SPRITES[idleIdx];
        } else {
          sprite = WALK_SPRITES[0];
        }

        var spiderW = baseSpiderWorldWidth * sp.scaleMultiplier * squashX;
        var spiderH = (baseSpiderWorldWidth * sp.scaleMultiplier) * (sprite.height / sprite.width) * stretchY;

        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(angle);

        if (isTargetLoopSpider) {
          ctx.globalAlpha = 1.0;
          if (enableGlow && t > 15.5) {
            var glowFade = clamp((t - 15.5) / 2.0, 0, 1);
            ctx.shadowColor = getThemeColors().glow;
            ctx.shadowBlur = 14 * glowFade;
          }
          if (t > 18.0) {
            // Draw exact match with hero spider box for pixel-perfect loop
            ctx.drawImage(
              HIGH_RES_SPRITE,
              -baseSpiderWorldWidth / 2,
              -baseSpiderWorldHeight / 2,
              baseSpiderWorldWidth,
              baseSpiderWorldHeight
            );
          } else {
            ctx.drawImage(sprite, -spiderW / 2, -spiderH / 2, spiderW, spiderH);
          }
        } else {
          var baseAlpha = (sp.role === 'blimp') ? (isWalking ? 0.9 : 0.72) : 1.0;
          ctx.globalAlpha = baseAlpha * nonTargetFade;
          ctx.drawImage(sprite, -spiderW / 2, -spiderH / 2, spiderW, spiderH);
        }

        ctx.restore();
      }
    }

    ctx.restore();
  }

  // ============================================================================
  // 6. ANIMATION LOOP & LIFECYCLE CONTROLLER
  // ============================================================================
  function animationLoop(now) {
    if (!isPlaying) return;
    var dt = (now - lastFrameTimestamp) / 1000;
    lastFrameTimestamp = now;
    if (dt > 0.1) dt = 0.1;

    currentTime += dt;
    if (currentTime >= TOTAL_DURATION) {
      currentTime = currentTime % TOTAL_DURATION;
    }

    renderScene(currentTime);
    animationId = requestAnimationFrame(animationLoop);
  }

  function updateRunningState() {
    var shouldPlay = isIntersecting && isDocVisible && !prefersReduced;
    if (shouldPlay && !isPlaying) {
      isPlaying = true;
      lastFrameTimestamp = performance.now();
      animationId = requestAnimationFrame(animationLoop);
    } else if (!shouldPlay && isPlaying) {
      isPlaying = false;
      if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
      }
    }
  }

  // IntersectionObserver: pause rendering when scrolled out of viewport
  if ('IntersectionObserver' in window) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        isIntersecting = entry.isIntersecting;
        updateRunningState();
      });
    }, { threshold: 0.05 });
    observer.observe(canvas);
  }

  // Visibility API: pause rendering when tab is hidden
  document.addEventListener('visibilitychange', function () {
    isDocVisible = !document.hidden;
    updateRunningState();
  });

  function handleResize() {
    resizeCanvas();
    renderScene(currentTime);
  }

  window.addEventListener('resize', handleResize);
  window.addEventListener('demiurgos:themechange', function () {
    generateSpiderSprites();
    renderScene(currentTime);
  });
  if ('ResizeObserver' in window) {
    var resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(canvas);
  }

  // Public control surface
  window.DemiUrgosSwarm = {
    play: function () {
      if (isPlaying) return;
      isPlaying = true;
      lastFrameTimestamp = performance.now();
      animationId = requestAnimationFrame(animationLoop);
    },
    pause: function () {
      isPlaying = false;
      if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
      }
    },
    seek: function (seconds) {
      currentTime = clamp(seconds, 0, TOTAL_DURATION);
      renderScene(currentTime);
    },
    duration: TOTAL_DURATION,
    time: function () { return currentTime; },
    metrics: function () {
      var text = 0;
      for (var i = 0; i < swarmSpiders.length; i++) {
        if (swarmSpiders[i].role === 'text') text++;
      }
      return {
        spiders: swarmSpiders.length,
        text: text,
        hull: swarmSpiders.length - text,
        glyphs: SPIDER_CHARS.length
      };
    }
  };

  // Initialization
  generateSpiderSprites();
  buildSwarmTargets();
  resizeCanvas();
  lastFrameTimestamp = performance.now();

  if (prefersReduced) {
    currentTime = 0;
    renderScene(0);
  } else {
    currentTime = 0;
    renderScene(0);
    animationId = requestAnimationFrame(animationLoop);
  }
})();
