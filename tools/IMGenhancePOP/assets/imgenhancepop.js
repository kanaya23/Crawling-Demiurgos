/* IMGenhancePOP tool controller. Batch job + SSE + split inspection + lens. */

(function () {
  'use strict';

  var state = {
    files: [],
    jobId: null,
    results: [],
    current: null,
    source: null,
    running: false,
    logCount: 0,
    retries: 0,
    dragging: false,
    lensZoom: 2.5
  };

  function $(id) { return document.getElementById(id); }
  function text(id, value) { var el = $(id); if (el) el.textContent = value; }
  function show(id, visible) { var el = $(id); if (el) el.hidden = !visible; }
  function on(id, event, handler) {
    var el = $(id);
    if (el) el.addEventListener(event, handler);
  }

  function escapeHtml(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function setStatus(label, kind) {
    var badge = $('status-tag');
    if (!badge) return;
    badge.textContent = label;
    badge.className = 'badge ' + (
      kind === 'active' ? 'badge--active' :
      kind === 'error' ? 'badge--error' :
      kind === 'warn' ? 'badge--warn' :
      'badge--idle'
    );
  }

  function setProgress(percent, phase) {
    var fill = $('progress-fill');
    if (fill) fill.style.transform = 'scaleX(' + Math.max(0, Math.min(100, Number(percent) || 0)) / 100 + ')';
    text('progress-pct', Math.round(Number(percent) || 0) + '%');
    if (phase) text('phase-label', String(phase).toUpperCase());
  }

  function appendLog(line) {
    var log = $('log');
    if (!log || !line) return;
    var atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 20;
    log.textContent += line + '\n';
    var lines = log.textContent.split('\n');
    if (lines.length > 600) log.textContent = lines.slice(lines.length - 600).join('\n');
    if (atBottom) log.scrollTop = log.scrollHeight;
  }

  function notice(message, kind) {
    var target = $('notice');
    if (!target) return;
    target.innerHTML = message
      ? '<div class="notice ' + (kind ? 'is-' + kind : '') + '">' + escapeHtml(message) + '</div>'
      : '';
  }

  // ---------------------------------------------------------------------
  // File selection
  // ---------------------------------------------------------------------
  function renderFileList() {
    var list = $('file-list');
    var countEl = $('file-count');
    if (countEl) {
      countEl.textContent = state.files.length + ' FILE' + (state.files.length === 1 ? '' : 'S');
      countEl.className = 'label ' + (state.files.length > 0 ? 'label-bright' : 'label-dim');
    }
    show('btn-clear-files', state.files.length > 0 && !state.running);
    if (!list) return;
    if (!state.files.length) {
      list.innerHTML = '';
      return;
    }
    list.innerHTML = state.files.map(function (file, index) {
      return (
        '<div class="file-list__item" data-index="' + index + '">' +
          '<span>' + escapeHtml(file.name) + '</span>' +
          '<div style="display:flex;align-items:center;gap:6px;">' +
            '<span>' + (file.size / (1024 * 1024)).toFixed(2) + ' MB</span>' +
            '<button type="button" class="file-list__remove" data-remove="' + index + '" aria-label="Remove ' + escapeHtml(file.name) + '">&times;</button>' +
          '</div>' +
        '</div>'
      );
    }).join('');

    Array.prototype.forEach.call(list.querySelectorAll('[data-remove]'), function (btn) {
      btn.addEventListener('click', function (e) {
        e.stopPropagation();
        var idx = Number(btn.getAttribute('data-remove'));
        if (!isNaN(idx) && idx >= 0 && idx < state.files.length) {
          var removed = state.files.splice(idx, 1)[0];
          renderFileList();
          appendLog('Removed ' + (removed ? removed.name : 'file') + ' from queue.');
        }
      });
    });
  }

  function isImageFile(file) {
    if (!file) return false;
    if (file.type && file.type.indexOf('image/') === 0) return true;
    return /\.(png|jpe?g|webp|bmp|tiff|avif)$/i.test(file.name || '');
  }

  function addFiles(newFiles) {
    var incoming = Array.from(newFiles).filter(isImageFile);
    if (!incoming.length) {
      notice('Only image files (PNG, JPG, WEBP) are accepted.', 'warn');
      return;
    }
    var combined = state.files.concat(incoming);
    // Deduplicate by name and size
    var seen = {};
    var unique = [];
    combined.forEach(function (f) {
      var key = f.name + ':' + f.size;
      if (!seen[key]) {
        seen[key] = true;
        unique.push(f);
      }
    });
    state.files = unique.slice(0, 20);
    renderFileList();
    appendLog('Queued ' + incoming.length + ' image(s). Total: ' + state.files.length + '/20.');
    notice('');
  }

  function bindDropzone() {
    var area = $('drop-area');
    var input = $('file-input');
    if (!area || !input) return;
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(function (name) {
      area.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
      });
      document.body.addEventListener(name, function (event) {
        event.preventDefault();
        event.stopPropagation();
      });
    });
    ['dragenter', 'dragover'].forEach(function (name) {
      area.addEventListener(name, function () { area.classList.add('dragover'); });
    });
    ['dragleave', 'drop'].forEach(function (name) {
      area.addEventListener(name, function () { area.classList.remove('dragover'); });
    });
    area.addEventListener('drop', function (event) {
      if (event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files.length) {
        addFiles(event.dataTransfer.files);
      }
    });
    area.addEventListener('click', function () { input.click(); });
    area.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        input.click();
      }
    });
    input.addEventListener('change', function () {
      if (input.files && input.files.length) {
        addFiles(input.files);
      }
      input.value = '';
    });
  }

  // ---------------------------------------------------------------------
  // Jobs
  // ---------------------------------------------------------------------
  async function startRestoration() {
    if (state.running) return;
    if (!state.files.length) {
      notice('Queue at least one image first.', 'warn');
      return;
    }
    state.running = true;
    state.jobId = null;
    state.results = [];
    state.current = null;
    state.logCount = 0;
    state.retries = 0;
    setStatus('RUNNING', 'warn');
    setProgress(0, 'preparing');
    notice('');
    var log = $('log');
    if (log) log.textContent = '--- New restoration job ---\n';
    var button = $('btn-restore');
    if (button) button.disabled = true;
    show('btn-cancel', true);
    hideResults();
    try {
      var form = new FormData();
      state.files.forEach(function (file) { form.append('files', file); });
      var upscaleEl = $('upscale-select');
      var patchEl = $('patch-select');
      var strideEl = $('stride-select');
      var promptEl = $('prompt-input');
      form.append('upscale', upscaleEl ? upscaleEl.value : '4');
      form.append('patch_size', patchEl ? patchEl.value : '512');
      form.append('stride', strideEl ? strideEl.value : '256');
      form.append('prompt', promptEl ? promptEl.value.trim() : '');

      var response = await fetch('/api/restore', { method: 'POST', body: form });
      var data = await response.json();
      if (!response.ok || !data.job_id) {
        throw new Error(data.detail || 'Could not queue the restoration.');
      }
      state.jobId = data.job_id;
      appendLog('Job queued: ' + data.job_id);
      openEvents(data.job_id, 0);
    } catch (error) {
      appendLog('ERROR: ' + error.message);
      notice(error.message, 'error');
      setStatus('ERROR', 'error');
      setProgress(0, 'error');
      finishUi();
    }
  }

  function openEvents(jobId, after) {
    closeEvents();
    var source = new EventSource('/api/restore/' + encodeURIComponent(jobId) + '/events?after=' + (after || 0));
    state.source = source;
    source.onmessage = function (event) {
      var payload;
      try { payload = JSON.parse(event.data); } catch (error) { return; }
      if (payload.log) {
        appendLog(payload.log);
        state.logCount += 1;
        text('phase-label', String(payload.log).slice(0, 120).toUpperCase());
      }
      if (payload.percent !== undefined) setProgress(payload.percent);
      if (!payload.log && payload.progress) text('phase-label', String(payload.progress).toUpperCase());
      if (payload.status === 'completed') setStatus('COMPLETE', 'active');
      else if (payload.status === 'failed') setStatus('FAILED', 'error');
      else if (payload.status === 'running') setStatus('RUNNING', 'warn');
      if (payload.error) { notice(payload.error, 'error'); appendLog('ERROR: ' + payload.error); }
      if (payload.done) {
        closeEvents();
        if (payload.status === 'completed') loadJob(jobId);
        else finishUi();
      }
    };
    source.onerror = function () {
      source.close();
      state.source = null;
      if (!state.running) return;
      if (state.retries >= 2) {
        pollJob(jobId);
        return;
      }
      state.retries += 1;
      window.setTimeout(function () {
        if (state.running) openEvents(jobId, state.logCount);
      }, 1500 * state.retries);
    };
  }

  function closeEvents() {
    if (state.source) {
      state.source.close();
      state.source = null;
    }
  }

  async function pollJob(jobId) {
    try {
      var response = await fetch('/api/job/' + encodeURIComponent(jobId));
      var job = await response.json();
      if (job.status === 'completed') {
        loadJob(jobId);
      } else if (job.status === 'failed' || job.status === 'cancelled') {
        setStatus(job.status === 'cancelled' ? 'CANCELLED' : 'FAILED', 'error');
        notice(job.error || ('Restoration ' + job.status + '.'), 'error');
        finishUi();
      } else {
        setProgress(job.percent || 0, job.progress);
        window.setTimeout(function () { pollJob(jobId); }, 1500);
      }
    } catch (error) {
      window.setTimeout(function () { pollJob(jobId); }, 2500);
    }
  }

  async function loadJob(jobId) {
    try {
      var response = await fetch('/api/job/' + encodeURIComponent(jobId));
      var job = await response.json();
      if (!job.results || !job.results.length) throw new Error('Job completed without results.');
      state.results = job.results;
      renderBatch(job.results);
      setStatus('COMPLETE', 'active');
      setProgress(100, 'complete');
      var zip = $('btn-download-zip');
      if (zip) {
        zip.href = '/api/download-zip/' + encodeURIComponent(jobId);
        zip.hidden = false;
      }
      selectResult(0);
      switchTab('inspect');
      appendLog('Result ready: ' + job.results.length + ' image(s).');
      finishUi();
    } catch (error) {
      notice(error.message, 'error');
      appendLog('ERROR: ' + error.message);
      finishUi();
    }
  }

  function finishUi() {
    state.running = false;
    var button = $('btn-restore');
    if (button) button.disabled = false;
    show('btn-cancel', false);
  }

  async function cancelJob() {
    if (!state.jobId) return;
    try {
      await fetch('/api/restore/' + encodeURIComponent(state.jobId) + '/cancel', { method: 'POST' });
      appendLog('Cancellation requested.');
      notice('Cancellation requested. The active item may finish first.', 'info');
    } catch (error) {
      notice('Cancel failed: ' + error.message, 'error');
    }
  }

  // ---------------------------------------------------------------------
  // Results & Tabs
  // ---------------------------------------------------------------------
  function hideResults() {
    show('slider-stage', false);
    show('inspect-toolbar', false);
    show('inspect-empty', true);
    show('btn-download-single', false);
    show('btn-download-zip', false);
    var meta = $('result-meta');
    if (meta) meta.innerHTML = '<span class="label label-dim">NO RESTORATION YET</span>';
    var tbody = document.querySelector('#metrics-table tbody');
    if (tbody) tbody.innerHTML = '<tr><td colspan="4" class="label label-dim">No restoration executed yet.</td></tr>';
    if ($('batch-grid')) $('batch-grid').innerHTML = '<p class="label label-dim">No batch results yet.</p>';
  }

  function renderBatch(results) {
    var grid = $('batch-grid');
    if (!grid) return;
    grid.innerHTML = results.map(function (item, index) {
      return (
        '<button type="button" class="batch-card" data-index="' + index + '">' +
          '<img src="' + escapeHtml(item.thumb_url || item.enhanced_url) + '" alt="" loading="lazy">' +
          '<div class="batch-card__meta">' +
            '<span class="batch-card__name">' + escapeHtml(item.original_filename) + '</span>' +
            '<span class="label label-dim">' + escapeHtml(item.engine || '') + '</span>' +
          '</div>' +
        '</button>'
      );
    }).join('');
    Array.prototype.forEach.call(grid.querySelectorAll('[data-index]'), function (card) {
      card.addEventListener('click', function () {
        selectResult(Number(card.dataset.index));
        switchTab('inspect');
      });
    });
  }

  function selectResult(index) {
    var item = state.results[index];
    if (!item) return;
    state.current = item;
    Array.prototype.forEach.call(document.querySelectorAll('.batch-card'), function (card, cardIndex) {
      card.classList.toggle('is-active', cardIndex === index);
    });
    var before = $('img-before');
    var after = $('img-after');
    var stage = $('slider-stage');
    if (before) before.src = item.original_url;
    if (after) after.src = item.enhanced_url;
    if (stage) {
      var metrics = item.metrics || {};
      var enhanced = metrics.enhanced || {};
      if (enhanced.width && enhanced.height) stage.style.aspectRatio = enhanced.width + ' / ' + enhanced.height;
    }
    show('inspect-empty', false);
    show('slider-stage', true);
    show('inspect-toolbar', true);
    setSlider(50);
    var single = $('btn-download-single');
    if (single) {
      single.href = item.enhanced_download_url;
      single.hidden = false;
    }
    renderMetrics(item);
    var meta = $('result-meta');
    if (meta) {
      var m = item.metrics || {};
      meta.innerHTML =
        '<span class="label label-bright">' + escapeHtml(item.original_filename) + '</span>' +
        '<span class="label label-dim">' + (m.enhanced ? m.enhanced.width + ' × ' + m.enhanced.height + ' / ' + m.enhanced.pixel_increase + 'x pixels / ' : '') + escapeHtml(item.engine || '') + '</span>';
    }
  }

  function renderMetrics(item) {
    var m = item.metrics || {};
    var o = m.original || {};
    var e = m.enhanced || {};
    var p = m.fidelity_parity || {};
    var tbody = document.querySelector('#metrics-table tbody');
    if (!tbody) return;
    tbody.innerHTML =
      '<tr><td>Spatial geometry</td><td>' + (o.width || '--') + ' × ' + (o.height || '--') + ' (' + (o.megapixels || '--') + ' MP)</td><td>' + (e.width || '--') + ' × ' + (e.height || '--') + ' (' + (e.megapixels || '--') + ' MP)</td><td class="metric-gain">' + (e.pixel_increase || '--') + 'x pixels</td></tr>' +
      '<tr><td>Storage footprint</td><td>' + (o.file_size_kb || '--') + ' KB</td><td>' + (e.file_size_mb || '--') + ' MB</td><td>Lossless PNG</td></tr>' +
      '<tr><td>Gradient energy</td><td>' + (o.gradient_energy || '--') + '</td><td>' + (e.gradient_energy || '--') + '</td><td class="metric-gain">+' + (e.sharpness_gain_percent || 0) + '%</td></tr>' +
      '<tr><td>Downscaled PSNR</td><td>Reference</td><td>' + (p.downscaled_psnr_db || '--') + ' dB</td><td>MSE ' + (p.downscaled_mse || '--') + '</td></tr>' +
      '<tr><td>Engine</td><td>Input</td><td>' + escapeHtml(item.engine || '--') + '</td><td>' + escapeHtml(item.enhanced_filename || '') + '</td></tr>';
  }

  // ---------------------------------------------------------------------
  // Slider / Lens
  // ---------------------------------------------------------------------
  function setSlider(percent) {
    var value = Math.max(0, Math.min(100, Number(percent) || 0));
    var before = $('img-before');
    var handle = $('slider-handle');
    if (before) before.style.clipPath = 'polygon(0 0, ' + value + '% 0, ' + value + '% 100%, 0 100%)';
    if (handle) {
      handle.style.left = value + '%';
      handle.setAttribute('aria-valuenow', Math.round(value));
    }
  }

  function pointerPercent(event) {
    var stage = $('slider-stage');
    if (!stage) return 50;
    var rect = stage.getBoundingClientRect();
    return ((event.clientX - rect.left) / rect.width) * 100;
  }

  function bindSlider() {
    var stage = $('slider-stage');
    if (!stage) return;
    stage.addEventListener('pointerdown', function (event) {
      state.dragging = true;
      stage.setPointerCapture(event.pointerId);
      var lens = $('zoom-lens');
      if (lens) lens.hidden = true;
      setSlider(pointerPercent(event));
    });
    stage.addEventListener('pointermove', function (event) {
      if (state.dragging) {
        setSlider(pointerPercent(event));
        return;
      }
      updateLens(event);
    });
    stage.addEventListener('pointerup', function () { state.dragging = false; });
    stage.addEventListener('pointercancel', function () { state.dragging = false; });
    stage.addEventListener('pointerleave', function () {
      state.dragging = false;
      var lens = $('zoom-lens');
      if (lens) lens.hidden = true;
    });
    var handle = $('slider-handle');
    if (handle) {
      handle.addEventListener('keydown', function (event) {
        var current = Number(handle.getAttribute('aria-valuenow')) || 50;
        if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') {
          event.preventDefault();
          setSlider(Math.max(0, current - 5));
        } else if (event.key === 'ArrowRight' || event.key === 'ArrowUp') {
          event.preventDefault();
          setSlider(Math.min(100, current + 5));
        } else if (event.key === 'Home') {
          event.preventDefault();
          setSlider(0);
        } else if (event.key === 'End') {
          event.preventDefault();
          setSlider(100);
        }
      });
    }
  }

  function updateLens(event) {
    var lens = $('zoom-lens');
    var stage = $('slider-stage');
    var after = $('img-after');
    if (!lens || !stage || !after || !state.current || state.lensZoom <= 0) {
      if (lens) lens.hidden = true;
      return;
    }
    var rect = stage.getBoundingClientRect();
    var nativeWidth = after.naturalWidth;
    var nativeHeight = after.naturalHeight;
    if (!nativeWidth || !nativeHeight) { lens.hidden = true; return; }
    var scale = Math.min(rect.width / nativeWidth, rect.height / nativeHeight);
    var displayWidth = nativeWidth * scale;
    var displayHeight = nativeHeight * scale;
    var left = (rect.width - displayWidth) / 2;
    var top = (rect.height - displayHeight) / 2;
    var x = event.clientX - rect.left;
    var y = event.clientY - rect.top;
    if (x < left || x > left + displayWidth || y < top || y > top + displayHeight) {
      lens.hidden = true;
      return;
    }
    var zoom = state.lensZoom;
    var lensSize = 190;
    lens.hidden = false;
    lens.style.left = (x - lensSize / 2) + 'px';
    lens.style.top = (y - lensSize / 2) + 'px';
    lens.style.backgroundImage = 'url("' + state.current.enhanced_url + '")';
    lens.style.backgroundSize = (displayWidth * zoom) + 'px ' + (displayHeight * zoom) + 'px';
    lens.style.backgroundPosition = (lensSize / 2 - (x - left) * zoom) + 'px ' + (lensSize / 2 - (y - top) * zoom) + 'px';
  }

  function switchTab(name) {
    ['inspect', 'batch', 'metrics'].forEach(function (key) {
      show('pane-' + key, key === name);
      var button = $('view-' + key);
      if (button) {
        button.classList.toggle('is-active', key === name);
        button.setAttribute('aria-selected', key === name ? 'true' : 'false');
      }
    });
  }

  async function loadSignature() {
    try {
      var response = await fetch('/static/art/ascii/math_circuit_38w.txt');
      if (response.ok && $('tool-ascii')) $('tool-ascii').textContent = await response.text();
    } catch (error) { /* optional */ }
  }

  async function loadHealth(isInitial) {
    try {
      var response = await fetch('/api/health', { cache: 'no-store' });
      if (!response.ok) return;
      var health = await response.json();
      var badge = $('engine-badge');
      if (badge) {
        if (health.engine_state === 'ready' || health.engine_loaded) {
          badge.textContent = 'HYPIR';
          badge.className = 'badge badge--active';
        } else if (health.engine_state === 'loading') {
          badge.textContent = 'LOADING HYPIR';
          badge.className = 'badge badge--warn';
        } else {
          badge.textContent = 'LANCZOS';
          badge.className = 'badge badge--idle';
        }
      }
      if (health.engine_state === 'loading') {
        window.setTimeout(function () { loadHealth(false); }, 2500);
      } else if (!health.engine_loaded && health.engine_error && !state.running) {
        notice('HYPIR unavailable; Lanczos fallback is active: ' + health.engine_error, 'warn');
      }
      if (isInitial && !state.jobId) {
        var resumeId = health.active_job || health.latest_job;
        if (resumeId) {
          var jr = await fetch('/api/job/' + encodeURIComponent(resumeId), { cache: 'no-store' });
          if (jr.ok) {
            var job = await jr.json();
            state.jobId = resumeId;
            if (job.logs && job.logs.length) {
              var log = $('log');
              if (log) log.textContent = job.logs.join('\n') + '\n';
              state.logCount = job.logs.length;
            }
            if (job.status === 'running' || job.status === 'queued') {
              state.running = true;
              setStatus('RUNNING', 'warn');
              setProgress(job.percent || 0, job.progress);
              var button = $('btn-restore');
              if (button) button.disabled = true;
              show('btn-cancel', true);
              openEvents(resumeId, state.logCount);
            } else if (job.status === 'completed' && job.results && job.results.length) {
              loadJob(resumeId);
            }
          }
        }
      }
    } catch (error) { /* optional */ }
  }

  function init() {
    bindDropzone();
    bindSlider();

    on('btn-restore', 'click', startRestoration);
    on('btn-cancel', 'click', cancelJob);
    on('btn-clear-files', 'click', function () {
      if (state.running) return;
      state.files = [];
      renderFileList();
      appendLog('Cleared image queue.');
    });
    Array.prototype.forEach.call(document.querySelectorAll('[data-split]'), function (btn) {
      btn.addEventListener('click', function () {
        setSlider(Number(btn.getAttribute('data-split')));
      });
    });
    on('btn-lens-mode', 'click', function () {
      var btn = $('btn-lens-mode');
      if (state.lensZoom === 2.5) state.lensZoom = 4.0;
      else if (state.lensZoom === 4.0) state.lensZoom = 0;
      else state.lensZoom = 2.5;
      if (btn) btn.textContent = state.lensZoom > 0 ? state.lensZoom + 'X' : 'OFF';
      var lens = $('zoom-lens');
      if (lens && state.lensZoom <= 0) lens.hidden = true;
    });
    on('view-inspect', 'click', function () { switchTab('inspect'); });
    on('view-batch', 'click', function () { switchTab('batch'); });
    on('view-metrics', 'click', function () { switchTab('metrics'); });

    window.addEventListener('beforeunload', closeEvents);
    loadSignature();
    loadHealth(true);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
