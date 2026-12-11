/* kggl-Transcriber tool controller. One GPU job, SSE progress, deferred results. */

(function () {
  'use strict';

  var state = {
    mode: 'upload',
    file: null,
    jobId: null,
    source: null,
    logCount: 0,
    running: false,
    retries: 0,
    result: null
  };

  function $(id) { return document.getElementById(id); }
  function text(id, value) { var el = $(id); if (el) el.textContent = value; }
  function show(id, visible) { var el = $(id); if (el) el.hidden = !visible; }

  function setStatus(label, kind) {
    var badge = $('status-tag');
    if (!badge) return;
    badge.textContent = label;
    badge.className = 'badge ' + (kind === 'active' ? 'badge--active' : kind === 'error' ? 'badge--error' : kind === 'warn' ? 'badge--warn' : 'badge--idle');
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
    if (!message) { target.innerHTML = ''; return; }
    target.innerHTML = '<div class="notice ' + (kind ? 'is-' + kind : '') + '">' + escapeHtml(message) + '</div>';
  }

  function escapeHtml(value) {
    return String(value == null ? '' : value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // ---------------------------------------------------------------------
  // Source selection
  // ---------------------------------------------------------------------
  function setSourceMode(mode) {
    state.mode = mode;
    var upload = $('tab-upload');
    var url = $('tab-url');
    if (upload) {
      upload.classList.toggle('is-active', mode === 'upload');
      upload.setAttribute('aria-selected', mode === 'upload' ? 'true' : 'false');
    }
    if (url) {
      url.classList.toggle('is-active', mode === 'url');
      url.setAttribute('aria-selected', mode === 'url' ? 'true' : 'false');
    }
    show('pane-upload', mode === 'upload');
    show('pane-url', mode === 'url');
  }

  function setFile(file) {
    state.file = file;
    var badge = $('file-badge');
    if (badge) badge.hidden = !file;
    if (!file) return;
    text('file-name', file.name);
    text('file-size', (file.size / (1024 * 1024)).toFixed(2) + ' MB');
    appendLog('Queued: ' + file.name + ' (' + (file.size / (1024 * 1024)).toFixed(2) + ' MB)');
  }

  function bindDropzone() {
    var area = $('drop-area');
    var input = $('file-input');
    if (!area || !input) return;
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(function (name) {
      area.addEventListener(name, function (event) { event.preventDefault(); event.stopPropagation(); });
    });
    ['dragenter', 'dragover'].forEach(function (name) {
      area.addEventListener(name, function () { area.classList.add('dragover'); });
    });
    ['dragleave', 'drop'].forEach(function (name) {
      area.addEventListener(name, function () { area.classList.remove('dragover'); });
    });
    area.addEventListener('drop', function (event) {
      if (event.dataTransfer.files.length) setFile(event.dataTransfer.files[0]);
    });
    area.addEventListener('click', function () { input.click(); });
    area.addEventListener('keydown', function (event) {
      if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); input.click(); }
    });
    input.addEventListener('change', function () {
      if (input.files.length) setFile(input.files[0]);
    });
  }

  // ---------------------------------------------------------------------
  // Upload
  // ---------------------------------------------------------------------
  async function uploadFile(file) {
    var chunkSize = 4 * 1024 * 1024;
    var total = Math.max(1, Math.ceil(file.size / chunkSize));
    var uploadId = 'up_' + Date.now() + '_' + Math.random().toString(36).slice(2, 8);
    for (var index = 0; index < total; index += 1) {
      var start = index * chunkSize;
      var end = Math.min(start + chunkSize, file.size);
      var percent = 3 + ((index + 1) / total) * 8;
      setProgress(percent, 'uploading');
      if (index === 0 || (index + 1) === total) appendLog('Uploading chunk ' + (index + 1) + '/' + total + '...');
      var uploaded = false;
      for (var attempt = 1; attempt <= 5; attempt += 1) {
        var form = new FormData();
        form.append('chunk', file.slice(start, end), file.name);
        form.append('chunkIndex', String(index));
        form.append('totalChunks', String(total));
        form.append('fileName', file.name);
        form.append('uploadId', uploadId);
        var response = await fetch('/api/upload-chunk', { method: 'POST', body: form });
        if (response.ok) {
          uploaded = true;
          break;
        }
        var errorText = await response.text();
        if (attempt >= 5) throw new Error('Chunk upload failed: HTTP ' + response.status + ' ' + errorText.slice(0, 160));
        await new Promise(function (r) { window.setTimeout(r, 1200 * Math.pow(2, attempt - 1)); });
      }
      if (!uploaded) throw new Error('Chunk upload failed');
    }
    appendLog('Assembling upload on the host...');
    var assembled = await fetch('/api/assemble-upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uploadId: uploadId, fileName: file.name })
    });
    var data = await assembled.json();
    if (!assembled.ok || !data.uploadToken) throw new Error(data.detail || 'Assembly failed');
    appendLog('Upload token: ' + data.uploadToken);
    return data.uploadToken;
  }

  // ---------------------------------------------------------------------
  // Jobs
  // ---------------------------------------------------------------------
  async function startJob() {
    if (state.running) return;
    notice('');
    var urlValue = ($('url-input') ? $('url-input').value : '').trim();
    if (state.mode === 'upload' && !state.file) {
      notice('Choose an audio or video file first.', 'warn');
      return;
    }
    if (state.mode === 'url' && !urlValue) {
      notice('Paste a source URL first.', 'warn');
      return;
    }
    state.running = true;
    state.jobId = null;
    state.logCount = 0;
    state.retries = 0;
    state.result = null;
    setStatus('RUNNING', 'warn');
    setProgress(0, 'preparing');
    var log = $('log');
    if (log) log.textContent = '--- New transcription job ---\n';
    var start = $('btn-start');
    if (start) start.disabled = true;
    show('btn-cancel', true);
    hideResult();
    try {
      var payload = {
        mode: $('mode-select').value,
        language: $('lang-select').value,
        topic: $('topic-select').value,
        customTopic: $('topic-select').value === 'custom' ? ($('custom-topic').value || '').trim() : null
      };
      if (state.mode === 'upload') {
        payload.uploadToken = await uploadFile(state.file);
      } else {
        payload.url = urlValue;
      }
      var response = await fetch('/api/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      var data = await response.json();
      if (!response.ok || !data.job_id) throw new Error(data.detail || 'Could not queue the job');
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
    var source = new EventSource('/api/jobs/' + encodeURIComponent(jobId) + '/events?after=' + (after || 0));
    state.source = source;
    source.onmessage = function (event) {
      var payload;
      try { payload = JSON.parse(event.data); } catch (error) { return; }
      if (payload.log) {
        appendLog(payload.log);
        state.logCount += 1;
      }
      if (payload.phase) text('phase-label', String(payload.phase).toUpperCase());
      if (payload.percent !== undefined) setProgress(payload.percent, payload.phase);
      if (payload.status) {
        if (payload.status === 'completed') setStatus('COMPLETE', 'active');
        else if (payload.status === 'failed') setStatus('FAILED', 'error');
        else if (payload.status === 'cancelled') setStatus('CANCELLED', 'error');
        else if (payload.status === 'running') setStatus('RUNNING', 'warn');
      }
      if (payload.error) {
        notice(payload.error, 'error');
        appendLog('ERROR: ' + payload.error);
      }
      if (payload.done) {
        closeEvents();
        if (payload.status === 'completed') {
          setProgress(100, 'done');
          loadResult(jobId);
        } else {
          finishUi();
        }
      }
    };
    source.onerror = function () {
      source.close();
      state.source = null;
      if (!state.running) return;
      if (state.retries >= 5) {
        notice('Progress stream lost. Polling the job directly.', 'warn');
        pollJob(jobId);
        return;
      }
      state.retries += 1;
      window.setTimeout(function () { if (state.running) openEvents(jobId, state.logCount); }, 1500 * state.retries);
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
      var response = await fetch('/api/jobs/' + encodeURIComponent(jobId));
      var job = await response.json();
      if (job.status === 'completed') {
        setProgress(100, 'done');
        loadResult(jobId);
      } else if (job.status === 'failed' || job.status === 'cancelled') {
        notice(job.error || job.status, 'error');
        finishUi();
      } else {
        setProgress(job.percent || 0, job.phase);
        window.setTimeout(function () { pollJob(jobId); }, 1500);
      }
    } catch (error) {
      window.setTimeout(function () { pollJob(jobId); }, 2500);
    }
  }

  async function loadResult(jobId) {
    try {
      var response = await fetch('/api/jobs/' + encodeURIComponent(jobId));
      var job = await response.json();
      if (!job.result) throw new Error('Job completed without result metadata.');
      state.result = job.result;
      var urls = job.result.urls || {};
      var txt = await fetch(urls.txt).then(function (res) { return res.text(); });
      var srt = await fetch(urls.srt).then(function (res) { return res.text(); });
      var meta = job.result.duration_fmt + ' / ' + job.result.speedup_factor.toFixed(1) + 'x realtime / ' + job.result.segments_count + ' segments';
      text('result-meta-label', meta);
      var metaBox = $('result-meta');
      if (metaBox) metaBox.innerHTML = '<span class="label label-bright">' + escapeHtml(job.result.base_name) + '</span><span class="label label-dim">' + escapeHtml(meta) + '</span>';
      var txtArea = $('result-txt');
      var srtArea = $('result-srt');
      if (txtArea) txtArea.value = txt;
      if (srtArea) srtArea.value = srt;
      renderTasks(job.result.tasks || []);
      var dlTxt = $('btn-dl-txt');
      var dlSrt = $('btn-dl-srt');
      var dlMd = $('btn-dl-md');
      if (dlTxt) { dlTxt.disabled = false; dlTxt.onclick = function () { download(urls.download_txt); }; }
      if (dlSrt) { dlSrt.disabled = false; dlSrt.onclick = function () { download(urls.download_srt); }; }
      if (dlMd) { dlMd.disabled = false; dlMd.onclick = function () { download(urls.download_briefing); }; }
      setStatus('COMPLETE', 'active');
      appendLog('Result ready: ' + job.result.base_name);
      finishUi();
    } catch (error) {
      notice(error.message, 'error');
      appendLog('ERROR: ' + error.message);
      finishUi();
    }
  }

  function renderTasks(tasks) {
    var list = $('tasks-list');
    if (!list) return;
    if (!tasks.length) {
      list.innerHTML = '<p class="label label-dim">No task or exam announcements detected.</p>';
      return;
    }
    list.innerHTML = tasks.map(function (task) {
      var keywords = task.keywords || task.keyword || [];
      if (!Array.isArray(keywords)) keywords = [keywords];
      return '<article class="task-card">' +
        '<div class="task-card__head"><span class="task-card__time">' + escapeHtml(task.timestamp || '--') + '</span>' +
        '<span class="task-card__keywords">' + escapeHtml(keywords.join(' / ')) + '</span></div>' +
        '<p class="task-card__quote">' + escapeHtml(task.quote || task.context || '') + '</p>' +
        '</article>';
    }).join('');
  }

  function download(url) {
    var anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = '';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  }

  function hideResult() {
    var meta = $('result-meta');
    if (meta) meta.innerHTML = '<span class="label label-dim">NO RESULT YET</span>';
    var txt = $('result-txt'); if (txt) txt.value = '';
    var srt = $('result-srt'); if (srt) srt.value = '';
    var tasks = $('tasks-list'); if (tasks) tasks.innerHTML = '<p class="label label-dim">No tasks scanned yet.</p>';
    ['btn-dl-txt', 'btn-dl-srt', 'btn-dl-md'].forEach(function (id) {
      var button = $(id);
      if (button) { button.disabled = true; button.onclick = null; }
    });
    switchTab('txt');
  }

  function finishUi() {
    state.running = false;
    var start = $('btn-start');
    if (start) start.disabled = false;
    show('btn-cancel', false);
  }

  async function cancelJob() {
    if (!state.jobId) return;
    try {
      await fetch('/api/jobs/' + encodeURIComponent(state.jobId) + '/cancel', { method: 'POST' });
      appendLog('Cancellation requested. The active segment may finish first.');
      notice('Cancellation requested.', 'info');
    } catch (error) {
      notice('Cancel failed: ' + error.message, 'error');
    }
  }

  function switchTab(name) {
    ['txt', 'tasks', 'srt'].forEach(function (key) {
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
      var response = await fetch('/static/art/ascii/unicode_blocks_38w.txt');
      if (response.ok) $('tool-ascii').textContent = await response.text();
    } catch (error) { /* optional */ }
  }

  function on(id, event, handler) {
    var el = $(id);
    if (el) el.addEventListener(event, handler);
  }

  function init() {
    bindDropzone();
    on('tab-upload', 'click', function () { setSourceMode('upload'); });
    on('tab-url', 'click', function () { setSourceMode('url'); });
    on('topic-select', 'change', function () {
      var sel = $('topic-select');
      show('custom-topic-wrap', sel ? sel.value === 'custom' : false);
    });
    on('btn-start', 'click', startJob);
    on('btn-cancel', 'click', cancelJob);
    on('view-txt', 'click', function () { switchTab('txt'); });
    on('view-tasks', 'click', function () { switchTab('tasks'); });
    on('view-srt', 'click', function () { switchTab('srt'); });
    window.addEventListener('beforeunload', closeEvents);
    loadSignature();
    fetch('/api/status').then(function (response) { return response.json(); }).then(function (status) {
      var gpu = status.gpu && status.gpu.devices ? status.gpu.devices.length : 0;
      text('eta-label', gpu + ' GPU / ' + (status.engine_loaded ? 'ENGINE LOADED' : 'ENGINE IDLE'));
    }).catch(function () {});
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
