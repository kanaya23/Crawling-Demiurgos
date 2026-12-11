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
    result: null,
    activeTab: 'txt',
    uploadController: null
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
  function summarizeHttpError(status, bodyText) {
    var raw = String(bodyText || '');
    var titleMatch = raw.match(/<title>([^<]+)<\/title>/i);
    if (titleMatch && titleMatch[1]) {
      return 'HTTP ' + status + ' (' + titleMatch[1].trim() + ')';
    }
    var trimmed = raw.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim();
    if (trimmed.length > 180) trimmed = trimmed.slice(0, 180) + '...';
    return 'HTTP ' + status + (trimmed ? ': ' + trimmed : '');
  }

  function isRetryableStatus(status) {
    return status === 429 || status === 502 || status === 503 || status === 504 || status === 520 || status === 522 || status === 524;
  }

  function sleepMs(ms, signal) {
    return new Promise(function (resolve, reject) {
      if (signal && signal.aborted) {
        var err = new Error('Aborted');
        err.name = 'AbortError';
        reject(err);
        return;
      }
      var timer = window.setTimeout(function () {
        if (signal && onAbort) signal.removeEventListener('abort', onAbort);
        resolve();
      }, ms);
      var onAbort = function () {
        window.clearTimeout(timer);
        var err = new Error('Aborted');
        err.name = 'AbortError';
        reject(err);
      };
      if (signal) signal.addEventListener('abort', onAbort, { once: true });
    });
  }

  async function uploadFile(file) {
    var chunkSize = 4 * 1024 * 1024;
    var total = Math.max(1, Math.ceil(file.size / chunkSize));
    var uploadId = 'up_' + Date.now() + '_' + Math.random().toString(36).slice(2, 8);
    state.uploadController = new AbortController();
    var signal = state.uploadController.signal;
    var lastLoggedBucket = -1;
    for (var index = 0; index < total; index += 1) {
      var start = index * chunkSize;
      var end = Math.min(start + chunkSize, file.size);
      var percent = 3 + ((index + 1) / total) * 8;
      setProgress(percent, 'uploading (' + (index + 1) + '/' + total + ')');
      var bucket = Math.floor(((index + 1) / total) * 5);
      if (index === 0 || (index + 1) === total || bucket > lastLoggedBucket) {
        lastLoggedBucket = bucket;
        appendLog('Uploading chunk ' + (index + 1) + '/' + total + '...');
      }

      var maxAttempts = 5;
      var uploaded = false;
      var lastErr = null;
      for (var attempt = 1; attempt <= maxAttempts; attempt += 1) {
        var form = new FormData();
        form.append('chunk', file.slice(start, end), file.name);
        form.append('chunkIndex', String(index));
        form.append('totalChunks', String(total));
        form.append('fileName', file.name);
        form.append('uploadId', uploadId);
        try {
          var response = await fetch('/api/upload-chunk', { method: 'POST', body: form, signal: signal });
          if (response.ok) {
            uploaded = true;
            break;
          }
          var errorText = await response.text();
          var summary = summarizeHttpError(response.status, errorText);
          lastErr = new Error('Chunk ' + (index + 1) + '/' + total + ' failed: ' + summary);
          if (!isRetryableStatus(response.status) || attempt >= maxAttempts) {
            throw lastErr;
          }
          var delayMs = Math.min(8000, 1200 * Math.pow(2, attempt - 1));
          appendLog('Retry ' + attempt + '/' + (maxAttempts - 1) + ' for chunk ' + (index + 1) + ' (' + summary + ')...');
          await sleepMs(delayMs, signal);
        } catch (err) {
          if (err && err.name === 'AbortError') throw err;
          lastErr = err;
          if (attempt >= maxAttempts) throw err;
          var netDelay = Math.min(8000, 1200 * Math.pow(2, attempt - 1));
          appendLog('Retry ' + attempt + '/' + (maxAttempts - 1) + ' for chunk ' + (index + 1) + ' (' + (err.message || 'network error') + ')...');
          await sleepMs(netDelay, signal);
        }
      }
      if (!uploaded && lastErr) throw lastErr;
    }
    appendLog('Assembling upload on the host...');
    var assembled = await fetch('/api/assemble-upload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uploadId: uploadId, fileName: file.name }),
      signal: signal
    });
    state.uploadController = null;
    if (!assembled.ok) {
      throw new Error('Assembly failed: ' + summarizeHttpError(assembled.status, await assembled.text()));
    }
    var data = await assembled.json();
    if (!data.uploadToken) throw new Error(data.detail || 'Assembly failed');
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
        customTopic: $('topic-select').value === 'custom' ? ($('custom-topic').value || '').trim() : null,
        initialPrompt: ($('initial-prompt') ? $('initial-prompt').value : '').trim() || null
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
      state.uploadController = null;
      if (error && error.name === 'AbortError') {
        appendLog('Upload cancelled.');
        setStatus('CANCELLED', 'error');
        setProgress(0, 'cancelled');
        finishUi();
        return;
      }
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
      var liveLabel = payload.log || payload.message || payload.phase;
      if (payload.percent !== undefined) setProgress(payload.percent, liveLabel);
      else if (liveLabel) text('phase-label', String(liveLabel).slice(0, 120).toUpperCase());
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
      if (state.retries >= 2) {
        notice('Switched to live polling.', 'info');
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
        setStatus(job.status === 'cancelled' ? 'CANCELLED' : 'FAILED', 'error');
        notice(job.error || job.status, 'error');
        if (job.error) appendLog('ERROR: ' + job.error);
        finishUi();
      } else {
        setProgress(job.percent || 0, job.message || job.phase);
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
      var briefing = urls.briefing ? await fetch(urls.briefing).then(function (res) { return res.ok ? res.text() : ''; }) : '';
      var meta = job.result.duration_fmt + ' / ' + job.result.speedup_factor.toFixed(1) + 'x realtime / ' + job.result.segments_count + ' segments';
      var metaBox = $('result-meta');
      if (metaBox) metaBox.innerHTML = '<span class="label label-bright">' + escapeHtml(job.result.base_name) + '</span><span class="label label-dim">' + escapeHtml(meta) + '</span>';
      var txtArea = $('result-txt');
      var srtArea = $('result-srt');
      var briefArea = $('result-briefing');
      if (txtArea) txtArea.value = txt;
      if (srtArea) srtArea.value = srt;
      if (briefArea) briefArea.value = briefing;
      renderTasks(job.result.tasks || []);
      var copyBtn = $('btn-copy-active');
      if (copyBtn) copyBtn.disabled = false;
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
    var brief = $('result-briefing'); if (brief) brief.value = '';
    var srt = $('result-srt'); if (srt) srt.value = '';
    var tasks = $('tasks-list'); if (tasks) tasks.innerHTML = '<p class="label label-dim">No tasks scanned yet.</p>';
    ['btn-copy-active', 'btn-dl-txt', 'btn-dl-srt', 'btn-dl-md'].forEach(function (id) {
      var button = $(id);
      if (button) { button.disabled = true; if (id !== 'btn-copy-active') button.onclick = null; }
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
    if (state.uploadController) {
      state.uploadController.abort();
      state.uploadController = null;
      return;
    }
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
    state.activeTab = name;
    ['txt', 'tasks', 'briefing', 'srt'].forEach(function (key) {
      show('pane-' + key, key === name);
      var button = $('view-' + key);
      if (button) {
        button.classList.toggle('is-active', key === name);
        button.setAttribute('aria-selected', key === name ? 'true' : 'false');
      }
    });
  }

  function copyActiveResult() {
    var content = '';
    if (state.activeTab === 'srt') content = ($('result-srt') && $('result-srt').value) || '';
    else if (state.activeTab === 'briefing') content = ($('result-briefing') && $('result-briefing').value) || '';
    else if (state.activeTab === 'tasks') content = ($('tasks-list') && $('tasks-list').innerText) || '';
    else content = ($('result-txt') && $('result-txt').value) || '';
    if (!content) return;
    var btn = $('btn-copy-active');
    var done = function () {
      if (btn) {
        btn.textContent = 'COPIED';
        window.setTimeout(function () { btn.textContent = 'COPY'; }, 1200);
      }
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(content).then(done).catch(function () {});
    }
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
    on('view-briefing', 'click', function () { switchTab('briefing'); });
    on('view-srt', 'click', function () { switchTab('srt'); });
    on('btn-copy-active', 'click', copyActiveResult);
    window.addEventListener('beforeunload', closeEvents);
    loadSignature();
    fetch('/api/status', { cache: 'no-store' }).then(function (response) { return response.json(); }).then(function (status) {
      var gpu = status.gpu && status.gpu.devices ? status.gpu.devices.length : 0;
      text('eta-label', gpu + ' GPU / ' + (status.engine_loaded ? 'ENGINE LOADED' : 'ENGINE IDLE'));
      if (status.model_size) {
        text('model-badge', 'WHISPER ' + String(status.model_size).toUpperCase());
      }
      if (status.lite || gpu < 2) {
        var modeSel = $('mode-select');
        if (modeSel) modeSel.value = 'single';
      }
      var resumeId = status.active_job || status.latest_job;
      if (resumeId && !state.jobId) {
        fetch('/api/jobs/' + encodeURIComponent(resumeId), { cache: 'no-store' }).then(function (jr) {
          return jr.ok ? jr.json() : null;
        }).then(function (job) {
          if (!job) return;
          state.jobId = resumeId;
          if (job.logs && job.logs.length) {
            var log = $('log');
            if (log) log.textContent = job.logs.join('\n') + '\n';
            state.logCount = job.logs.length;
          }
          if (job.status === 'running' || job.status === 'queued') {
            state.running = true;
            setStatus('RUNNING', 'warn');
            setProgress(job.percent || 0, job.phase);
            var start = $('btn-start');
            if (start) start.disabled = true;
            show('btn-cancel', true);
            openEvents(resumeId, state.logCount);
          } else if (job.status === 'completed' && job.result) {
            setProgress(100, 'done');
            loadResult(resumeId);
          }
        }).catch(function () {});
      }
    }).catch(function () {});
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
