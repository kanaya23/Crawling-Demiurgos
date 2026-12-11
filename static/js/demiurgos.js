/* ==========================================================================
   DEMIURGOS / DASHBOARD CONTROLLER
   State -> masthead/specimen/catalog. Drawer install SSE. Slot activation.
   Versioned workstation iframe. Diagnostics. No per-tool branches.
   ========================================================================== */

(function () {
  'use strict';

  var app = {
    state: null,
    selectedToolId: null,
    drawerOpen: false,
    installSource: null,
    installSeq: 0,
    installDone: false,
    installRetries: 0,
    installingToolId: null,
    workstationOpen: false,
    workstationGeneration: null,
    pollTimer: null,
    pollDelay: 2500,
    fetching: false,
    diagnosticsRaw: null,
    confirmResolve: null,
    lastErrorToast: 0,
    fsData: null,
    fsActiveFolder: 'shared',
    fsOpen: false,
    fsSearch: '',
    catalogSignature: '',
    drawerLogMode: 'sse',
    drawerLogCache: '',
    tunnelUrl: null
  };

  function $(id) { return document.getElementById(id); }
  function on(id, event, handler) {
    var element = $(id);
    if (element) element.addEventListener(event, handler);
  }
  function text(id, value) {
    var element = $(id);
    if (element) element.textContent = value;
  }
  function html(id, value) {
    var element = $(id);
    if (element) element.innerHTML = value;
  }
  function escapeHtml(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }
  function titleCase(value) {
    return String(value || '').replace(/[_-]/g, ' ').replace(/\b\w/g, function (m) { return m.toUpperCase(); });
  }
  function currentTheme() {
    return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
  }
  function applyTheme(theme) {
    var next = theme === 'dark' ? 'dark' : 'light';
    if (next === 'dark') {
      document.documentElement.dataset.theme = 'dark';
    } else {
      delete document.documentElement.dataset.theme;
    }
    try { localStorage.setItem('demiurgos-theme', next); } catch (e) {}
    var icon = $('theme-toggle-icon');
    var btn = $('btn-theme-toggle');
    if (icon) icon.textContent = next === 'dark' ? 'light_mode' : 'dark_mode';
    if (btn) btn.setAttribute('aria-label', next === 'dark' ? 'Switch to light theme' : 'Switch to dark theme');
    try {
      window.dispatchEvent(new CustomEvent('demiurgos:themechange', { detail: { theme: next } }));
    } catch (e) {}
    var frame = $('tool-iframe');
    if (frame && frame.contentWindow) {
      try { frame.contentWindow.postMessage({ type: 'demiurgos:theme', theme: next }, '*'); } catch (e) {}
    }
  }
  function initTheme() {
    applyTheme(currentTheme());
  }
  function syncBodyLock() {
    var diagOpen = $('diagnostics') && $('diagnostics').classList.contains('is-open');
    var confirmOpen = $('confirm') && $('confirm').classList.contains('is-open');
    var locked = Boolean(app.drawerOpen || app.workstationOpen || app.fsOpen || diagOpen || confirmOpen);
    document.body.classList.toggle('is-locked', locked);
  }
  function copyText(value, successMsg) {
    if (!value) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(value)
        .then(function () { toast(successMsg || 'Copied to clipboard.', 'success'); })
        .catch(function () { toast('Clipboard unavailable.', 'error'); });
      return;
    }
    var area = document.createElement('textarea');
    area.value = value;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand('copy');
      toast(successMsg || 'Copied to clipboard.', 'success');
    } catch (error) {
      toast('Clipboard unavailable.', 'error');
    }
    area.remove();
  }

  // ---------------------------------------------------------------------
  // State polling
  // ---------------------------------------------------------------------
  async function fetchState() {
    if (app.fetching) return app.state;
    app.fetching = true;
    try {
      var response = await fetch('/_demiurgos/api/state', { cache: 'no-store' });
      if (!response.ok) throw new Error('state HTTP ' + response.status);
      var data = await response.json();
      app.state = data;
      app.pollDelay = 2500;
      render(data);
      setConnection(true);
      return data;
    } catch (error) {
      app.pollDelay = Math.min(15000, Math.round(app.pollDelay * 1.6));
      setConnection(false);
      if (Date.now() - app.lastErrorToast > 12000) {
        app.lastErrorToast = Date.now();
        toast('Hub state unavailable. Retrying with backoff.', 'error');
      }
      return app.state;
    } finally {
      app.fetching = false;
    }
  }

  function schedulePoll() {
    if (app.pollTimer) window.clearTimeout(app.pollTimer);
    var delay = document.hidden ? Math.max(8000, app.pollDelay) : app.pollDelay;
    app.pollTimer = window.setTimeout(poll, delay);
  }

  async function poll() {
    await fetchState();
    schedulePoll();
  }

  async function fetchStateNow() {
    if (app.pollTimer) window.clearTimeout(app.pollTimer);
    var data = await fetchState();
    schedulePoll();
    return data;
  }

  function setConnection(live) {
    var status = $('colophon-status');
    if (!status) return;
    status.hidden = Boolean(live);
    status.classList.toggle('is-live', live);
    status.classList.toggle('is-error', !live);
    text('colophon-status-text', live ? 'Hub connected' : 'Reconnecting to hub...');
    if (!live) {
      var linkbar = $('hero-linkbar');
      if (linkbar) linkbar.hidden = false;
      text('hero-tunnel-note', 'Hub connection lost. Retrying...');
    }
  }

  // ---------------------------------------------------------------------
  // Render
  // ---------------------------------------------------------------------
  function render(data) {
    if (!data) return;
    renderModeBranding(data);
    renderMasthead(data);
    renderTelemetryCards(data);
    renderCatalog(data);
    renderColophon(data);
    if (app.drawerOpen) renderDrawerDynamic();
    syncWorkstation(data);
  }

  function renderModeBranding(data) {
    var srv = data.server || {};
    var isLite = Boolean(srv.lite);
    if (isLite) {
      text('brand-word', 'DemiUrgos Lite');
      text('hero-eyebrow', 'DemiUrgos Lite');
      text('hero-lede', 'Voice, speech, and image restoration instruments on a single GPU.');
      if (document.title.indexOf('Lite') === -1) {
        document.title = 'DemiUrgos Lite';
      }
    }
  }

  function renderMasthead(data) {
    var slot = data.slot || {};
    var chip = $('slot-chip');
    var evict = $('btn-evict');
    if (chip) {
      var slotIdle = !slot.state || slot.state === 'IDLE';
      chip.hidden = slotIdle;
      chip.classList.toggle('is-active', slot.state === 'RUNNING');
      chip.classList.toggle('is-error', slot.state === 'ERROR');
      if (slot.state === 'RUNNING' && slot.tool_id) {
        text('slot-text', slot.tool_name || titleCase(slot.tool_id));
        chip.title = 'Open ' + (slot.tool_name || slot.tool_id) + ' on :' + slot.port;
      } else if (slot.state === 'ERROR') {
        text('slot-text', 'Slot error');
        chip.title = slot.error || 'Slot error';
      } else if (slot.state === 'ACTIVATING') {
        text('slot-text', 'Starting slot...');
        chip.title = 'Starting a tool';
      } else if (slot.state === 'EVICTING') {
        text('slot-text', 'Evicting slot...');
        chip.title = 'Releasing VRAM';
      } else {
        text('slot-text', 'Idle');
        chip.title = 'Slot is idle';
      }
    }
    if (evict) {
      var canEvict = ['RUNNING', 'ERROR', 'ACTIVATING'].indexOf(slot.state) !== -1;
      evict.classList.toggle('is-visible', canEvict);
    }

    var tunnel = data.tunnel || {};
    var tunnelChip = $('tunnel-chip');
    if (tunnelChip) {
      var showTunnelChip = Boolean(tunnel.status && tunnel.status !== 'disabled');
      tunnelChip.hidden = !showTunnelChip;
      tunnelChip.classList.toggle('is-live', tunnel.status === 'live');
      tunnelChip.classList.toggle('is-error', tunnel.status === 'error');
      tunnelChip.classList.toggle('is-starting', tunnel.status === 'starting' || tunnel.status === 'restarting');
      if (tunnel.status === 'live') {
        text('tunnel-text', 'Tunnel live');
        tunnelChip.title = tunnel.url || 'Tunnel live';
      } else if (tunnel.status === 'starting') {
        text('tunnel-text', 'Tunnel starting');
        tunnelChip.title = tunnel.error || 'Waiting for Cloudflare';
      } else if (tunnel.status === 'restarting') {
        text('tunnel-text', 'Tunnel restarting');
        tunnelChip.title = tunnel.error || 'Restarting cloudflared';
      } else if (tunnel.status === 'error') {
        text('tunnel-text', 'Tunnel error');
        tunnelChip.title = (tunnel.error_code || 'error') + ' / ' + (tunnel.error || '');
      }
    }

    var linkbar = $('hero-linkbar');
    var note = $('hero-tunnel-note');
    var copyBtn = $('hero-copy-tunnel');
    app.tunnelUrl = (tunnel.status === 'live' && tunnel.url) ? tunnel.url : null;
    if (linkbar) {
      linkbar.hidden = !(app.tunnelUrl || tunnel.status === 'error');
    }
    if (note) {
      if (app.tunnelUrl) {
        note.textContent = app.tunnelUrl;
      } else if (tunnel.status === 'error') {
        note.textContent = 'Tunnel error: ' + (tunnel.error_code || 'see diagnostics');
      } else {
        note.textContent = '';
      }
    }
    if (copyBtn) {
      copyBtn.hidden = !app.tunnelUrl;
    }
    var backBtn = $('btn-back-catalog');
    if (backBtn) {
      backBtn.classList.toggle('is-visible', Boolean(app.workstationOpen));
    }
  }

  function statusLabel(status) {
    return ({
      ACTIVE: 'Active',
      READY: 'Ready',
      INSTALLING: 'Installing',
      ERROR: 'Error',
      NOT_INSTALLED: 'Not installed'
    })[status] || String(status || 'Unknown');
  }

  function actionLabel(tool) {
    if (tool.status === 'ACTIVE') return 'Open workstation';
    if (tool.status === 'INSTALLING') return 'Installing...';
    if (tool.status === 'READY') return 'Launch';
    if (tool.status === 'ERROR') return tool.install && tool.install.ready ? 'Launch' : 'Retry install';
    return 'Install';
  }

  function renderCatalog(data) {
    var grid = $('tool-grid');
    if (!grid) return;
    var tools = data.tools || [];
    text('catalog-count', String(tools.length) + (tools.length === 1 ? ' instrument' : ' instruments'));
    if (!tools.length) {
      if (app.catalogSignature !== 'EMPTY') {
        app.catalogSignature = 'EMPTY';
        grid.innerHTML = '<div class="catalog-empty">No valid manifests were found in manifests/.</div>';
      }
      return;
    }
    var sig = JSON.stringify(tools.map(function (t) {
      return [
        t.id,
        t.status,
        t.version,
        t.vram_gb,
        t.install && t.install.ready,
        t.runtime && t.runtime.preferred_port,
        t.art && t.art.file
      ];
    }));
    if (sig === app.catalogSignature) {
      return;
    }
    app.catalogSignature = sig;
    var focusedToolId = document.activeElement && document.activeElement.dataset
      ? document.activeElement.dataset.toolId
      : null;
    grid.innerHTML = tools.map(function (tool) {
      var badgeClass = tool.status === 'ACTIVE' ? 'badge--active' : (tool.status === 'ERROR' ? 'badge--error' : (tool.status === 'READY' ? 'badge--blue' : 'badge--idle'));
      var cardClasses = 'tool-card'
        + (tool.status === 'INSTALLING' ? ' is-busy' : '')
        + (tool.status === 'ACTIVE' ? ' is-active-slot' : '');
      var badgesHtml = (tool.badges || []).slice(0, 1).map(function (b) {
        var cls = String(b).toLowerCase() === 'soli-optimized' ? 'badge badge--active' : 'badge badge--idle';
        return '<span class="' + cls + '">' + escapeHtml(b) + '</span>';
      }).join('');
      return '<article class="' + cardClasses + '" data-tool-id="' + escapeHtml(tool.id) + '" tabindex="0" role="button" aria-label="Inspect ' + escapeHtml(tool.name) + '">' +
        '<div class="tool-card__body">' +
          '<div class="tool-card__top"><span class="label">' + escapeHtml(titleCase(tool.category || 'Instrument')) + '</span>' +
          '<span class="badge ' + badgeClass + '">' + escapeHtml(statusLabel(tool.status)) + '</span></div>' +
          '<h3 class="tool-card__title">' + escapeHtml(tool.name) + '</h3>' +
          '<p class="tool-card__summary">' + escapeHtml(tool.summary) + '</p>' +
          '<div class="tool-card__action"><div class="tool-card__badges">' + badgesHtml + '</div>' +
          '<span class="btn ' + (tool.status === 'READY' || tool.status === 'ACTIVE' ? 'btn--paper' : 'btn--tonal') + ' btn--compact">' + escapeHtml(actionLabel(tool)) + '</span></div>' +
        '</div>' +
      '</article>';
    }).join('');
    Array.prototype.forEach.call(grid.querySelectorAll('[data-tool-id]'), function (card) {
      var open = function () { openToolDrawer(card.dataset.toolId); };
      card.addEventListener('click', open);
      card.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          open();
        }
      });
      if (focusedToolId && card.dataset.toolId === focusedToolId) {
        card.focus({ preventScroll: true });
      }
    });
  }

  function renderTelemetryCards(data) {
    var gpu = data.gpu || {};
    var devices = gpu.devices || [];
    var d0 = devices[0];
    var d1 = devices[1];
    var ram = data.ram || {};

    if (d0) {
      text('card-gpu-0-title', d0.name || 'Primary GPU');
      text('card-gpu-0-util', (d0.gpu_util_pct || 0) + '%');
      text('card-gpu-0-temp', (d0.temp_c || '--') + '°C');
      var u0 = Number(d0.vram_used_mb || 0);
      var t0 = Number(d0.vram_total_mb || 0);
      text('card-gpu-0-vram', (u0 / 1024).toFixed(1) + ' / ' + (t0 / 1024).toFixed(1) + ' GB');
      var f0 = $('card-gpu-0-fill');
      if (f0) f0.style.transform = 'scaleX(' + (t0 ? Math.max(0, Math.min(1, u0 / t0)) : 0) + ')';
      text('card-gpu-0-name', (d0.name || 'Tesla T4') + ' · ' + (gpu.source || 'nvidia-smi'));
    } else {
      text('card-gpu-0-title', 'Primary Compute');
      text('card-gpu-0-util', gpu.available ? '0%' : 'OFFLINE');
      text('card-gpu-0-temp', '--');
      text('card-gpu-0-vram', '-- / --');
      var f0_off = $('card-gpu-0-fill');
      if (f0_off) f0_off.style.transform = 'scaleX(0)';
      text('card-gpu-0-name', gpu.error || 'Driver unavailable');
    }

    var srv = data.server || {};
    var disk = data.disk || {};
    if (d1) {
      text('card-gpu-1-eyebrow', 'GPU 1');
      text('card-gpu-1-title', d1.name || 'Secondary GPU');
      text('card-gpu-1-icon', 'developer_board');
      text('card-gpu-1-lbl-a', 'Utilization');
      text('card-gpu-1-lbl-b', 'Temperature');
      text('card-gpu-1-lbl-bar', 'VRAM');
      text('card-gpu-1-util', (d1.gpu_util_pct || 0) + '%');
      text('card-gpu-1-temp', (d1.temp_c || '--') + '°C');
      var u1 = Number(d1.vram_used_mb || 0);
      var t1 = Number(d1.vram_total_mb || 0);
      text('card-gpu-1-vram', (u1 / 1024).toFixed(1) + ' / ' + (t1 / 1024).toFixed(1) + ' GB');
      var f1 = $('card-gpu-1-fill');
      if (f1) f1.style.transform = 'scaleX(' + (t1 ? Math.max(0, Math.min(1, u1 / t1)) : 0) + ')';
      text('card-gpu-1-name', (d1.name || 'Tesla T4') + ' · ' + (gpu.source || 'nvidia-smi'));
    } else if (srv.lite || devices.length === 1) {
      text('card-gpu-1-eyebrow', 'Storage');
      text('card-gpu-1-title', 'Workspace Disk');
      text('card-gpu-1-icon', 'hard_drive');
      text('card-gpu-1-lbl-a', 'Used');
      text('card-gpu-1-lbl-b', 'Free');
      text('card-gpu-1-lbl-bar', 'Disk');
      if (disk && disk.available) {
        text('card-gpu-1-util', (disk.percent || 0) + '%');
        text('card-gpu-1-temp', (disk.free_gb || 0) + ' GB');
        text('card-gpu-1-vram', (disk.used_gb || 0) + ' / ' + (disk.total_gb || 0) + ' GB');
        var fdisk = $('card-gpu-1-fill');
        if (fdisk) fdisk.style.transform = 'scaleX(' + Math.max(0, Math.min(1, (disk.percent || 0) / 100)) + ')';
        text('card-gpu-1-name', (srv.environment === 'colab' ? 'Colab /content' : 'Single-T4') + ' · Weights & Cache');
      } else {
        text('card-gpu-1-util', '--%');
        text('card-gpu-1-temp', '-- GB');
        text('card-gpu-1-vram', '-- / -- GB');
        var fdisk_off = $('card-gpu-1-fill');
        if (fdisk_off) fdisk_off.style.transform = 'scaleX(0)';
        text('card-gpu-1-name', 'Single-T4 Mode');
      }
    } else {
      text('card-gpu-1-eyebrow', 'GPU 1');
      text('card-gpu-1-title', 'Secondary Compute');
      text('card-gpu-1-icon', 'developer_board');
      text('card-gpu-1-lbl-a', 'Utilization');
      text('card-gpu-1-lbl-b', 'Temperature');
      text('card-gpu-1-lbl-bar', 'VRAM');
      text('card-gpu-1-util', 'Standby');
      text('card-gpu-1-temp', '--');
      text('card-gpu-1-vram', '0.0 / 16.0 GB');
      var f1_off = $('card-gpu-1-fill');
      if (f1_off) f1_off.style.transform = 'scaleX(0)';
      text('card-gpu-1-name', 'Dual T4 Slot Reserve');
    }

    if (ram && ram.available) {
      text('card-ram-title', 'Host System Memory');
      text('card-ram-util', (ram.percent || 0) + '%');
      text('card-ram-free', (ram.free_gb || 0) + ' GB');
      text('card-ram-val', (ram.used_gb || 0) + ' / ' + (ram.total_gb || 0) + ' GB');
      var fram = $('card-ram-fill');
      if (fram) fram.style.transform = 'scaleX(' + Math.max(0, Math.min(1, (ram.percent || 0) / 100)) + ')';
      text('card-ram-meta', 'Kernel & Active Slot Processes');
    } else {
      text('card-ram-title', 'Host System Memory');
      text('card-ram-util', '--%');
      text('card-ram-free', '-- GB');
      text('card-ram-val', '-- / -- GB');
      var fram_off = $('card-ram-fill');
      if (fram_off) fram_off.style.transform = 'scaleX(0)';
      text('card-ram-meta', 'Memory metrics unavailable');
    }
  }

  function renderColophon(data) {
    if (!data) return;
    var ver = $('footer-version');
    if (ver && data.server) ver.textContent = 'v' + data.server.version;
  }

  // ---------------------------------------------------------------------
  // Tool drawer
  // ---------------------------------------------------------------------
  function currentTool() {
    if (!app.state || !app.selectedToolId) return null;
    return (app.state.tools || []).filter(function (tool) { return tool.id === app.selectedToolId; })[0] || null;
  }

  function openToolDrawer(toolId) {
    var tool = null;
    if (app.state) {
      tool = (app.state.tools || []).filter(function (item) { return item.id === toolId; })[0] || null;
    }
    if (!tool) {
      toast('Tool not found in the current state.', 'error');
      return;
    }
    app.selectedToolId = toolId;
    app.drawerOpen = true;
    app.drawerLogMode = 'sse';
    var backdrop = $('drawer-backdrop');
    if (backdrop) {
      backdrop.classList.add('is-open');
      backdrop.setAttribute('aria-hidden', 'false');
    }
    syncBodyLock();
    renderDrawerStatic(tool);
    renderDrawerDynamic();
    setDrawerLogMode('sse');
    var logDetails = $('drawer-log-details');
    if (logDetails) logDetails.open = (tool.status === 'INSTALLING' || tool.status === 'ERROR');
    if (app.installingToolId && app.installingToolId !== toolId) {
      closeInstallStream();
      app.installingToolId = null;
      app.installDone = true;
      resetLog('No log output yet.');
    } else if (!app.installingToolId) {
      resetLog('No log output yet.');
    }
    if (tool.status === 'INSTALLING' && !app.installSource) {
      openInstallStream(toolId, 0);
    }
    var close = $('drawer-close');
    if (close) close.focus();
  }

  function closeToolDrawer() {
    app.drawerOpen = false;
    var backdrop = $('drawer-backdrop');
    if (backdrop) {
      backdrop.classList.remove('is-open');
      backdrop.setAttribute('aria-hidden', 'true');
    }
    syncBodyLock();
    app.selectedToolId = null;
  }

  function specCell(label, value) {
    return '<div class="spec-cell"><span>' + escapeHtml(label) + '</span><b title="' + escapeHtml(value) + '">' + escapeHtml(value) + '</b></div>';
  }

  function renderDrawerStatic(tool) {
    var art = tool.art || {};
    var runtime = tool.runtime || {};
    var badge = $('drawer-status');
    text('drawer-category', titleCase(tool.category || 'Workstation tool'));
    text('drawer-version', 'v' + (tool.version || '--'));
    text('drawer-title', tool.name || tool.id);
    text('drawer-summary', tool.summary || '');
    text('drawer-desc', tool.description || '');
    text('drawer-port-label', 'Port :' + (runtime.preferred_port || '--'));
    if (badge) {
      badge.textContent = statusLabel(tool.status);
      badge.className = 'badge ' + (tool.status === 'ACTIVE' ? 'badge--active' : (tool.status === 'ERROR' ? 'badge--error' : (tool.status === 'READY' ? 'badge--blue' : 'badge--idle')));
    }
    var specs = $('drawer-specs');
    if (specs) {
      specs.innerHTML = [
        specCell('VRAM budget', (tool.vram_gb || '--') + ' GB'),
        specCell('Runtime port', ':' + (runtime.preferred_port || '--')),
        specCell('Health probe', runtime.health_path || '--'),
        specCell('Entrypoint', runtime.entrypoint || '--'),
        specCell('Art plate', (art.plate || '--') + ' / ' + (art.columns || '--') + 'w'),
        specCell('Version', (tool.version || '--'))
      ].join('');
    }
    html('drawer-notice', '');
  }

  function renderDrawerDynamic() {
    var tool = currentTool();
    if (!tool) return;
    var badge = $('drawer-status');
    if (badge) {
      badge.textContent = statusLabel(tool.status);
      badge.className = 'badge ' + (tool.status === 'ACTIVE' ? 'badge--active' : (tool.status === 'ERROR' ? 'badge--error' : (tool.status === 'READY' ? 'badge--blue' : 'badge--idle')));
    }
    var probe = tool.install || {};
    text('drawer-probe', probe.ready ? 'Ready' : (tool.status === 'INSTALLING' ? 'Installing' : 'Needs setup'));
    var steps = $('drawer-steps');
    if (steps) {
      var items = probe.steps || [];
      if (!items.length) {
        steps.innerHTML = '<div class="install-step"><span class="install-step__mark">?</span><span>No install steps declared</span><em>--</em></div>';
      } else {
        steps.innerHTML = items.map(function (step) {
          return '<div class="install-step ' + (step.done ? 'is-done' : '') + '">' +
            '<span class="install-step__mark">' + (step.done ? '✓' : '·') + '</span>' +
            '<span>' + escapeHtml(step.label) + '</span>' +
            '<em>' + escapeHtml(step.detail || '') + '</em>' +
            '</div>';
        }).join('');
      }
    }

    var action = $('drawer-action');
    var secondary = $('drawer-secondary');
    var evictBtn = $('drawer-evict');
    var slot = (app.state && app.state.slot) || {};
    if (action) {
      action.textContent = actionLabel(tool);
      action.className = 'btn ' + (tool.status === 'READY' || tool.status === 'ACTIVE' ? 'btn--paper' : 'btn--blue');
      action.disabled = tool.status === 'INSTALLING' || Boolean(tool.errors && tool.errors.length && !probe.ready);
    }
    if (secondary) {
      secondary.style.display = tool.status === 'INSTALLING' ? 'inline-flex' : 'none';
      secondary.textContent = 'Cancel install';
    }
    if (evictBtn) {
      var showEvict = tool.status === 'ACTIVE' || (tool.status === 'ERROR' && slot.state === 'ERROR');
      evictBtn.style.display = showEvict ? 'inline-flex' : 'none';
    }

    var notice = $('drawer-notice');
    if (notice) {
      if (tool.errors && tool.errors.length) {
        notice.innerHTML = '<div class="notice">' + escapeHtml(tool.errors.join('\n')) + '</div>';
      } else if (tool.status === 'ERROR') {
        notice.innerHTML = '<div class="notice">' + escapeHtml((slot.error_code || 'ERROR') + ' / ' + (slot.error || 'The slot failed. Inspect runtime log and evict.')) + '</div>';
      } else if (!probe.ready && tool.status === 'NOT_INSTALLED') {
        var missing = (probe.missing_modules || []).join(', ');
        notice.innerHTML = '<div class="notice is-info">Build plan: ' + escapeHtml(missing || 'install steps pending') + '</div>';
      } else {
        notice.innerHTML = '';
      }
    }
  }

  async function loadRuntimeLog(toolId) {
    var logEl = $('drawer-log');
    if (!toolId || !logEl) return;
    logEl.classList.remove('is-empty');
    logEl.textContent = 'Loading runtime log for ' + toolId + '...\n';
    try {
      var res = await fetch('/_demiurgos/api/tools/' + encodeURIComponent(toolId) + '/logs?offset=0&limit=200', { cache: 'no-store' });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      var data = await res.json();
      if (app.drawerLogMode !== 'runtime') return;
      logEl.textContent = data.lines ? data.lines : '--- No runtime log entries yet ---\n';
      logEl.scrollTop = logEl.scrollHeight;
    } catch (err) {
      if (app.drawerLogMode === 'runtime') {
        logEl.textContent = 'Could not load runtime log: ' + err.message + '\n';
      }
    }
  }

  function setDrawerLogMode(mode) {
    app.drawerLogMode = mode;
    var sseTab = $('drawer-log-tab-sse');
    var rtTab = $('drawer-log-tab-runtime');
    var refreshBtn = $('drawer-log-refresh');
    var logEl = $('drawer-log');
    if (sseTab) {
      sseTab.classList.toggle('is-active', mode === 'sse');
      sseTab.setAttribute('aria-selected', mode === 'sse' ? 'true' : 'false');
    }
    if (rtTab) {
      rtTab.classList.toggle('is-active', mode === 'runtime');
      rtTab.setAttribute('aria-selected', mode === 'runtime' ? 'true' : 'false');
    }
    if (refreshBtn) refreshBtn.style.display = mode === 'runtime' ? 'inline-flex' : 'none';
    if (mode === 'runtime') {
      if (logEl) app.drawerLogCache = logEl.textContent;
      if (app.selectedToolId) loadRuntimeLog(app.selectedToolId);
    } else if (logEl && app.drawerLogCache) {
      logEl.textContent = app.drawerLogCache;
      app.drawerLogCache = '';
    }
  }

  function setProgress(percent, phase) {
    var panel = $('drawer-progress');
    if (panel) panel.style.display = 'flex';
    var fill = $('drawer-progress-fill');
    if (fill) fill.style.transform = 'scaleX(' + Math.max(0, Math.min(100, Number(percent) || 0)) / 100 + ')';
    text('drawer-progress-pct', Math.round(Number(percent) || 0) + '%');
    if (phase) text('drawer-progress-phase', String(phase).toUpperCase());
  }

  function appendLog(line) {
    if (app.drawerLogMode !== 'sse') {
      app.drawerLogCache = (app.drawerLogCache || '') + line + '\n';
      return;
    }
    var log = $('drawer-log');
    if (!log || !line) return;
    log.classList.remove('is-empty');
    var atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 24;
    log.textContent += line + '\n';
    var lines = log.textContent.split('\n');
    if (lines.length > 700) log.textContent = lines.slice(lines.length - 700).join('\n');
    if (atBottom) log.scrollTop = log.scrollHeight;
  }

  function resetLog(title) {
    app.drawerLogCache = '--- ' + title + ' ---\n';
    if (app.drawerLogMode !== 'sse') return;
    var log = $('drawer-log');
    if (!log) return;
    log.classList.add('is-empty');
    log.textContent = app.drawerLogCache;
  }

  // ---------------------------------------------------------------------
  // Install SSE
  // ---------------------------------------------------------------------
  function closeInstallStream() {
    if (app.installSource) {
      app.installSource.close();
      app.installSource = null;
    }
  }

  function openInstallStream(toolId, after) {
    closeInstallStream();
    app.installingToolId = toolId;
    app.installDone = false;
    app.installRetries = 0;
    if (!after) app.installSeq = 0;
    var source = new EventSource('/_demiurgos/api/install/' + encodeURIComponent(toolId) + '/events?after=' + (after || 0));
    app.installSource = source;
    source.onmessage = function (event) {
      var payload;
      try { payload = JSON.parse(event.data); } catch (error) { return; }
      if (payload.seq) app.installSeq = payload.seq;
      if (payload.phase) text('drawer-progress-phase', String(payload.phase).toUpperCase());
      if (payload.percent !== undefined) setProgress(payload.percent, payload.phase);
      if (payload.message) appendLog('[' + String(payload.phase || 'info') + '] ' + payload.message);
      if (payload.log) appendLog(payload.log);
      if (payload.done) {
        app.installDone = true;
        closeInstallStream();
        if (payload.error) {
          toast('Build failed: ' + payload.error, 'error');
          appendLog('[error] ' + payload.error);
        } else {
          setProgress(100, 'done');
          appendLog('[done] Environment verified.');
          toast('Environment ready. Deploy when you are.', 'success');
        }
        fetchStateNow().then(function () {
          if (app.drawerOpen) renderDrawerDynamic();
        });
      }
    };
    source.onerror = function () {
      if (app.installDone) return;
      source.close();
      app.installSource = null;
      if (app.installRetries >= 5) {
        toast('Install stream lost. Open the drawer to retry.', 'error');
        return;
      }
      app.installRetries += 1;
      window.setTimeout(function () {
        if (!app.installDone) openInstallStream(toolId, app.installSeq);
      }, 1800 * app.installRetries);
    };
  }

  async function startInstall(toolId) {
    var logDetails = $('drawer-log-details');
    if (logDetails) logDetails.open = true;
    resetLog('Building ' + String(toolId));
    setProgress(2, 'Connecting');
    appendLog('[init] Requesting build plan...');
    try {
      var response = await fetch('/_demiurgos/api/tools/' + encodeURIComponent(toolId) + '/install', { method: 'POST' });
      var data = await response.json();
      if (!response.ok) throw new Error(data.detail || data.message || 'install request failed');
      appendLog('[job] ' + (data.job_id || 'started'));
      openInstallStream(toolId, 0);
      await fetchStateNow();
    } catch (error) {
      toast('Could not start build: ' + error.message, 'error');
      appendLog('[error] ' + error.message);
      setProgress(0, 'error');
    }
  }

  async function cancelInstall(toolId) {
    try {
      await fetch('/_demiurgos/api/install/' + encodeURIComponent(toolId) + '/cancel', { method: 'POST' });
      appendLog('[cancel] Cancellation requested.');
      toast('Cancellation requested.', 'success');
    } catch (error) {
      toast('Cancel failed: ' + error.message, 'error');
    }
  }

  // ---------------------------------------------------------------------
  // Activation / eviction / workstation
  // ---------------------------------------------------------------------
  async function activateTool(toolId) {
    var action = $('drawer-action');
    if (action) { action.disabled = true; action.textContent = 'Launching...'; }
    setProgress(8, 'Evicting previous slot');
    resetLog('Launching ' + String(toolId));
    appendLog('[slot] Evicting any current occupant...');
    try {
      var response = await fetch('/_demiurgos/api/slot/activate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tool_id: toolId })
      });
      var data = await response.json();
      if (!response.ok || data.ok === false) {
        var message = data.message || data.detail || 'activation failed';
        var logDetails = $('drawer-log-details');
        if (logDetails) logDetails.open = true;
        appendLog('[error] ' + message);
        if (data.log_tail) appendLog('\n' + data.log_tail);
        html('drawer-notice', '<div class="notice">' + escapeHtml((data.code || 'ERROR') + ' / ' + message) + '</div>');
        setProgress(0, 'error');
        toast('Slot activation failed: ' + message, 'error');
        if (action) { action.disabled = false; action.textContent = 'Retry launch'; }
        return;
      }
      setProgress(92, 'Health verified');
      appendLog('[slot] ' + (data.slot && data.slot.tool_name ? data.slot.tool_name : toolId) + ' is answering on :' + (data.slot && data.slot.port));
      await fetchStateNow();
      closeToolDrawer();
      openWorkstation();
    } catch (error) {
      var logDetailsErr = $('drawer-log-details');
      if (logDetailsErr) logDetailsErr.open = true;
      appendLog('[error] ' + error.message);
      setProgress(0, 'error');
      toast('Activation request failed: ' + error.message, 'error');
      if (action) { action.disabled = false; action.textContent = 'Retry launch'; }
    }
  }

  function positionWorkstation() {
    var view = $('workstation-view');
    var masthead = $('masthead');
    if (!view || !masthead) return;
    view.style.top = Math.max(0, masthead.getBoundingClientRect().bottom) + 'px';
  }

  function openWorkstation() {
    var slot = (app.state && app.state.slot) || {};
    if (slot.state !== 'RUNNING' || !slot.tool_id) {
      toast('No tool is bound to the slot.', 'error');
      return;
    }
    var view = $('workstation-view');
    var frame = $('tool-iframe');
    if (!view || !frame) return;
    app.workstationOpen = true;
    app.workstationGeneration = slot.generation;
    positionWorkstation();
    view.classList.add('is-visible');
    syncBodyLock();
    var backBtn = $('btn-back-catalog');
    if (backBtn) backBtn.classList.add('is-visible');
    var loading = $('workstation-loading');
    if (loading) loading.classList.add('is-visible');
    text('workstation-loading-label', 'Starting workspace');
    text('workstation-loading-title', (slot.tool_name || slot.tool_id) + ' ready');
    text('workstation-loading-port', 'Port :' + slot.port);
    frame.onload = function () {
      if (loading) loading.classList.remove('is-visible');
    };
    frame.src = '/app/?slot=' + encodeURIComponent(slot.tool_id) + '&gen=' + encodeURIComponent(slot.generation) + '&t=' + Date.now();
    if (window.location.hash !== '#/workstation') {
      history.replaceState(null, '', '#/workstation');
    }
  }

  function closeWorkstation() {
    var view = $('workstation-view');
    var frame = $('tool-iframe');
    if (!view) return;
    app.workstationOpen = false;
    view.classList.remove('is-visible');
    var backBtn = $('btn-back-catalog');
    if (backBtn) backBtn.classList.remove('is-visible');
    var loading = $('workstation-loading');
    if (loading) loading.classList.remove('is-visible');
    if (frame) {
      window.setTimeout(function () { frame.src = 'about:blank'; }, 220);
    }
    syncBodyLock();
    if (window.location.hash === '#/workstation') history.replaceState(null, '', '#/catalog');
  }

  function syncWorkstation(data) {
    if (!app.workstationOpen) return;
    var slot = data.slot || {};
    if (slot.state !== 'RUNNING') {
      closeWorkstation();
      return;
    }
    if (app.workstationGeneration !== slot.generation) {
      openWorkstation();
    }
  }

  async function evictSlot() {
    var confirmed = await confirmAction('Evict the active slot?', 'The whole process tree is terminated and the driver is asked to release VRAM. Unsaved in-flight work stops.');
    if (!confirmed) return;
    try {
      var response = await fetch('/_demiurgos/api/slot/evict', { method: 'POST' });
      var data = await response.json();
      if (!response.ok || data.ok === false) throw new Error(data.message || 'evict failed');
      closeWorkstation();
      await fetchStateNow();
      var vram = data.result && data.result.vram;
      toast(vram && vram.verified ? 'Slot released. VRAM at ' + Math.round(vram.freed_mb) + ' MB.' : 'Slot released. VRAM release unverified.', 'success');
    } catch (error) {
      toast('Evict failed: ' + error.message, 'error');
    }
  }

  // ---------------------------------------------------------------------
  // Diagnostics
  // ---------------------------------------------------------------------
  function diagCard(title, body, wide) {
    return '<div class="diag-card ' + (wide ? 'diag-card--wide' : '') + '">' +
      '<div class="diag-card__head"><span class="label">' + escapeHtml(title) + '</span></div>' +
      body +
      '</div>';
  }

  async function loadDiagnostics() {
    var body = $('diag-body');
    if (!body) return;
    body.innerHTML = '<div class="diag-card diag-card--wide"><span class="label label-dim">READING DIAGNOSTICS</span></div>';
    try {
      var response = await fetch('/_demiurgos/api/diagnostics', { cache: 'no-store' });
      if (!response.ok) throw new Error('diagnostics HTTP ' + response.status);
      var data = await response.json();
      app.diagnosticsRaw = data;
      var server = data.server || {};
      var gpu = data.gpu || {};
      var guard = data.gpu_guard || {};
      var slot = data.slot || {};
      var tunnel = data.tunnel || {};
      renderGpuGuardBar(guard);
      var serverPre = '<pre>' + escapeHtml(JSON.stringify({
        version: server.version,
        lite: server.lite,
        non_lite_status: server.non_lite_status,
        platform: server.platform,
        python: server.python,
        workspace: server.workspace,
        port: server.port,
        pid: server.pid,
        uptime_sec: server.uptime_sec
      }, null, 2)) + '</pre>';
      var gpuPre = '<pre>' + escapeHtml(JSON.stringify({ gpu: gpu, idle_guard: guard }, null, 2)) + '</pre>';
      var slotPre = '<pre>' + escapeHtml(JSON.stringify({ slot: slot, command: data.slot_process }, null, 2)) + '</pre>';
      var tunnelPre = '<pre>' + escapeHtml(JSON.stringify(tunnel, null, 2)) + '</pre>';
      var tunnelLog = '<pre>' + escapeHtml(data.tunnel_log || '--') + '</pre>';
      var tools = '<pre>' + escapeHtml(JSON.stringify(data.tools, null, 2)) + '</pre>';
      body.innerHTML = [
        diagCard('SERVER', serverPre),
        diagCard('GPU / NVIDIA-SMI', gpuPre),
        diagCard('SLOT / PROCESS', slotPre),
        diagCard('TUNNEL', tunnelPre),
        diagCard('TUNNEL LOG', tunnelLog, true),
        diagCard('TOOL PROBES', tools, true)
      ].join('');
      var restart = $('diag-tunnel-restart');
      if (restart) restart.disabled = tunnel.status === 'disabled';
    } catch (error) {
      body.innerHTML = '<div class="diag-card diag-card--wide"><div class="notice">' + escapeHtml(error.message) + '</div></div>';
    }
  }

  function renderGpuGuardBar(guard) {
    var statusEl = $('diag-guard-status');
    var toggleBtn = $('diag-guard-toggle');
    var workloadSel = $('diag-guard-workload');
    var state = guard.state || 'unknown';
    var paused = Boolean(guard.paused);
    if (statusEl) {
      var details = state + ' · evictions: ' + (guard.evictions_count || 0);
      if (guard.last_evict_ms) details += ' (' + guard.last_evict_ms + ' ms)';
      statusEl.textContent = details;
    }
    if (toggleBtn) {
      toggleBtn.textContent = paused ? 'Resume' : 'Pause';
      toggleBtn.dataset.paused = paused ? '1' : '0';
      toggleBtn.disabled = state === 'disabled';
    }
    if (workloadSel && guard.workload) {
      workloadSel.value = guard.workload;
      workloadSel.disabled = state === 'disabled';
    }
  }

  async function updateGpuGuard(payload) {
    try {
      var res = await fetch('/_demiurgos/api/gpu-slot/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      var guard = await res.json();
      renderGpuGuardBar(guard);
      toast('Idle GPU guard updated (' + (guard.state || 'ok') + ').', 'success');
    } catch (error) {
      toast('Could not update GPU guard: ' + error.message, 'error');
    }
  }

  function openDiagnostics() {
    var modal = $('diagnostics');
    if (!modal) return;
    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
    syncBodyLock();
    loadDiagnostics();
  }

  function closeDiagnostics() {
    var modal = $('diagnostics');
    if (!modal) return;
    modal.classList.remove('is-open');
    modal.setAttribute('aria-hidden', 'true');
    syncBodyLock();
  }

  async function restartTunnel() {
    try {
      var response = await fetch('/_demiurgos/api/tunnel/restart', { method: 'POST' });
      var data = await response.json();
      if (!response.ok || data.ok === false) throw new Error(data.message || 'restart failed');
      toast('Tunnel restart requested. Waiting for public health.', 'success');
      window.setTimeout(loadDiagnostics, 2500);
      await fetchStateNow();
    } catch (error) {
      toast('Tunnel restart failed: ' + error.message, 'error');
    }
  }

  function copyDiagnostics() {
    if (!app.diagnosticsRaw) return;
    var textValue = JSON.stringify(app.diagnosticsRaw, null, 2);
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(textValue).then(function () { toast('Diagnostics copied.', 'success'); }).catch(function () { toast('Clipboard unavailable.', 'error'); });
    } else {
      toast('Clipboard unavailable.', 'error');
    }
  }

  // ---------------------------------------------------------------------
  // FileSystem & Dedicated Tool Workfolders
  // ---------------------------------------------------------------------
  async function loadFileSystemTree(preferredFolder) {
    var listEl = $('fs-folder-list');
    var filesEl = $('fs-file-list');
    try {
      var response = await fetch('/_demiurgos/api/fs/tree', { cache: 'no-store' });
      if (!response.ok) throw new Error('Tree HTTP ' + response.status);
      var data = await response.json();
      app.fsData = data;

      text('fs-base-path', data.base || '~/tmp/Workfolder');
      text('fs-total-summary', (data.total_files || 0) + ' FILES · ' + (data.total_size_formatted || '0 B'));

      if (preferredFolder) {
        app.fsActiveFolder = preferredFolder;
      } else if (!app.fsActiveFolder || !data.folders.some(function (f) { return f.name === app.fsActiveFolder; })) {
        app.fsActiveFolder = (data.folders[0] && data.folders[0].name) || 'shared';
      }

      renderFileSystemFolders();
      renderFileSystemActiveFolder();
    } catch (err) {
      if (listEl) listEl.innerHTML = '<div class="notice">Failed to load workfolders: ' + escapeHtml(err.message) + '</div>';
      if (filesEl) filesEl.innerHTML = '<div class="fs-empty-state"><span class="label label-dim">Error reading workfolder.</span></div>';
    }
  }

  function renderFileSystemFolders() {
    var listEl = $('fs-folder-list');
    if (!listEl || !app.fsData || !app.fsData.folders) return;

    var htmlParts = app.fsData.folders.map(function (folder) {
      var isActive = folder.name === app.fsActiveFolder;
      var activeClass = isActive ? ' is-active' : '';
      var toolBadge = folder.name === 'shared' ? 'SHARED' : 'TOOL';
      return (
        '<button class="fs-folder-btn' + activeClass + '" type="button" data-folder="' + escapeHtml(folder.name) + '">' +
          '<div class="fs-folder-btn__main">' +
            '<span class="fs-folder-btn__title">' + escapeHtml(folder.name) + '</span>' +
            '<span class="fs-folder-btn__meta">' + escapeHtml(toolBadge) + ' · ' + escapeHtml(folder.total_size_formatted) + '</span>' +
          '</div>' +
          '<span class="fs-folder-btn__badge">' + (folder.file_count || 0) + '</span>' +
        '</button>'
      );
    });

    listEl.innerHTML = htmlParts.join('');

    var buttons = listEl.querySelectorAll('.fs-folder-btn');
    Array.prototype.forEach.call(buttons, function (btn) {
      btn.addEventListener('click', function () {
        var target = btn.getAttribute('data-folder');
        if (target && target !== app.fsActiveFolder) {
          app.fsActiveFolder = target;
          renderFileSystemFolders();
          renderFileSystemActiveFolder();
        }
      });
    });
  }

  function closeFilePreview() {
    var box = $('fs-preview');
    var body = $('fs-preview-body');
    if (box) box.hidden = true;
    if (body) body.innerHTML = '';
  }

  async function openFilePreview(filePath, fileName, ext) {
    var box = $('fs-preview');
    var body = $('fs-preview-body');
    if (!box || !body) return;
    text('fs-preview-name', fileName);
    box.hidden = false;
    var url = '/_demiurgos/api/fs/download?path=' + encodeURIComponent(filePath) + '&inline=true';
    var e = String(ext || '').toLowerCase();
    if (/^\.(png|jpe?g|webp|gif|svg)$/.test(e)) {
      body.innerHTML = '<img src="' + escapeHtml(url) + '" alt="' + escapeHtml(fileName) + '">';
    } else if (/^\.(mp3|wav|ogg|m4a|flac)$/.test(e)) {
      body.innerHTML = '<audio controls src="' + escapeHtml(url) + '"></audio>';
    } else if (/^\.(mp4|webm|mov)$/.test(e)) {
      body.innerHTML = '<video controls src="' + escapeHtml(url) + '"></video>';
    } else {
      body.innerHTML = '<pre>Loading preview...</pre>';
      try {
        var res = await fetch(url, { cache: 'no-store' });
        var txt = await res.text();
        var truncated = txt.length > 40000 ? txt.slice(0, 40000) + '\n\n... (preview truncated; download full file)' : txt;
        body.innerHTML = '<pre>' + escapeHtml(truncated) + '</pre>';
      } catch (err) {
        body.innerHTML = '<pre>Could not load preview: ' + escapeHtml(err.message) + '</pre>';
      }
    }
  }

  function renderFileSystemActiveFolder() {
    if (!app.fsData || !app.fsData.folders) return;

    var folder = app.fsData.folders.find(function (f) { return f.name === app.fsActiveFolder; });
    if (!folder) {
      folder = app.fsData.folders[0] || { name: 'shared', files: [], file_count: 0, total_size_formatted: '0 B' };
      app.fsActiveFolder = folder.name;
    }

    text('fs-active-folder-name', folder.name);
    text('fs-active-folder-count', (folder.file_count || 0) + ' FILES');
    text('fs-active-folder-size', folder.total_size_formatted || '0 B');
    text('fs-upload-target-label', 'TARGET: /' + folder.name + '/');

    var filesEl = $('fs-file-list');
    if (!filesEl) return;

    var allFiles = folder.files || [];
    var query = (app.fsSearch || '').trim().toLowerCase();
    var visibleFiles = query
      ? allFiles.filter(function (f) {
          return (f.name || '').toLowerCase().indexOf(query) !== -1 || (f.path || '').toLowerCase().indexOf(query) !== -1;
        })
      : allFiles;

    if (!visibleFiles.length) {
      var emptyMsg = query
        ? 'No files matching "' + escapeHtml(app.fsSearch) + '" in /' + escapeHtml(folder.name) + '/.'
        : 'No files in /' + escapeHtml(folder.name) + '/. Drop files above or click to upload.';
      filesEl.innerHTML = '<div class="fs-empty-state"><span class="label label-dim">' + emptyMsg + '</span></div>';
      return;
    }

    var prefix = folder.name + '/';
    var rows = visibleFiles.map(function (file) {
      var ext = (file.extension || '').replace('.', '') || 'bin';
      var timeStr = file.modified_iso ? file.modified_iso.replace('T', ' ').slice(0, 19) + ' UTC' : '--';
      var displayName = file.path && file.path.indexOf(prefix) === 0 ? file.path.slice(prefix.length) : file.name;
      var previewable = /\.(png|jpe?g|webp|gif|svg|txt|md|srt|json|log|csv|py|mp3|wav|ogg|m4a|mp4|webm)$/i.test(file.name || '');
      return (
        '<div class="fs-file-row">' +
          '<div class="fs-file-name">' +
            '<span class="fs-file-glyph">' + escapeHtml(ext) + '</span>' +
            '<span title="' + escapeHtml(file.path || file.name) + '">' + escapeHtml(displayName) + '</span>' +
          '</div>' +
          '<div class="fs-file-size">' + escapeHtml(file.size_formatted) + '</div>' +
          '<div class="fs-file-time">' + escapeHtml(timeStr) + '</div>' +
          '<div class="fs-file-actions">' +
            (previewable ? '<button class="btn btn--ghost btn--micro fs-file-preview-btn" type="button" data-path="' + escapeHtml(file.path) + '" data-name="' + escapeHtml(file.name) + '" data-ext="' + escapeHtml(file.extension || '') + '" title="Preview inline">VIEW</button>' : '') +
            '<button class="btn btn--ghost btn--micro fs-file-copy-btn" type="button" data-path="' + escapeHtml(file.path) + '" title="Copy relative path">PATH</button>' +
            '<a class="btn btn--ghost btn--micro" href="/_demiurgos/api/fs/download?path=' + encodeURIComponent(file.path) + '" download="' + escapeHtml(file.name) + '" title="Download file">GET</a>' +
            '<button class="btn btn--ghost btn--micro btn--danger-text fs-file-del-btn" type="button" data-path="' + escapeHtml(file.path) + '" data-name="' + escapeHtml(file.name) + '" title="Delete file">DEL</button>' +
          '</div>' +
        '</div>'
      );
    });

    filesEl.innerHTML = rows.join('');

    Array.prototype.forEach.call(filesEl.querySelectorAll('.fs-file-preview-btn'), function (btn) {
      btn.addEventListener('click', function () {
        openFilePreview(btn.getAttribute('data-path'), btn.getAttribute('data-name'), btn.getAttribute('data-ext'));
      });
    });

    Array.prototype.forEach.call(filesEl.querySelectorAll('.fs-file-copy-btn'), function (btn) {
      btn.addEventListener('click', function () {
        copyText(btn.getAttribute('data-path'), 'Copied relative workfolder path.');
      });
    });

    var delButtons = filesEl.querySelectorAll('.fs-file-del-btn');
    Array.prototype.forEach.call(delButtons, function (btn) {
      btn.addEventListener('click', async function () {
        var filePath = btn.getAttribute('data-path');
        var fileName = btn.getAttribute('data-name');
        var ok = await confirmAction('DELETE FILE', 'Permanently delete "' + fileName + '" from /' + app.fsActiveFolder + '/?');
        if (!ok) return;

        try {
          var response = await fetch('/_demiurgos/api/fs/delete?path=' + encodeURIComponent(filePath), { method: 'DELETE' });
          var data = await response.json();
          if (!response.ok || !data.ok) throw new Error(data.detail || data.error || 'Delete failed');
          toast('Deleted ' + fileName, 'success');
          closeFilePreview();
          loadFileSystemTree();
        } catch (err) {
          toast('Delete failed: ' + err.message, 'error');
        }
      });
    });
  }

  function setFsUploadProgress(percent, labelText) {
    var progressFill = $('fs-upload-fill');
    var progressPct = $('fs-upload-pct');
    var progressPhase = $('fs-upload-phase');
    var clamped = Math.max(0, Math.min(100, Number(percent) || 0));
    if (progressFill) progressFill.style.transform = 'scaleX(' + (clamped / 100) + ')';
    if (progressPct) progressPct.textContent = Math.round(clamped) + '%';
    if (progressPhase && labelText) progressPhase.textContent = labelText;
  }

  async function uploadFiles(files, targetFolder) {
    if (!files || files.length === 0) return;
    targetFolder = targetFolder || app.fsActiveFolder || 'shared';

    var progressPanel = $('fs-upload-progress');
    if (progressPanel) {
      progressPanel.style.display = 'flex';
      setFsUploadProgress(2, 'UPLOADING ' + files.length + ' FILE(S)...');
    }

    var formData = new FormData();
    formData.append('folder', targetFolder);
    for (var i = 0; i < files.length; i++) {
      formData.append('files', files[i], files[i].name);
    }

    try {
      var data = await new Promise(function (resolve, reject) {
        var xhr = new XMLHttpRequest();
        xhr.open('POST', '/_demiurgos/api/fs/upload');
        xhr.upload.onprogress = function (event) {
          if (event.lengthComputable && event.total > 0) {
            var pct = Math.min(96, (event.loaded / event.total) * 96);
            setFsUploadProgress(pct, 'UPLOADING ' + files.length + ' FILE(S)...');
          }
        };
        xhr.onload = function () {
          var parsed = {};
          try { parsed = JSON.parse(xhr.responseText || '{}'); } catch (e) {}
          if (xhr.status >= 200 && xhr.status < 300 && parsed.ok) resolve(parsed);
          else reject(new Error(parsed.detail || parsed.error || ('Upload HTTP ' + xhr.status)));
        };
        xhr.onerror = function () { reject(new Error('Network error during upload')); };
        xhr.send(formData);
      });

      setFsUploadProgress(100, 'COMPLETE');
      var count = (data.uploaded && data.uploaded.length) || files.length;
      toast('Uploaded ' + count + ' file(s) into /' + targetFolder + '/', 'success');
      await loadFileSystemTree(targetFolder);
    } catch (err) {
      toast('Upload failed: ' + err.message, 'error');
    } finally {
      window.setTimeout(function () {
        if (progressPanel) progressPanel.style.display = 'none';
        setFsUploadProgress(0, 'UPLOADING...');
      }, 1200);
    }
  }

  function openFileSystem(preferredFolder) {
    var modal = $('filesystem');
    if (!modal) return;
    closeFilePreview();
    modal.classList.add('is-open');
    modal.setAttribute('aria-hidden', 'false');
    app.fsOpen = true;
    syncBodyLock();
    loadFileSystemTree(preferredFolder);
  }

  function closeFileSystem() {
    var modal = $('filesystem');
    if (!modal) return;
    closeFilePreview();
    modal.classList.remove('is-open');
    modal.setAttribute('aria-hidden', 'true');
    app.fsOpen = false;
    syncBodyLock();
  }

  // ---------------------------------------------------------------------
  // Confirm / toast
  // ---------------------------------------------------------------------
  function confirmAction(title, message) {
    return new Promise(function (resolve) {
      var modal = $('confirm');
      if (!modal) { resolve(false); return; }
      app.confirmResolve = resolve;
      text('confirm-title', title);
      text('confirm-message', message);
      modal.classList.add('is-open');
      modal.setAttribute('aria-hidden', 'false');
      document.body.classList.add('is-locked');
    });
  }

  function resolveConfirm(value) {
    var modal = $('confirm');
    if (modal) {
      modal.classList.remove('is-open');
      modal.setAttribute('aria-hidden', 'true');
    }
    syncBodyLock();
    if (app.confirmResolve) {
      var resolve = app.confirmResolve;
      app.confirmResolve = null;
      resolve(Boolean(value));
    }
  }

  var toastTimer = null;
  function toast(message, kind) {
    var element = $('toast');
    if (!element) return;
    element.textContent = message;
    element.className = 'toast is-visible ' + (kind ? 'is-' + kind : '');
    if (toastTimer) window.clearTimeout(toastTimer);
    toastTimer = window.setTimeout(function () {
      element.className = 'toast';
    }, 4800);
  }

  // ---------------------------------------------------------------------
  // Events
  // ---------------------------------------------------------------------
  function bindEvents() {
    on('drawer-close', 'click', closeToolDrawer);
    on('drawer-backdrop', 'click', function (event) {
      if (event.target === $('drawer-backdrop')) closeToolDrawer();
    });
    on('drawer-action', 'click', function () {
      var tool = currentTool();
      if (!tool) return;
      if (tool.status === 'ACTIVE') {
        openWorkstation();
      } else if (tool.status === 'READY' || (tool.install && tool.install.ready)) {
        activateTool(tool.id);
      } else if (tool.status === 'INSTALLING') {
        return;
      } else {
        startInstall(tool.id);
      }
    });
    on('drawer-secondary', 'click', function () {
      if (app.installingToolId) cancelInstall(app.installingToolId);
    });
    on('drawer-evict', 'click', evictSlot);
    on('drawer-workfolder', 'click', function () {
      var id = app.selectedToolId || 'shared';
      closeToolDrawer();
      openFileSystem(id);
    });
    on('drawer-log-tab-sse', 'click', function () { setDrawerLogMode('sse'); });
    on('drawer-log-tab-runtime', 'click', function () { setDrawerLogMode('runtime'); });
    on('drawer-log-refresh', 'click', function () {
      if (app.selectedToolId) loadRuntimeLog(app.selectedToolId);
    });
    on('drawer-diagnostics', 'click', openDiagnostics);

    on('btn-theme-toggle', 'click', function () {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark');
    });
    on('nav-system', 'click', openDiagnostics);
    on('hero-copy-tunnel', 'click', function () { copyText(app.tunnelUrl, 'Tunnel URL copied.'); });
    on('btn-back-catalog', 'click', function () {
      closeWorkstation();
      var catalog = document.getElementById('catalog');
      if (catalog) catalog.scrollIntoView({ behavior: 'smooth' });
    });
    on('nav-fs', 'click', function () { openFileSystem(); });
    on('fs-close', 'click', closeFileSystem);
    on('fs-refresh', 'click', function () { loadFileSystemTree(); });
    on('fs-preview-close', 'click', closeFilePreview);
    var fsSearch = $('fs-search');
    if (fsSearch) {
      fsSearch.addEventListener('input', function () {
        app.fsSearch = fsSearch.value || '';
        renderFileSystemActiveFolder();
      });
    }
    on('filesystem', 'click', function (event) {
      if (event.target === $('filesystem')) closeFileSystem();
    });

    var dropzone = $('fs-dropzone');
    var fileInput = $('fs-file-input');

    if (dropzone && fileInput) {
      dropzone.addEventListener('click', function () {
        fileInput.click();
      });
      fileInput.addEventListener('change', function () {
        if (fileInput.files && fileInput.files.length > 0) {
          uploadFiles(fileInput.files, app.fsActiveFolder);
          fileInput.value = '';
        }
      });
      ['dragenter', 'dragover'].forEach(function (eventName) {
        dropzone.addEventListener(eventName, function (e) {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.add('is-dragover');
        });
      });
      ['dragleave', 'dragend'].forEach(function (eventName) {
        dropzone.addEventListener(eventName, function (e) {
          e.preventDefault();
          e.stopPropagation();
          dropzone.classList.remove('is-dragover');
        });
      });
      dropzone.addEventListener('drop', function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove('is-dragover');
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
          uploadFiles(e.dataTransfer.files, app.fsActiveFolder);
        }
      });
    }
    on('tunnel-chip', 'click', openDiagnostics);
    on('slot-chip', 'click', function () {
      var slot = (app.state && app.state.slot) || {};
      if (slot.state === 'RUNNING') openWorkstation();
      else {
        var catalog = document.getElementById('catalog');
        if (catalog) catalog.scrollIntoView({ behavior: 'smooth' });
      }
    });
    on('btn-evict', 'click', evictSlot);
    on('specimen-open', 'click', openWorkstation);
    on('specimen-evict', 'click', evictSlot);

    on('diagnostics-close', 'click', closeDiagnostics);
    on('diagnostics', 'click', function (event) {
      if (event.target === $('diagnostics')) closeDiagnostics();
    });
    on('diag-refresh', 'click', loadDiagnostics);
    on('diag-copy', 'click', copyDiagnostics);
    on('diag-tunnel-restart', 'click', restartTunnel);
    on('diag-evict', 'click', evictSlot);
    on('diag-guard-toggle', 'click', function () {
      var btn = $('diag-guard-toggle');
      var currentlyPaused = btn && btn.dataset.paused === '1';
      updateGpuGuard({ paused: !currentlyPaused });
    });
    on('diag-guard-workload', 'change', function () {
      var sel = $('diag-guard-workload');
      if (sel && sel.value) updateGpuGuard({ workload: sel.value });
    });

    on('confirm-ok', 'click', function () { resolveConfirm(true); });
    on('confirm-cancel', 'click', function () { resolveConfirm(false); });
    on('confirm-close', 'click', function () { resolveConfirm(false); });
    on('confirm', 'click', function (event) { if (event.target === $('confirm')) resolveConfirm(false); });

    document.addEventListener('keydown', function (event) {
      if (event.key !== 'Escape') return;
      if ($('confirm') && $('confirm').classList.contains('is-open')) { resolveConfirm(false); return; }
      if ($('diagnostics') && $('diagnostics').classList.contains('is-open')) { closeDiagnostics(); return; }
      if ($('filesystem') && $('filesystem').classList.contains('is-open')) { closeFileSystem(); return; }
      if ($('plate-viewer') && $('plate-viewer').classList.contains('is-open')) return;
      if (app.drawerOpen) { closeToolDrawer(); return; }
      if (app.workstationOpen) { closeWorkstation(); }
    });

    window.addEventListener('resize', positionWorkstation);
    window.addEventListener('scroll', positionWorkstation, { passive: true });
    window.addEventListener('hashchange', function () {
      if (window.location.hash === '#/workstation') openWorkstation();
      else if (window.location.hash === '#/filesystem' || window.location.hash === '#filesystem') openFileSystem();
      else {
        if (app.workstationOpen) closeWorkstation();
        if (app.fsOpen) closeFileSystem();
      }
    });
    window.addEventListener('beforeunload', closeInstallStream);
    document.addEventListener('visibilitychange', function () {
      if (!document.hidden) fetchStateNow();
    });

    var mastheadLinks = document.querySelectorAll('.masthead__link[href^="#"], .masthead__brand');
    Array.prototype.forEach.call(mastheadLinks, function (link) {
      link.addEventListener('click', function () {
        if (app.workstationOpen) closeWorkstation();
      });
    });

    window.addEventListener('message', function (event) {
      if (!event.data || event.data.type !== 'demiurgos:navigate') return;
      if (event.data.view === 'catalog') {
        closeWorkstation();
        var catalog = document.getElementById('catalog');
        if (catalog) catalog.scrollIntoView({ behavior: 'smooth' });
      }
    });

    window.returnToCatalog = function () {
      closeWorkstation();
      var catalog = document.getElementById('catalog');
      if (catalog) catalog.scrollIntoView({ behavior: 'smooth' });
    };
    window.showCatalogView = window.returnToCatalog;
    window.openWorkstationFrame = openWorkstation;
    window.goToActiveWorkstation = openWorkstation;
    window.evictActiveSlot = evictSlot;
    window.openFileSystemView = openFileSystem;
    window.closeFileSystemView = closeFileSystem;
    window.loadFileSystemTree = loadFileSystemTree;
  }

  // ---------------------------------------------------------------------
  // Boot
  // ---------------------------------------------------------------------
  function init() {
    initTheme();
    bindEvents();
    fetchState().then(function () {
      schedulePoll();
      if (window.location.hash === '#/workstation') {
        var slot = (app.state && app.state.slot) || {};
        if (slot.state === 'RUNNING') openWorkstation();
      } else if (window.location.hash === '#/filesystem' || window.location.hash === '#filesystem') {
        openFileSystem();
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
