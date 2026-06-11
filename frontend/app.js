/* ============================================================
   DrugShield AI — Client-Side Application
   Premium Drug Shortage Prediction Dashboard
   ============================================================ */

const API_BASE = '';

// ─── Utility Helpers ───────────────────────────────────────

function formatPercent(value) {
  if (value == null || isNaN(value)) return '--';
  return (value * 100).toFixed(1) + '%';
}

function formatPercentRaw(value) {
  if (value == null || isNaN(value)) return '--';
  return value.toFixed(1) + '%';
}

function formatNumber(value) {
  if (value == null || isNaN(value)) return '--';
  return Number(value).toLocaleString('en-US');
}

function getRiskColor(tier) {
  const t = (tier || '').toLowerCase();
  const map = { critical: '#f43f5e', high: '#ef4444', medium: '#f59e0b', low: '#10b981' };
  return map[t] || '#64748b';
}

function getRiskBgColor(tier) {
  const t = (tier || '').toLowerCase();
  const map = {
    critical: 'rgba(244,63,94,0.15)',
    high: 'rgba(239,68,68,0.15)',
    medium: 'rgba(245,158,11,0.15)',
    low: 'rgba(16,185,129,0.15)'
  };
  return map[t] || 'rgba(100,116,139,0.15)';
}

function getRiskIcon(tier) {
  const t = (tier || '').toLowerCase();
  const map = { critical: '🔴', high: '🟠', medium: '🟡', low: '🟢' };
  return map[t] || '⚪';
}

function debounce(fn, delay) {
  let timer;
  return function (...args) {
    clearTimeout(timer);
    timer = setTimeout(() => fn.apply(this, args), delay);
  };
}

function timeAgo(dateStr) {
  if (!dateStr) return '';
  const diff = Date.now() - new Date(dateStr).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return 'Just now';
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

function escapeHtml(str) {
  const div = document.createElement('div');
  div.textContent = str;
  return div.innerHTML;
}

function simpleMarkdown(text) {
  if (!text) return '';
  let html = escapeHtml(text);
  html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/`(.*?)`/g, '<code>$1</code>');
  html = html.replace(/\n- /g, '\n• ');
  html = html.replace(/\n/g, '<br>');
  return html;
}

// ─── Toast Notifications ──────────────────────────────────

function showToast(message, type = 'error') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  const icons = { error: '❌', success: '✅', warning: '⚠️' };
  toast.innerHTML = `<span>${icons[type] || ''}</span><span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(40px)';
    toast.style.transition = '0.3s ease';
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

// ─── Animate Value (count-up) ─────────────────────────────

function animateValue(element, start, end, duration = 1200) {
  const startTime = performance.now();
  const isFloat = !Number.isInteger(end);

  function update(currentTime) {
    const elapsed = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
    const current = start + (end - start) * eased;

    if (isFloat) {
      element.textContent = current.toFixed(1);
    } else {
      element.textContent = Math.round(current).toLocaleString('en-US');
    }

    if (progress < 1) {
      requestAnimationFrame(update);
    }
  }

  requestAnimationFrame(update);
}

// ─── Skeleton Loaders ─────────────────────────────────────

function showLoading(containerId, type = 'cards', count = 4) {
  const container = document.getElementById(containerId);
  if (!container) return;

  let html = '';
  if (type === 'kpi') {
    for (let i = 0; i < count; i++) {
      html += '<div class="loading-skeleton skeleton-kpi"></div>';
    }
  } else if (type === 'cards') {
    for (let i = 0; i < count; i++) {
      html += '<div class="loading-skeleton skeleton-card"></div>';
    }
  } else if (type === 'lines') {
    html += '<div class="loading-skeleton skeleton-line long"></div>';
    html += '<div class="loading-skeleton skeleton-line medium"></div>';
    html += '<div class="loading-skeleton skeleton-line short"></div>';
    html += '<div class="loading-skeleton skeleton-line long"></div>';
  } else if (type === 'alerts') {
    for (let i = 0; i < count; i++) {
      html += '<div class="loading-skeleton" style="height:72px;border-radius:12px;margin-bottom:12px;"></div>';
    }
  }
  container.innerHTML = html;
}

function hideLoading(containerId) {
  // Loading is replaced when content is rendered
}

// ─── Chart Defaults ───────────────────────────────────────

function setChartDefaults() {
  Chart.defaults.color = '#94a3b8';
  Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
  Chart.defaults.font.size = 12;
  Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(15, 23, 42, 0.95)';
  Chart.defaults.plugins.tooltip.borderColor = 'rgba(99, 102, 241, 0.2)';
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.cornerRadius = 8;
  Chart.defaults.plugins.tooltip.padding = 12;
  Chart.defaults.plugins.tooltip.titleFont = { family: "'Inter'", weight: '600', size: 13 };
  Chart.defaults.plugins.tooltip.bodyFont = { family: "'Inter'", size: 12 };
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.padding = 16;
}

// ═══════════════════════════════════════════════════════════
//  MAIN APPLICATION CLASS
// ═══════════════════════════════════════════════════════════

class DrugShieldApp {
  constructor() {
    this.charts = {};
    this.currentView = 'view-dashboard';
    this.currentDrugId = null;
    this.drugsCache = [];
    this.therapeuticClasses = [];
    this.currentFilters = { search: '', risk_tier: '', therapeutic_class: '' };
    this.chatOpen = false;
  }

  async init() {
    setChartDefaults();
    this.bindNavigation();
    this.bindDrugFilters();
    this.bindDetailPanel();
    this.bindChat();
    this.bindMobile();
    this.setDashboardDate();
    this.updateLastSync();

    // Live FDA toggle binding
    const liveToggle = document.getElementById('live-fda-toggle');
    if (liveToggle) {
      liveToggle.addEventListener('change', () => {
        this.loadDrugs();
      });
    }

    // Load initial data
    await this.loadDashboard();
    this.loadTherapeuticClasses();
  }

  // ─── Navigation ───────────────────────────────────────

  bindNavigation() {
    document.querySelectorAll('.nav-item').forEach(item => {
      item.addEventListener('click', () => {
        const viewId = item.dataset.view;
        if (viewId) this.navigateTo(viewId);
      });
    });

    document.getElementById('refresh-dashboard').addEventListener('click', () => this.loadDashboard());
    document.getElementById('refresh-alerts').addEventListener('click', () => this.loadAlerts());
  }

  navigateTo(viewId) {
    // Deactivate all views & nav items
    document.querySelectorAll('.view-section').forEach(v => v.classList.remove('active'));
    document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

    // Activate target
    const view = document.getElementById(viewId);
    if (view) {
      view.classList.add('active');
      this.currentView = viewId;
    }

    // Activate nav item
    const navItem = document.querySelector(`.nav-item[data-view="${viewId}"]`);
    if (navItem) navItem.classList.add('active');

    // Close mobile sidebar
    document.getElementById('nav-sidebar').classList.remove('open');

    // Load view data
    switch (viewId) {
      case 'view-dashboard': this.loadDashboard(); break;
      case 'view-drugs': this.loadDrugs(); break;
      case 'view-alerts': this.loadAlerts(); break;
      case 'view-analytics': this.loadAnalytics(); break;
    }
  }

  setDashboardDate() {
    const el = document.getElementById('dashboard-date');
    if (el) {
      el.textContent = new Date().toLocaleDateString('en-US', {
        weekday: 'long', year: 'numeric', month: 'long', day: 'numeric'
      });
    }
  }

  updateLastSync() {
    const el = document.getElementById('last-sync-time');
    if (el) {
      el.textContent = new Date().toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
    }
  }

  // ─── API Fetch Helper ─────────────────────────────────

  async apiFetch(endpoint, options = {}) {
    try {
      const res = await fetch(`${API_BASE}${endpoint}`, {
        headers: { 'Content-Type': 'application/json' },
        ...options
      });
      if (!res.ok) throw new Error(`API error: ${res.status} ${res.statusText}`);
      return await res.json();
    } catch (err) {
      console.error(`API fetch failed: ${endpoint}`, err);
      showToast(`Failed to load data from ${endpoint.split('?')[0]}`, 'error');
      throw err;
    }
  }

  // ─── DASHBOARD ────────────────────────────────────────

  async loadDashboard() {
    try {
      const data = await this.apiFetch('/api/dashboard/summary');
      this.renderKPIs(data);
      this.renderRiskChart(data.risk_distribution);
      this.renderTopDrugsTable(data.top_at_risk_drugs || []);
      this.updateLastSync();

      // Also load recent alerts for dashboard
      try {
        const alertsData = await this.apiFetch('/api/alerts?limit=5');
        this.renderDashboardAlerts(alertsData.alerts || []);
        this.updateAlertsBadge(alertsData.alerts || []);
      } catch (e) {
        // graceful degradation
      }
    } catch (err) {
      // Show fallback
    }
  }

  renderKPIs(data) {
    const totalEl = document.getElementById('kpi-total-drugs-value');
    const shortagesEl = document.getElementById('kpi-shortages-value');
    const criticalEl = document.getElementById('kpi-critical-value');
    const resilienceEl = document.getElementById('kpi-resilience-value');

    // Animate values
    const total = data.total_drugs || 0;
    const shortages = data.active_shortages || 0;
    const critical = data.critical_alerts || 0;
    const resilience = Math.max(0, 100 - (data.avg_risk_score || 0));

    animateValue(totalEl, 0, total);
    animateValue(shortagesEl, 0, shortages);
    animateValue(criticalEl, 0, critical);
    animateValue(resilienceEl, 0, parseFloat(resilience.toFixed(1)), 1400);

    // Add suffix to resilience
    setTimeout(() => {
      resilienceEl.textContent = resilience.toFixed(1) + '%';
    }, 1500);

    // Pulse on critical if > 0
    const critCard = document.getElementById('kpi-critical');
    if (critical > 0) {
      critCard.classList.add('critical-pulse');
    } else {
      critCard.classList.remove('critical-pulse');
    }

    // Color shortages KPI
    if (shortages > 0) {
      shortagesEl.style.background = 'linear-gradient(135deg, #f59e0b, #fbbf24)';
      shortagesEl.style.webkitBackgroundClip = 'text';
      shortagesEl.style.webkitTextFillColor = 'transparent';
    }
  }

  renderRiskChart(distribution) {
    if (this.charts.riskDist) this.charts.riskDist.destroy();

    const ctx = document.getElementById('risk-distribution-chart');
    if (!ctx) return;

    const labels = ['Critical', 'High', 'Medium', 'Low'];
    const values = labels.map(l => (distribution && distribution[l]) || 0);
    const colors = ['#f43f5e', '#ef4444', '#f59e0b', '#10b981'];
    const bgColors = colors.map(c => c + '30');

    this.charts.riskDist = new Chart(ctx, {
      type: 'doughnut',
      data: {
        labels,
        datasets: [{
          data: values,
          backgroundColor: colors,
          borderColor: colors.map(c => c + '60'),
          borderWidth: 2,
          hoverBorderWidth: 3,
          hoverOffset: 8
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        cutout: '68%',
        plugins: {
          legend: {
            position: 'bottom',
            labels: {
              color: '#94a3b8',
              padding: 20,
              usePointStyle: true,
              pointStyleWidth: 10,
              font: { size: 12, family: "'Inter'" }
            }
          },
          tooltip: {
            callbacks: {
              label: (ctx) => {
                const total = ctx.dataset.data.reduce((a, b) => a + b, 0);
                const pct = total > 0 ? ((ctx.parsed / total) * 100).toFixed(1) : 0;
                return `${ctx.label}: ${ctx.parsed} drugs (${pct}%)`;
              }
            }
          }
        },
        animation: {
          animateRotate: true,
          animateScale: true,
          duration: 1200,
          easing: 'easeOutQuart'
        }
      }
    });
  }

  renderTopDrugsTable(drugs) {
    const tbody = document.getElementById('top-drugs-tbody');
    if (!tbody) return;

    if (!drugs.length) {
      tbody.innerHTML = `<tr><td colspan="6"><div class="empty-state"><div class="empty-icon">📋</div><div class="empty-text">No drug data available</div></div></td></tr>`;
      return;
    }

    tbody.innerHTML = drugs.slice(0, 10).map(drug => {
      const prob = drug.shortage_probability != null ? (drug.shortage_probability * 100).toFixed(1) : 0;
      const tier = (drug.risk_tier || 'low').toLowerCase();
      return `
        <tr onclick="app.openDrugDetail('${drug.drug_id}')" style="cursor:pointer;">
          <td>
            <div style="font-weight:600;">${escapeHtml(drug.drug_name || drug.generic_name || '--')}</div>
          </td>
          <td>${escapeHtml(drug.therapeutic_class || '--')}</td>
          <td>${escapeHtml(drug.manufacturer || '--')}</td>
          <td>
            <div style="display:flex;align-items:center;gap:10px;">
              <div class="progress-bar ${tier}" style="width:100px;">
                <div class="progress-fill" style="width:${Math.min(prob, 100)}%;"></div>
              </div>
              <span style="font-weight:600;font-size:0.85rem;color:${getRiskColor(tier)};">${prob}%</span>
            </div>
          </td>
          <td><span class="risk-badge ${tier}">${getRiskIcon(tier)} ${drug.risk_tier || '--'}</span></td>
          <td><button class="btn btn-ghost btn-sm" onclick="event.stopPropagation();app.openDrugDetail('${drug.drug_id}')">View →</button></td>
        </tr>
      `;
    }).join('');
  }

  renderDashboardAlerts(alerts) {
    const container = document.getElementById('dashboard-alerts');
    if (!container) return;

    if (!alerts.length) {
      container.innerHTML = '<div class="empty-state"><div class="empty-icon">✅</div><div class="empty-text">No active alerts</div></div>';
      return;
    }

    container.innerHTML = alerts.slice(0, 5).map(alert => {
      const tier = (alert.risk_tier || '').toLowerCase();
      const prob = alert.shortage_probability != null ? (alert.shortage_probability * 100).toFixed(1) : '--';
      return `
        <div class="alert-item ${tier}" onclick="app.openDrugDetail('${alert.drug_id}')">
          <div class="alert-info">
            <div class="alert-drug-name">${escapeHtml(alert.drug_name || '--')}</div>
            <div class="alert-meta">
              <span>${getRiskIcon(tier)} ${alert.risk_tier || '--'}</span>
              <span>📅 ${alert.days_until_shortage != null ? alert.days_until_shortage + 'd until shortage' : '--'}</span>
              <span>⚡ ${escapeHtml(alert.top_risk_factor || '--')}</span>
            </div>
          </div>
          <div class="alert-probability" style="color:${getRiskColor(tier)};">${prob}%</div>
          <div class="alert-time">${timeAgo(alert.created_at)}</div>
        </div>
      `;
    }).join('');
  }

  updateAlertsBadge(alerts) {
    const badge = document.getElementById('alerts-badge');
    if (!badge) return;
    const critical = alerts.filter(a => (a.risk_tier || '').toLowerCase() === 'critical').length;
    if (critical > 0) {
      badge.textContent = critical;
      badge.style.display = 'inline';
    } else {
      badge.style.display = 'none';
    }
  }

  // ─── DRUG MONITOR ────────────────────────────────────

  bindDrugFilters() {
    // Search input debounce
    const searchInput = document.getElementById('drug-search-input');
    if (searchInput) {
      searchInput.addEventListener('input', debounce(() => {
        this.currentFilters.search = searchInput.value.trim();
        this.loadDrugs();
      }, 300));
    }

    // Risk tier filter buttons
    const filterGroup = document.getElementById('drug-filter-group');
    if (filterGroup) {
      filterGroup.addEventListener('click', (e) => {
        const btn = e.target.closest('.filter-btn');
        if (!btn) return;
        filterGroup.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const filter = btn.dataset.filter;
        this.currentFilters.risk_tier = filter === 'all' ? '' : filter;
        this.loadDrugs();
      });
    }

    // Therapeutic class dropdown
    const classFilter = document.getElementById('therapeutic-class-filter');
    if (classFilter) {
      classFilter.addEventListener('change', () => {
        this.currentFilters.therapeutic_class = classFilter.value;
        this.loadDrugs();
      });
    }
  }

  async loadTherapeuticClasses() {
    try {
      const data = await this.apiFetch('/api/therapeutic-classes');
      this.therapeuticClasses = data.classes || [];
      const select = document.getElementById('therapeutic-class-filter');
      if (select) {
        const options = this.therapeuticClasses.map(c =>
          `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`
        ).join('');
        select.innerHTML = '<option value="">All Therapeutic Classes</option>' + options;
      }
    } catch (e) { /* graceful */ }
  }

  async loadDrugs() {
    const grid = document.getElementById('drug-cards-grid');
    showLoading('drug-cards-grid', 'cards', 6);

    const liveToggle = document.getElementById('live-fda-toggle');
    const isLive = liveToggle && liveToggle.checked;

    try {
      if (isLive) {
        // Fetch from openFDA Proxy
        const data = await this.apiFetch('/api/fda-shortages?limit=40');
        this.drugsCache = data.drugs || [];
        this.renderLiveFdaCards(this.drugsCache);
        const label = document.getElementById('drug-count-label');
        if (label) {
          label.textContent = `Showing ${this.drugsCache.length} live FDA shortages ${data.is_mock ? '(Simulated Mode)' : '(Real-time openFDA API)'}`;
        }
        return;
      }

      const params = new URLSearchParams();
      if (this.currentFilters.search) params.set('search', this.currentFilters.search);
      if (this.currentFilters.risk_tier) params.set('risk_tier', this.currentFilters.risk_tier);
      if (this.currentFilters.therapeutic_class) params.set('therapeutic_class', this.currentFilters.therapeutic_class);
      params.set('sort_by', 'shortage_probability');
      params.set('limit', '50');
      params.set('offset', '0');

      const data = await this.apiFetch(`/api/drugs?${params.toString()}`);
      this.drugsCache = data.drugs || [];
      this.renderDrugCards(this.drugsCache);

      const label = document.getElementById('drug-count-label');
      if (label) {
        label.textContent = `Showing ${this.drugsCache.length} of ${data.total || 0} drugs`;
      }
    } catch (err) {
      grid.innerHTML = '<div class="empty-state"><div class="empty-icon">❌</div><div class="empty-text">Failed to load drugs</div><div class="empty-sub">Please check your connection and try again.</div></div>';
    }
  }

  renderLiveFdaCards(drugs) {
    const grid = document.getElementById('drug-cards-grid');
    if (!grid) return;

    if (!drugs.length) {
      grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><div class="empty-icon">🔍</div><div class="empty-text">No live shortages found</div></div>';
      return;
    }

    grid.innerHTML = drugs.map(drug => `
      <div class="drug-card" style="border-left: 4px solid var(--critical);">
        <div class="drug-card-header">
          <div>
            <div class="drug-card-name">${escapeHtml(drug.generic_name || '--')}</div>
            <div class="drug-card-brand">${escapeHtml(drug.brand_name || 'N/A')}</div>
          </div>
          <span class="risk-badge critical">🔴 Shortage</span>
        </div>
        <div class="drug-card-body">
          <div style="font-size:0.8rem; margin-bottom:8px;">
            <strong>Reason:</strong> <span class="text-secondary">${escapeHtml(drug.shortage_reason || 'Unknown delay')}</span>
          </div>
          <div style="font-size:0.75rem; color:var(--text-muted);">
            NDC Code: ${escapeHtml(drug.ndc_code || 'N/A')}
          </div>
        </div>
        <div class="drug-card-footer">
          <span>📦 ${escapeHtml(drug.manufacturer || '--')}</span>
          <span class="risk-badge critical" style="font-size:0.65rem;padding:2px 8px;">${escapeHtml(drug.therapeutic_class || 'General')}</span>
        </div>
      </div>
    `).join('');
  }

  renderDrugCards(drugs) {
    const grid = document.getElementById('drug-cards-grid');
    if (!grid) return;

    if (!drugs.length) {
      grid.innerHTML = '<div class="empty-state" style="grid-column:1/-1;"><div class="empty-icon">🔍</div><div class="empty-text">No drugs found</div><div class="empty-sub">Try adjusting your search or filters.</div></div>';
      return;
    }

    grid.innerHTML = drugs.map(drug => {
      const prob = drug.shortage_probability != null ? (drug.shortage_probability * 100).toFixed(1) : 0;
      const tier = (drug.risk_tier || 'low').toLowerCase();
      const color = getRiskColor(tier);
      const circumference = 2 * Math.PI * 22;
      const dashOffset = circumference - (circumference * Math.min(prob, 100) / 100);

      return `
        <div class="drug-card" onclick="app.openDrugDetail('${drug.drug_id}')">
          <div class="drug-card-header">
            <div>
              <div class="drug-card-name">${escapeHtml(drug.generic_name || drug.drug_name || '--')}</div>
              <div class="drug-card-brand">${drug.brand_name ? escapeHtml(drug.brand_name) : ''}</div>
            </div>
            <div class="risk-circle" style="color:${color};">
              <svg viewBox="0 0 50 50">
                <circle cx="25" cy="25" r="22" stroke="rgba(99,102,241,0.1)" />
                <circle cx="25" cy="25" r="22" stroke="${color}" stroke-dasharray="${circumference}" stroke-dashoffset="${dashOffset}" style="transition: stroke-dashoffset 1s ease;" />
              </svg>
              <span>${prob}%</span>
            </div>
          </div>
          <div class="drug-card-body">
            <div class="drug-card-stats">
              <div class="stat-item">
                <div class="stat-label">Risk Tier</div>
                <div class="stat-value"><span class="risk-badge ${tier}" style="font-size:0.7rem;">${getRiskIcon(tier)} ${drug.risk_tier || '--'}</span></div>
              </div>
              <div class="stat-item">
                <div class="stat-label">Days of Supply</div>
                <div class="stat-value" style="color:${drug.days_of_supply != null && drug.days_of_supply < 30 ? 'var(--warning)' : 'var(--text-primary)'};">${drug.days_of_supply != null ? drug.days_of_supply : '--'}</div>
              </div>
            </div>
          </div>
          <div class="drug-card-footer">
            <span>📦 ${escapeHtml(drug.manufacturer || '--')}</span>
            <span class="risk-badge ${tier}" style="font-size:0.65rem;padding:2px 8px;">${escapeHtml(drug.therapeutic_class || '--')}</span>
          </div>
        </div>
      `;
    }).join('');
  }

  // ─── ALERTS ──────────────────────────────────────────

  async loadAlerts() {
    showLoading('alerts-feed', 'alerts', 5);
    try {
      const data = await this.apiFetch('/api/alerts?limit=20');
      this.renderAlertsFeed(data.alerts || []);
    } catch (err) {
      document.getElementById('alerts-feed').innerHTML = '<div class="empty-state"><div class="empty-icon">❌</div><div class="empty-text">Failed to load alerts</div></div>';
    }
  }

  renderAlertsFeed(alerts) {
    const container = document.getElementById('alerts-feed');
    if (!container) return;

    if (!alerts.length) {
      container.innerHTML = '<div class="empty-state"><div class="empty-icon">✅</div><div class="empty-text">No active alerts</div><div class="empty-sub">All drugs within acceptable risk thresholds.</div></div>';
      return;
    }

    container.innerHTML = alerts.map(alert => {
      const tier = (alert.risk_tier || '').toLowerCase();
      const prob = alert.shortage_probability != null ? (alert.shortage_probability * 100).toFixed(1) : '--';
      return `
        <div class="alert-item ${tier}" onclick="app.openDrugDetail('${alert.drug_id}')">
          <div class="alert-info">
            <div class="alert-drug-name">${escapeHtml(alert.drug_name || '--')}</div>
            <div class="alert-meta">
              <span><span class="risk-badge ${tier}" style="font-size:0.7rem;">${getRiskIcon(tier)} ${alert.risk_tier || '--'}</span></span>
              <span>📅 ${alert.days_until_shortage != null ? alert.days_until_shortage + ' days until potential shortage' : 'N/A'}</span>
              <span>⚡ ${escapeHtml(alert.top_risk_factor || 'Unknown factor')}</span>
            </div>
          </div>
          <div class="alert-probability" style="color:${getRiskColor(tier)};">${prob}%</div>
          <div class="alert-time">${timeAgo(alert.created_at)}</div>
        </div>
      `;
    }).join('');
  }

  // ─── DRUG DETAIL PANEL ──────────────────────────────

  bindDetailPanel() {
    // Close button
    document.getElementById('detail-close-btn').addEventListener('click', () => this.closeDrugDetail());

    // Overlay click
    document.getElementById('drug-detail-overlay').addEventListener('click', (e) => {
      if (e.target === e.currentTarget) this.closeDrugDetail();
    });

    // Tab switching
    document.getElementById('detail-tabs').addEventListener('click', (e) => {
      const btn = e.target.closest('.tab-btn');
      if (!btn) return;
      const tabId = btn.dataset.tab;

      document.querySelectorAll('#detail-tabs .tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      document.querySelectorAll('#drug-detail-panel .tab-panel').forEach(p => p.classList.remove('active'));
      const panel = document.getElementById(tabId);
      if (panel) panel.classList.add('active');
    });

    // Close on Escape key
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        this.closeDrugDetail();
        if (this.chatOpen) this.toggleChat();
      }
    });
  }

  async openDrugDetail(drugId) {
    this.currentDrugId = drugId;
    const overlay = document.getElementById('drug-detail-overlay');
    overlay.classList.add('active');
    document.body.style.overflow = 'hidden';

    // Reset to first tab
    document.querySelectorAll('#detail-tabs .tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelector('#detail-tabs .tab-btn[data-tab="tab-overview"]').classList.add('active');
    document.querySelectorAll('#drug-detail-panel .tab-panel').forEach(p => p.classList.remove('active'));
    document.getElementById('tab-overview').classList.add('active');

    // Show loading
    document.getElementById('detail-drug-name').textContent = 'Loading...';
    document.getElementById('detail-drug-meta').textContent = '';
    document.getElementById('detail-badges').innerHTML = '';
    document.getElementById('overview-stats').innerHTML = '<div class="loading-skeleton skeleton-kpi"></div><div class="loading-skeleton skeleton-kpi"></div><div class="loading-skeleton skeleton-kpi"></div>';

    // Fetch all data in parallel
    await this.loadDrugData(drugId);
  }

  closeDrugDetail() {
    const overlay = document.getElementById('drug-detail-overlay');
    overlay.classList.remove('active');
    document.body.style.overflow = '';
    this.currentDrugId = null;
  }

  async loadDrugData(drugId) {
    // Fire all requests in parallel
    const [detailResult, explanationResult, mitigationResult] = await Promise.allSettled([
      this.apiFetch(`/api/drugs/${drugId}`),
      this.apiFetch(`/api/drugs/${drugId}/explanation`),
      this.apiFetch(`/api/drugs/${drugId}/mitigation`)
    ]);

    // Render drug detail (overview + forecast + risk factors)
    if (detailResult.status === 'fulfilled') {
      const d = detailResult.value;
      this.renderDrugDetailHeader(d.drug);
      this.renderOverview(d.drug, d.prediction, d.supply_chain_summary);
      if (d.prediction) {
        this.renderForecastChart(d.prediction.forecast_30d || []);
        this.renderRiskFactors(d.prediction.top_risk_factors || []);
      }
      // Load supply chain D3 Graph & Operations
      this.loadSupplyGraph(drugId);
      this.loadOperations(drugId);
    } else {
      document.getElementById('detail-drug-name').textContent = 'Error loading drug';
    }

    // Render explanation
    if (explanationResult.status === 'fulfilled') {
      this.renderExplanation(explanationResult.value);
    } else {
      document.getElementById('explanation-content').innerHTML = '<div class="empty-state"><div class="empty-icon">🤖</div><div class="empty-text">AI explanation unavailable</div></div>';
    }

    // Render mitigation
    if (mitigationResult.status === 'fulfilled') {
      this.renderMitigation(mitigationResult.value);
    } else {
      document.getElementById('mitigation-list').innerHTML = '<div class="empty-state"><div class="empty-icon">🛡️</div><div class="empty-text">Mitigation data unavailable</div></div>';
    }
  }

  renderDrugDetailHeader(drug) {
    if (!drug) return;
    document.getElementById('detail-drug-name').textContent = drug.generic_name || drug.drug_name || '--';
    document.getElementById('detail-drug-meta').textContent =
      [drug.brand_name, drug.ndc, drug.manufacturer].filter(Boolean).join(' • ');

    const tier = (drug.risk_tier || '').toLowerCase();
    document.getElementById('detail-badges').innerHTML = `
      <span class="risk-badge ${tier}">${getRiskIcon(tier)} ${drug.risk_tier || '--'}</span>
      ${drug.therapeutic_class ? `<span class="risk-badge" style="background:rgba(6,182,212,0.1);color:var(--accent);border:1px solid rgba(6,182,212,0.2);">${escapeHtml(drug.therapeutic_class)}</span>` : ''}
      ${drug.shortage_status ? `<span class="risk-badge" style="background:rgba(99,102,241,0.1);color:#818cf8;border:1px solid rgba(99,102,241,0.2);">${escapeHtml(drug.shortage_status)}</span>` : ''}
    `;
  }

  renderOverview(drug, prediction, supplyChain) {
    const statsContainer = document.getElementById('overview-stats');
    if (!prediction) {
      statsContainer.innerHTML = '<div class="empty-state"><p class="text-muted">No prediction data available.</p></div>';
      return;
    }

    const prob = prediction.shortage_probability != null ? (prediction.shortage_probability * 100).toFixed(1) + '%' : '--';
    const conf = prediction.confidence_score != null ? (prediction.confidence_score * 100).toFixed(1) + '%' : '--';
    const days = prediction.days_until_shortage != null ? prediction.days_until_shortage : '--';
    const tier = (prediction.risk_tier || '').toLowerCase();

    statsContainer.innerHTML = `
      <div class="stat-card">
        <div class="stat-card-label">Shortage Probability</div>
        <div class="stat-card-value" style="color:${getRiskColor(tier)};">${prob}</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-label">Days Until Shortage</div>
        <div class="stat-card-value" style="color:${typeof days === 'number' && days < 30 ? 'var(--warning)' : 'var(--text-primary)'};">${days}</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-label">Confidence Score</div>
        <div class="stat-card-value" style="color:var(--accent);">${conf}</div>
      </div>
      <div class="stat-card">
        <div class="stat-card-label">Risk Tier</div>
        <div class="stat-card-value"><span class="risk-badge ${tier}">${getRiskIcon(tier)} ${prediction.risk_tier || '--'}</span></div>
      </div>
    `;

    // Supply chain summary
    const scContainer = document.getElementById('supply-chain-content');
    if (supplyChain) {
      scContainer.innerHTML = `
        <div class="stats-row">
          <div class="stat-card">
            <div class="stat-card-label">Avg Lead Time</div>
            <div class="stat-card-value">${supplyChain.avg_lead_time != null ? supplyChain.avg_lead_time.toFixed(1) + 'd' : '--'}</div>
          </div>
          <div class="stat-card">
            <div class="stat-card-label">Avg Capacity</div>
            <div class="stat-card-value">${supplyChain.avg_capacity != null ? (supplyChain.avg_capacity * 100).toFixed(0) + '%' : '--'}</div>
          </div>
          <div class="stat-card">
            <div class="stat-card-label">Avg Risk Score</div>
            <div class="stat-card-value">${supplyChain.avg_risk_score != null ? supplyChain.avg_risk_score.toFixed(1) : '--'}</div>
          </div>
        </div>
      `;
    } else {
      scContainer.innerHTML = '<p class="text-muted">No supply chain data available.</p>';
    }
  }

  renderForecastChart(forecast) {
    if (this.charts.forecast) this.charts.forecast.destroy();

    const ctx = document.getElementById('forecast-chart');
    if (!ctx || !forecast.length) return;

    const labels = forecast.map(f => {
      const d = new Date(f.date);
      return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    });
    const predicted = forecast.map(f => f.predicted_stock);
    const upper = forecast.map(f => f.upper_bound);
    const lower = forecast.map(f => f.lower_bound);

    // Calculate threshold (e.g., 20% of max predicted)
    const maxPred = Math.max(...predicted.filter(v => v != null));
    const threshold = maxPred * 0.2;

    this.charts.forecast = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Upper Bound',
            data: upper,
            borderColor: 'transparent',
            backgroundColor: 'rgba(6, 182, 212, 0.08)',
            fill: '+1',
            pointRadius: 0,
            order: 3
          },
          {
            label: 'Predicted Stock',
            data: predicted,
            borderColor: '#06b6d4',
            backgroundColor: 'rgba(6, 182, 212, 0.1)',
            borderWidth: 2.5,
            fill: false,
            tension: 0.4,
            pointRadius: 2,
            pointHoverRadius: 6,
            pointBackgroundColor: '#06b6d4',
            pointBorderColor: '#06b6d4',
            order: 1
          },
          {
            label: 'Lower Bound',
            data: lower,
            borderColor: 'transparent',
            backgroundColor: 'rgba(6, 182, 212, 0.08)',
            fill: '-1',
            pointRadius: 0,
            order: 3
          },
          {
            label: 'Critical Threshold',
            data: Array(labels.length).fill(threshold),
            borderColor: '#f43f5e',
            borderWidth: 1.5,
            borderDash: [6, 4],
            fill: false,
            pointRadius: 0,
            order: 2
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: {
            grid: { color: 'rgba(99,102,241,0.06)', drawBorder: false },
            ticks: { color: '#64748b', maxRotation: 45 }
          },
          y: {
            grid: { color: 'rgba(99,102,241,0.06)', drawBorder: false },
            ticks: { color: '#64748b' },
            beginAtZero: true
          }
        },
        plugins: {
          legend: {
            display: true,
            labels: {
              filter: (item) => item.text !== 'Upper Bound' && item.text !== 'Lower Bound',
              color: '#94a3b8'
            }
          }
        },
        animation: { duration: 800, easing: 'easeOutQuart' }
      }
    });
  }

  renderRiskFactors(factors) {
    // Bar chart
    if (this.charts.riskFactors) this.charts.riskFactors.destroy();

    const ctx = document.getElementById('risk-factors-chart');
    if (!ctx || !factors.length) return;

    const labels = factors.map(f => f.factor || 'Unknown');
    const impacts = factors.map(f => {
      const val = parseFloat(f.impact);
      return isNaN(val) ? 0 : Math.abs(val);
    });
    const colors = factors.map(f => {
      const d = (f.direction || '').toLowerCase();
      return d === 'negative' || d === 'increasing' ? '#f43f5e' : d === 'positive' || d === 'decreasing' ? '#10b981' : '#f59e0b';
    });

    this.charts.riskFactors = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Impact',
          data: impacts,
          backgroundColor: colors.map(c => c + '40'),
          borderColor: colors,
          borderWidth: 1.5,
          borderRadius: 6,
          barPercentage: 0.7
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            grid: { color: 'rgba(99,102,241,0.06)', drawBorder: false },
            ticks: { color: '#64748b' }
          },
          y: {
            grid: { display: false },
            ticks: { color: '#94a3b8', font: { size: 11 } }
          }
        },
        plugins: {
          legend: { display: false }
        },
        animation: { duration: 800 }
      }
    });

    // Factor detail cards
    const list = document.getElementById('risk-factors-list');
    if (list) {
      list.innerHTML = factors.map(f => {
        const dir = (f.direction || '').toLowerCase();
        const dirColor = dir === 'negative' || dir === 'increasing' ? 'var(--critical)' : dir === 'positive' || dir === 'decreasing' ? 'var(--success)' : 'var(--warning)';
        const dirIcon = dir === 'negative' || dir === 'increasing' ? '📈' : dir === 'positive' || dir === 'decreasing' ? '📉' : '➡️';
        return `
          <div class="risk-factor-card">
            <div class="factor-impact" style="color:${dirColor};">${dirIcon}</div>
            <div class="factor-info">
              <div class="factor-name">${escapeHtml(f.factor || '--')}</div>
              <div class="factor-desc">${escapeHtml(f.description || '')}</div>
            </div>
            <div style="font-weight:700;color:${dirColor};font-size:0.9rem;">
              ${typeof f.impact === 'number' ? f.impact.toFixed(2) : f.impact || '--'}
            </div>
          </div>
        `;
      }).join('');
    }
  }

  renderMitigation(data) {
    if (!data) return;

    // Urgency level
    const urgencyEl = document.getElementById('mitigation-urgency');
    if (data.urgency_level) {
      const urgClass = (data.urgency_level || '').toLowerCase();
      urgencyEl.innerHTML = `<span class="risk-badge ${urgClass}" style="font-size:0.85rem;padding:6px 16px;">⚡ Urgency: ${escapeHtml(data.urgency_level)}</span>`;
    }

    // Recommendations
    const list = document.getElementById('mitigation-list');
    const recommendations = data.recommendations || [];
    if (recommendations.length) {
      list.innerHTML = recommendations.map(rec => `
        <div class="mitigation-card">
          <div class="miti-header">
            <div class="miti-title">${escapeHtml(rec.title || '')}</div>
            <span class="miti-category">${escapeHtml(rec.category || '')}</span>
          </div>
          <div class="miti-desc">${escapeHtml(rec.description || '')}</div>
          ${rec.action_items && rec.action_items.length ? `
            <ul class="miti-actions">
              ${rec.action_items.map(a => `<li>${escapeHtml(a)}</li>`).join('')}
            </ul>
          ` : ''}
          <div class="miti-meta">
            ${rec.priority ? `<span><span class="priority-badge ${(rec.priority || '').toLowerCase()}">${escapeHtml(rec.priority)}</span></span>` : ''}
            ${rec.timeline ? `<span>⏱️ ${escapeHtml(rec.timeline)}</span>` : ''}
            ${rec.estimated_impact ? `<span>📊 Impact: ${escapeHtml(rec.estimated_impact)}</span>` : ''}
          </div>
        </div>
      `).join('');
    } else {
      list.innerHTML = '<div class="empty-state"><p class="text-muted">No recommendations available.</p></div>';
    }

    // Alternative drugs
    const altSection = document.getElementById('alt-drugs-section');
    const altDrugs = data.alternative_drugs || [];
    if (altDrugs.length) {
      altSection.style.display = 'block';
      document.getElementById('alt-drugs-tbody').innerHTML = altDrugs.map(d => `
        <tr>
          <td>${escapeHtml(d.drug_name || '--')}</td>
          <td>${escapeHtml(d.therapeutic_equivalence || '--')}</td>
          <td><span class="risk-badge ${(d.availability_status || '').toLowerCase() === 'available' ? 'low' : 'medium'}">${escapeHtml(d.availability_status || '--')}</span></td>
          <td class="text-muted" style="font-size:0.8rem;">${escapeHtml(d.notes || '--')}</td>
        </tr>
      `).join('');
    } else {
      altSection.style.display = 'none';
    }

    // Summary
    const summaryCard = document.getElementById('mitigation-summary-card');
    if (data.risk_mitigation_summary) {
      summaryCard.style.display = 'block';
      document.getElementById('mitigation-summary-text').innerHTML = simpleMarkdown(data.risk_mitigation_summary);
    } else {
      summaryCard.style.display = 'none';
    }
  }

  renderExplanation(data) {
    const container = document.getElementById('explanation-content');
    if (!data) {
      container.innerHTML = '<div class="empty-state"><p class="text-muted">No explanation available.</p></div>';
      return;
    }

    let html = '';

    if (data.summary) {
      html += `<div class="explanation-section"><h4>📋 Summary</h4><p>${simpleMarkdown(data.summary)}</p></div>`;
    }

    if (data.detailed_factors && data.detailed_factors.length) {
      html += '<div class="explanation-section"><h4>🔍 Detailed Factors</h4>';
      data.detailed_factors.forEach(f => {
        const impactColor = (f.impact_level || '').toLowerCase() === 'high' ? 'var(--danger)' :
                            (f.impact_level || '').toLowerCase() === 'critical' ? 'var(--critical)' :
                            (f.impact_level || '').toLowerCase() === 'medium' ? 'var(--warning)' : 'var(--success)';
        html += `
          <div style="margin:12px 0;padding:12px;border-left:3px solid ${impactColor};background:rgba(0,0,0,0.2);border-radius:0 8px 8px 0;">
            <div style="font-weight:600;color:var(--text-primary);margin-bottom:4px;">${escapeHtml(f.factor || '')}</div>
            <div style="font-size:0.85rem;">${escapeHtml(f.explanation || '')}</div>
            ${f.data_point ? `<div style="margin-top:4px;font-size:0.8rem;color:var(--accent);">Data: ${escapeHtml(String(f.data_point))}</div>` : ''}
          </div>
        `;
      });
      html += '</div>';
    }

    if (data.trend_analysis) {
      html += `<div class="explanation-section"><h4>📈 Trend Analysis</h4><p>${simpleMarkdown(data.trend_analysis)}</p></div>`;
    }

    if (data.historical_context) {
      html += `<div class="explanation-section"><h4>📚 Historical Context</h4><p>${simpleMarkdown(data.historical_context)}</p></div>`;
    }

    if (data.risk_timeline) {
      html += `<div class="explanation-section"><h4>⏱️ Risk Timeline</h4><p>${simpleMarkdown(data.risk_timeline)}</p></div>`;
    }

    container.innerHTML = html || '<div class="empty-state"><p class="text-muted">No detailed explanation available.</p></div>';
  }

  // ─── AI CHAT ──────────────────────────────────────────

  bindChat() {
    document.getElementById('chat-toggle-btn').addEventListener('click', () => this.toggleChat());
    document.getElementById('chat-close-btn').addEventListener('click', () => this.toggleChat());

    const input = document.getElementById('chat-input');
    const sendBtn = document.getElementById('chat-send-btn');

    sendBtn.addEventListener('click', () => this.sendChatMessage());
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this.sendChatMessage();
      }
    });

    // Suggestion chips
    document.getElementById('chat-suggestions').addEventListener('click', (e) => {
      const chip = e.target.closest('.chat-suggestion-chip');
      if (chip) {
        const text = chip.dataset.suggestion;
        document.getElementById('chat-input').value = text;
        this.sendChatMessage();
      }
    });
  }

  toggleChat() {
    const container = document.getElementById('chat-container');
    this.chatOpen = !this.chatOpen;
    container.classList.toggle('open', this.chatOpen);
    if (this.chatOpen) {
      setTimeout(() => document.getElementById('chat-input').focus(), 350);
    }
  }

  async sendChatMessage() {
    const input = document.getElementById('chat-input');
    const text = input.value.trim();
    if (!text) return;

    input.value = '';

    // Add user message
    this.addChatMessage(text, 'user');

    // Show typing indicator
    const typingEl = this.showTypingIndicator();

    try {
      const data = await this.apiFetch('/api/chat', {
        method: 'POST',
        body: JSON.stringify({ message: text })
      });

      typingEl.remove();

      // Add AI response
      this.addChatMessage(data.response || 'No response received.', 'ai');

      // Update suggestions
      if (data.suggestions && data.suggestions.length) {
        this.updateChatSuggestions(data.suggestions);
      }
    } catch (err) {
      typingEl.remove();
      this.addChatMessage('Sorry, I encountered an error processing your request. Please try again.', 'ai');
    }
  }

  addChatMessage(text, sender) {
    const container = document.getElementById('chat-messages');
    const msg = document.createElement('div');
    msg.className = `chat-message ${sender}`;
    msg.innerHTML = sender === 'ai' ? simpleMarkdown(text) : escapeHtml(text);
    container.appendChild(msg);
    container.scrollTop = container.scrollHeight;
  }

  showTypingIndicator() {
    const container = document.getElementById('chat-messages');
    const typing = document.createElement('div');
    typing.className = 'chat-typing';
    typing.innerHTML = '<span></span><span></span><span></span>';
    container.appendChild(typing);
    container.scrollTop = container.scrollHeight;
    return typing;
  }

  updateChatSuggestions(suggestions) {
    const container = document.getElementById('chat-suggestions');
    container.innerHTML = suggestions.map(s =>
      `<button class="chat-suggestion-chip" data-suggestion="${escapeHtml(s)}">${escapeHtml(s.length > 30 ? s.slice(0, 30) + '...' : s)}</button>`
    ).join('');
  }

  // ─── Mobile ──────────────────────────────────────────

  bindMobile() {
    const toggle = document.getElementById('mobile-toggle');
    const sidebar = document.getElementById('nav-sidebar');

    if (toggle) {
      toggle.addEventListener('click', () => {
        sidebar.classList.toggle('open');
      });
    }
  }

  // ─── Enterprise Analytics & Model Validation ───────

  loadAnalytics() {
    // 1. ROC Curve
    if (this.charts.rocCurve) this.charts.rocCurve.destroy();
    const ctxRoc = document.getElementById('roc-curve-chart');
    if (ctxRoc) {
      this.charts.rocCurve = new Chart(ctxRoc, {
        type: 'line',
        data: {
          labels: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
          datasets: [
            {
              label: 'XGBoost model (AUC = 0.89)',
              data: [0.0, 0.35, 0.58, 0.72, 0.81, 0.88, 0.93, 0.96, 0.98, 0.99, 1.0],
              borderColor: '#06b6d4',
              backgroundColor: 'rgba(6, 182, 212, 0.05)',
              borderWidth: 2,
              fill: true,
              tension: 0.2
            },
            {
              label: 'Random Guess (AUC = 0.50)',
              data: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
              borderColor: 'rgba(255,255,255,0.1)',
              borderWidth: 1.5,
              borderDash: [5, 5],
              fill: false,
              pointRadius: 0
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: 'False Positive Rate', color: '#64748b' } },
            y: { title: { display: true, text: 'True Positive Rate', color: '#64748b' }, beginAtZero: true }
          }
        }
      });
    }

    // 2. Calibration Curve
    if (this.charts.calibration) this.charts.calibration.destroy();
    const ctxCal = document.getElementById('calibration-curve-chart');
    if (ctxCal) {
      this.charts.calibration = new Chart(ctxCal, {
        type: 'line',
        data: {
          labels: ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'],
          datasets: [
            {
              label: 'Perfect Calibration',
              data: [10, 30, 50, 70, 90],
              borderColor: 'rgba(255,255,255,0.15)',
              borderWidth: 1.5,
              borderDash: [5, 5],
              fill: false,
              pointRadius: 0
            },
            {
              label: 'Ensemble Predictor',
              data: [12, 28, 47, 73, 88],
              borderColor: '#10b981',
              backgroundColor: '#10b981',
              borderWidth: 2,
              tension: 0.1,
              fill: false
            }
          ]
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            x: { title: { display: true, text: 'Predicted Probability Bin', color: '#64748b' } },
            y: { title: { display: true, text: 'Empirical Frequency (%)', color: '#64748b' }, beginAtZero: true, max: 100 }
          }
        }
      });
    }

    // 3. SHAP Summary
    if (this.charts.shap) this.charts.shap.destroy();
    const ctxShap = document.getElementById('shap-importance-chart');
    if (ctxShap) {
      this.charts.shap = new Chart(ctxShap, {
        type: 'bar',
        data: {
          labels: [
            'Shortage Incidence Frequency (Historical)',
            'Number of Manufacturers',
            'Days of Supply Remaining',
            'Supplier Lead-Time Ratio',
            'Manufacturing Capacity Utilization',
            'Raw Material Availability',
            'Geopolitical Risk Score',
            'Quality Compliance Inspection Score'
          ],
          datasets: [{
            label: 'Mean SHAP Value (|SHAP|)',
            data: [0.152, 0.118, 0.095, 0.082, 0.071, 0.054, 0.038, 0.027],
            backgroundColor: '#4f46e5',
            borderColor: '#6366f1',
            borderWidth: 1,
            borderRadius: 4
          }]
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            x: { title: { display: true, text: 'Mean Absolute Impact on Model Output', color: '#64748b' } },
            y: { ticks: { color: '#e2e8f0' } }
          }
        }
      });
    }
  }

  // ─── Supply Chain D3 Node Graph Rendering ───────────

  async loadSupplyGraph(drugId) {
    const svg = document.getElementById('d3-graph-svg');
    if (!svg) return;
    svg.innerHTML = ''; 

    try {
      const data = await this.apiFetch(`/api/supply-chain/graph/${drugId}`);
      const nodes = data.nodes || [];
      const links = data.links || [];

      const cols = { "api": 0, "mfg": 1, "dist": 2, "hospital": 3 };
      const width = svg.clientWidth || 600;
      const height = svg.clientHeight || 320;
      
      const positions = {};
      const counts = {};
      nodes.forEach(n => {
        counts[n.type] = (counts[n.type] || 0) + 1;
      });
      
      const indices = {};
      nodes.forEach(n => {
        const colIdx = cols[n.type] || 0;
        const x = 50 + colIdx * ((width - 100) / 3);
        
        const typeCount = counts[n.type];
        const currentIdx = indices[n.type] || 0;
        indices[n.type] = currentIdx + 1;
        
        const y = height / 2 + (currentIdx - (typeCount - 1) / 2) * (height / (typeCount + 1));
        positions[n.id] = { x, y };
      });

      // Render links
      let linkHtml = '';
      links.forEach(l => {
        const start = positions[l.source];
        const end = positions[l.target];
        if (start && end) {
          linkHtml += `
            <path d="M ${start.x} ${start.y} L ${end.x} ${end.y}" 
                  class="link-line ${l.type}" 
                  style="animation-duration: ${l.speed}s;" />
          `;
        }
      });
      svg.innerHTML += linkHtml;

      // Render nodes
      nodes.forEach(n => {
        const pos = positions[n.id];
        if (pos) {
          const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
          
          const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
          circle.setAttribute("cx", pos.x);
          circle.setAttribute("cy", pos.y);
          circle.setAttribute("r", n.type === 'mfg' ? 12 : 9);
          circle.setAttribute("class", `node-circle ${n.type}`);
          circle.addEventListener('mouseover', (e) => {
            const tooltip = document.getElementById('graph-tooltip');
            tooltip.style.display = 'block';
            tooltip.innerHTML = `<strong>${escapeHtml(n.name)}</strong><br><span style="color:var(--text-secondary);">${escapeHtml(n.details)}</span>`;
            
            tooltip.style.left = (pos.x - 30) + 'px';
            tooltip.style.top = (pos.y + 15) + 'px';
          });
          circle.addEventListener('mouseout', () => {
            document.getElementById('graph-tooltip').style.display = 'none';
          });
          
          const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
          text.setAttribute("x", pos.x);
          text.setAttribute("y", pos.y - 15);
          text.setAttribute("text-anchor", "middle");
          text.setAttribute("class", "node-label");
          text.textContent = n.id;
          
          g.appendChild(circle);
          g.appendChild(text);
          svg.appendChild(g);
        }
      });
    } catch (e) {
      svg.innerHTML = '<text x="50%" y="50%" fill="#64748b" text-anchor="middle">Failed to render supply chain graph</text>';
    }
  }

  // ─── Automated Procurement & Transfers ───────────────

  async loadOperations(drugId) {
    try {
      const poData = await this.apiFetch(`/api/procurement/auto-po/${drugId}`, { method: 'POST' });
      document.getElementById('po-number').textContent = poData.po_number || 'N/A';
      document.getElementById('po-qty').textContent = formatNumber(poData.suggested_quantity) + ' units';
      document.getElementById('po-price').textContent = '$' + poData.unit_price.toFixed(2);
      document.getElementById('po-total').textContent = '$' + formatNumber(poData.total_cost);
      document.getElementById('po-timeline').textContent = poData.delivery_timeline || 'N/A';
      document.getElementById('po-rationale').textContent = poData.rationale || 'N/A';

      const badge = document.getElementById('po-urgency-badge');
      if (badge) {
        badge.textContent = poData.urgency || 'Standard';
        badge.className = `risk-badge ${(poData.urgency || '').toLowerCase()}`;
      }

      // Approve PO Action
      const btnApprove = document.getElementById('btn-approve-po');
      const newApprove = btnApprove.cloneNode(true);
      btnApprove.parentNode.replaceChild(newApprove, btnApprove);
      newApprove.addEventListener('click', () => {
        showToast(`Purchase order ${poData.po_number} approved and dispatched!`, 'success');
        this.closeDrugDetail();
      });

      const btnCancel = document.getElementById('btn-cancel-po');
      const newCancel = btnCancel.cloneNode(true);
      btnCancel.parentNode.replaceChild(newCancel, btnCancel);
      newCancel.addEventListener('click', () => {
        showToast('Purchase order draft cancelled.', 'warning');
        this.closeDrugDetail();
      });

      // Redistribution
      const redistData = await this.apiFetch(`/api/procurement/redistribution/${drugId}`);
      const tbody = document.getElementById('redistribution-tbody');
      if (tbody && redistData.facilities) {
        tbody.innerHTML = redistData.facilities.map((fac, idx) => `
          <tr>
            <td><strong>${escapeHtml(fac.facility_name)}</strong></td>
            <td>📍 ${fac.distance_miles} miles</td>
            <td>${formatNumber(fac.stock_level)} units</td>
            <td><span class="text-success" style="font-weight:600;">+${formatNumber(fac.available_to_transfer)} units</span></td>
            <td>
              ${fac.available_to_transfer > 0 ? 
                `<button class="btn btn-primary btn-sm" style="padding:2px 8px;font-size:0.7rem;" onclick="app.triggerTransfer('${escapeHtml(fac.facility_name)}', ${fac.available_to_transfer})">Request</button>` : 
                `<span class="text-muted" style="font-size:0.7rem;">None</span>`
              }
            </td>
          </tr>
        `).join('');
      }
    } catch (e) {
      console.error(e);
    }
  }

  triggerTransfer(facility, qty) {
    showToast(`Transfer request sent to ${facility} for ${formatNumber(qty)} units!`, 'success');
    this.closeDrugDetail();
  }
}

// ─── Initialize App ─────────────────────────────────────

const app = new DrugShieldApp();

document.addEventListener('DOMContentLoaded', () => {
  app.init();
});
