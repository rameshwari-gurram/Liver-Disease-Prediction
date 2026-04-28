/* assets/js/nav.js — shared sidebar navigation */
const NAV_PAGES = [
  { href: "index.html",           icon: "🏠", label: "Home",               section: "MAIN" },
  { href: "predict.html",         icon: "🔬", label: "Prediction",         section: null   },
  { href: "report.html",          icon: "📄", label: "Report & PDF",       section: null   },
  { href: "insights.html",        icon: "💡", label: "SHAP Insights",      section: "ANALYSIS" },
  { href: "visualization.html",   icon: "📊", label: "Visualization",      section: null   },
  { href: "early-warning.html",   icon: "⚠️", label: "Early Warning",      section: null   },
  { href: "recommendations.html", icon: "💊", label: "Recommendations",    section: "GUIDANCE" },
  { href: "history.html",         icon: "🕓", label: "History",            section: "DATA"  },
  { href: "models.html",          icon: "🤖", label: "Model Comparison",   section: null    },
];

function renderNav(containerId) {
  const el      = document.getElementById(containerId);
  if (!el) return;
  const current = window.location.pathname.split("/").pop() || "index.html";

  let html = `<div class="sidebar-logo">
    <div class="logo-icon">🫀</div>
    <div><div class="logo-title">LiverAI</div><div class="logo-sub">Risk Prediction v3</div></div>
  </div>`;

  let lastSection = "";
  NAV_PAGES.forEach(p => {
    if (p.section && p.section !== lastSection) {
      html += `<div class="nav-section">${p.section}</div>`;
      lastSection = p.section;
    }
    const active = current === p.href ? "active" : "";
    html += `<a href="${p.href}" class="nav-link ${active}">
      <span class="nav-icon">${p.icon}</span>${p.label}</a>`;
  });

  html += `<div class="sidebar-footer">v3.0 · ILPD Dataset · LightGBM</div>`;
  el.innerHTML = html;
}

/* ── Shared API helper ── */
const API_BASE = "";

async function apiGet(path) {
  const r = await fetch(API_BASE + path);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

async function apiPost(path, body) {
  const r = await fetch(API_BASE + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  if (!r.ok) { const t = await r.json(); throw new Error(t.error || "API error"); }
  return r.json();
}

/* ── Toast ── */
function showToast(msg, type = "success") {
  document.querySelectorAll(".toast").forEach(e => e.remove());
  const t = document.createElement("div");
  t.className = `toast ${type}`;
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3500);
}

/* ── Session storage for last prediction ── */
function saveLastResult(result) {
  sessionStorage.setItem("lastResult", JSON.stringify(result));
}
function getLastResult() {
  const s = sessionStorage.getItem("lastResult");
  return s ? JSON.parse(s) : null;
}
