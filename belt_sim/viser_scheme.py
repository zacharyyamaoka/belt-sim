"""Each browser tab follows its reader's light/dark scheme: a copy of viser-3d-viewer's follow_scheme.

viser's theme is one server-wide boolean (``configure_theme(dark_mode=...)``), so a raw viser
app paints every tab dark, even under a light OS. :func:`follow_scheme` queues one client
script, replayed to late joiners and reloads, that sets viser's own client theme store per
tab from ``prefers-color-scheme`` (live), with ``<html data-theme="light"|"dark">`` as a pin.
The ``dark_mode=`` passed to ``configure_theme`` then only decides the first paint.

WHY a copy, not an import: the source is ``viser_3d_viewer.theme.follow_scheme`` /
``FOLLOW_SCHEME_JS`` (/home/bam/viser-3d-viewer, src/viser_3d_viewer/theme.py); belt-sim is
a public, numpy-only package with viser as an optional extra; viser-3d-viewer is a private
local path. Keep ``FOLLOW_SCHEME_JS`` byte-identical to that file's when either changes. The
script works on viser 1.0.x and 1.1.x and needs nothing else.

WHY (Zach, 2026-11-30): "update all of our viewers so they correctly support switching
between light and dark mode".
"""

from __future__ import annotations

from typing import Any

FOLLOW_SCHEME_JS = r"""
(() => {
  if (window.__v3dScheme) { window.__v3dScheme.apply(); return; }
  const root = document.documentElement;
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  const state = (window.__v3dScheme = { mode: window.__v3dSchemeMode || { auto: true }, viewer: null });
  const wantDark = () => {
    const pin = root.getAttribute("data-theme");
    return pin === "dark" ? true : pin === "light" ? false : mq.matches;
  };
  // viser's ViewerContext value (the object with useGui): from the v3d shim when bound,
  // else the same React-fiber walk from the canvas the shim itself uses.
  // WHY both store APIs: viser 1.1.1's useGui has get/set; viser 1.0.x's is a plain zustand
  // hook with getState/setState. Raw-viser apps still on 1.0.16 copy this script verbatim
  // (follow_scheme's docstring), so one text serves both.
  const getGui = (u) => (typeof u.get === "function" ? u.get() : u.getState());
  const setGui = (u, patch) => (typeof u.set === "function" ? u.set(patch) : u.setState(patch));
  const isViewer = (v) => v && v.useGui && typeof v.useGui.subscribe === "function" &&
    (typeof v.useGui.get === "function" || typeof v.useGui.getState === "function");
  function findViewer() {
    if (window.__v3d && isViewer(window.__v3d.viewer)) return window.__v3d.viewer;
    for (const el0 of document.querySelectorAll("canvas")) {
      for (let el = el0; el; el = el.parentElement) {
        const key = Object.keys(el).find((k) => k.startsWith("__reactFiber$"));
        if (!key) continue;
        for (let f = el[key]; f; f = f.return) {
          const v = f.memoizedProps && f.memoizedProps.value;
          if (isViewer(v)) return v;
        }
        break;
      }
    }
    return null;
  }
  state.apply = () => {
    const viewer = state.viewer;
    // WHY nothing in fixed mode: True/False must behave exactly as before "auto" existed —
    // the server's ThemeConfigurationMessage alone decides.
    if (!viewer || !state.mode.auto) return;
    const theme = getGui(viewer.useGui).theme;
    const dark = wantDark();
    if (theme && theme.dark_mode !== dark) setGui(viewer.useGui, { theme: { ...theme, dark_mode: dark } });
  };
  state.setMode = (mode) => {
    const wasAuto = state.mode.auto;
    state.mode = mode;
    // Leaving auto: put the server's boolean back (the server re-sends it too; this covers
    // a set_theme whose ThemeConfigurationMessage landed while auto was still on).
    if (wasAuto && !mode.auto && state.viewer) {
      const theme = getGui(state.viewer.useGui).theme;
      if (theme && theme.dark_mode !== mode.dark) setGui(state.viewer.useGui, { theme: { ...theme, dark_mode: mode.dark } });
    }
    state.apply();
  };
  function start() {
    state.viewer = findViewer();
    if (!state.viewer) { setTimeout(start, 100); return; }
    // WHY subscribe: every ThemeConfigurationMessage (configure_theme, set_theme, a
    // reconnect's replay) rewrites dark_mode to the server value; put the reader's back.
    state.viewer.useGui.subscribe(state.apply);
    state.apply();
  }
  if (mq.addEventListener) mq.addEventListener("change", state.apply); else mq.addListener(state.apply);
  new MutationObserver(state.apply).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
  start();
})();
"""


def follow_scheme(server: Any) -> None:
    """Make every tab of ``server`` (a ``viser.ViserServer``) follow its reader's scheme. Idempotent.

    WHY the private ``RunJavascriptMessage`` + ``gui._websock_interface``: viser has no public
    wrapper; it is the path viser itself uses to ship plotly.js, and the message is kept in
    the broadcast buffer (uuid redundancy key), so every client replays it.
    """
    if getattr(server, "_v3d_follows_scheme", False):
        return
    from viser import _messages  # Deferred: viser stays an optional extra.

    server.gui._websock_interface.queue_message(_messages.RunJavascriptMessage(source=FOLLOW_SCHEME_JS))
    server._v3d_follows_scheme = True
