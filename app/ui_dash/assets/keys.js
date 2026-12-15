// Demo keys, for presenting with a keyboard or a clicker (clickers send PageUp/PageDown).
// Arrow keys or PageUp/PageDown: previous/next agent. K: play or pause. Comma/full stop: previous/next window.
// F: full screen. Ignored while typing, with a modifier held, or outside the demo.
(function () {
  function toggleFullscreen() {
    if (document.fullscreenElement) { document.exitFullscreen(); }
    else if (document.documentElement.requestFullscreen) { document.documentElement.requestFullscreen(); }
  }
  document.addEventListener("click", function (e) {
    if (e.target.closest && e.target.closest("#fullscreen")) { toggleFullscreen(); }
  });
  document.addEventListener("keydown", function (e) {
    if (!document.querySelector(".page.mode-demo")) { return; }
    if (e.altKey || e.ctrlKey || e.metaKey) { return; }
    var t = e.target;
    if (t.isContentEditable || /^(input|textarea|select)$/i.test(t.tagName || "")) { return; }
    if (t.closest && t.closest(".record-select, [role=listbox]")) { return; }
    var press = function (id) {
      var b = document.getElementById(id);
      if (b && !b.disabled) { b.click(); }
      e.preventDefault();
    };
    switch (e.key) {
      case "ArrowRight": case "PageDown": press("step-next"); break;
      case "ArrowLeft": case "PageUp": press("step-prev"); break;
      case "k": case "K": press("play"); break;
      case ".": press("win-next"); break;
      case ",": press("win-prev"); break;
      case "f": case "F": toggleFullscreen(); e.preventDefault(); break;
    }
  });
})();
