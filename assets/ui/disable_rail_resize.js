(function () {
  var win = window.parent;
  var doc = win.document;
  if (!doc.body || !(doc.body instanceof win.Node) || doc.body.dataset.kcResizeWired) return;
  doc.body.dataset.kcResizeWired = '1';
  function sweep() {
    var all = doc.querySelectorAll('div');
    for (var i = 0; i < all.length; i++) {
      var el = all[i];
      if (el.dataset.kcResizeOff) continue;
      var cur = win.getComputedStyle(el).cursor;
      if (cur === 'col-resize' || cur === 'ew-resize') {
        el.dataset.kcResizeOff = '1';
        el.style.setProperty('display', 'none', 'important');
        el.style.setProperty('pointer-events', 'none', 'important');
        el.style.setProperty('cursor', 'default', 'important');
      }
    }
  }
  sweep();
  var pending = null;
  new win.MutationObserver(function () {
    if (pending) return;
    pending = win.setTimeout(function () { pending = null; sweep(); }, 80);
  }).observe(doc.body, {childList: true, subtree: true});
})();
