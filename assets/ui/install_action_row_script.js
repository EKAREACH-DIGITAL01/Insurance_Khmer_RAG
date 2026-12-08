(function () {
  // Capture the parent now: this iframe can be removed on a Streamlit rerun.
  var win = window.parent;
  var doc = win.document;
  if (!doc.body || doc.body.dataset.kcActionsWired) return;
  doc.body.dataset.kcActionsWired = '1';
  doc.addEventListener('click', function (e) {
    var copy = e.target.closest('.kc-act-copy');
    if (copy) {
      var copyText;
      try {
        var raw = win.atob(copy.dataset.copyB64 || '');
        var bytes = win.Uint8Array.from(raw, function (c) { return c.charCodeAt(0); });
        copyText = new win.TextDecoder('utf-8').decode(bytes);
      } catch (err) {
        return;
      }
      function fallback() {
        var input = doc.createElement('textarea');
        input.value = copyText;
        input.style.position = 'fixed';
        input.style.opacity = '0';
        doc.body.appendChild(input);
        input.select();
        var copied = false;
        try { copied = doc.execCommand('copy'); } catch (err) {}
        input.remove();
        copy.focus();
        return copied;
      }
      function showResult(copied) {
        copy.classList.toggle('is-done', copied);
        copy.setAttribute('aria-label', copied ? 'បានចម្លង' : 'សូមជ្រើសរើស និងចម្លងអត្ថបទ');
        win.setTimeout(function () {
          copy.classList.remove('is-done');
          copy.setAttribute('aria-label', 'ចម្លង');
        }, 1200);
      }
      if (win.navigator.clipboard && win.isSecureContext) {
        win.navigator.clipboard.writeText(copyText).then(function () {
          showResult(true);
        }).catch(function () { showResult(fallback()); });
      } else {
        showResult(fallback());
      }
      return;
    }
    var thumb = e.target.closest('.kc-act-thumb');
    if (thumb) {
      var row = thumb.closest('.kc-actions');
      if (row) {
        row.querySelectorAll('.kc-act-thumb').forEach(function (t) {
          t.classList.remove('is-on');
        });
      }
      // Repeated clicks retain the selected value, matching persisted feedback.
      thumb.classList.add('is-on');
    }
  }, false);
})();
