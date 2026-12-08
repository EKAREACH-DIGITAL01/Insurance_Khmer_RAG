(function () {
    var doc = window.parent.document;
    if (!doc.body || doc.body.dataset.kcKeyboardWired) return;
    doc.body.dataset.kcKeyboardWired = '1';
    doc.addEventListener('keydown', function(e) {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'c') {
            e.stopImmediatePropagation();
        }
    }, true);
})();
