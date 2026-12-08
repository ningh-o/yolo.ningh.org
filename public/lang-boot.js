/*
 * First-paint language boot. The prerendered document is English; this
 * blocking script (synchronous <script src> in <head>) resolves the
 * visitor's language before the first paint. When it is not English it
 * hides the document until React adopts the language after hydration, so
 * non-English visitors never read an English flash. Inline style on <html>
 * is used because React re-renders className during hydration and would
 * drop a marker class. The timeout is a last resort for pages whose bundle
 * never loads: it must be long enough for a slow phone to hydrate (the
 * bundle can take several seconds on 3G) but still reveal something.
 */
(function () {
  try {
    var key = 'yolo-lab-language';
    var stored = localStorage.getItem(key);
    var language =
      stored === 'zh' || stored === 'en'
        ? stored
        : (navigator.language || '').toLowerCase().indexOf('zh') === 0
          ? 'zh'
          : 'en';
    if (language !== 'en') {
      localStorage.setItem(key, language);
      if (language === 'zh') document.documentElement.lang = 'zh-CN';
      document.documentElement.style.visibility = 'hidden';
      setTimeout(function () {
        document.documentElement.style.visibility = '';
      }, 12000);
    }
  } catch (error) {
    /* No localStorage (private mode): keep the English prerender visible. */
  }
})();
