// Project page: lazy-load and play videos only while they are on screen.

(function () {
  const videos = document.querySelectorAll("video[data-src]");
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.src) v.src = v.dataset.src;
        v.play().catch(() => {});
      } else if (!v.paused) {
        v.pause();
      }
    }
  }, { rootMargin: "200px 0px", threshold: 0.15 });
  videos.forEach((v) => io.observe(v));
})();
