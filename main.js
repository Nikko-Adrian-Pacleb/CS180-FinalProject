// Project page: lazy-load and play videos only while they are on screen,
// and embed the presentation from YouTube once its id is filled in.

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

  const id = (window.PRESENTATION_YOUTUBE_ID || "").trim();
  const box = document.getElementById("presentation");
  if (id && box) {
    const f = document.createElement("iframe");
    f.src = "https://www.youtube-nocookie.com/embed/" + encodeURIComponent(id) + "?rel=0";
    f.title = "Recreating the Sandevistan: presentation";
    f.allow = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share";
    f.allowFullscreen = true;
    f.loading = "lazy";
    box.replaceChildren(f);
  }
})();
