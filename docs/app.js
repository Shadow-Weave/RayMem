(() => {
  // 1. Hero video smooth 1.5x playback (16 fps native -> 24 fps) + robust mobile/WeChat autoplay
  const heroVideo = document.getElementById('hero-video');
  const heroToggle = document.getElementById('hero-toggle');

  if (heroVideo) {
    heroVideo.muted = true;
    heroVideo.defaultMuted = true;
    heroVideo.playsInline = true;
    heroVideo.defaultPlaybackRate = 1.5;
    heroVideo.playbackRate = 1.5;

    const syncHeroBtn = () => {
      if (!heroToggle) return;
      const isPaused = heroVideo.paused;
      heroToggle.textContent = isPaused ? 'Play' : 'Pause';
      heroToggle.setAttribute('aria-pressed', String(isPaused));
    };

    const tryAutoplay = () => {
      heroVideo.muted = true;
      heroVideo.playbackRate = 1.5;
      const p = heroVideo.play();
      if (p && typeof p.then === 'function') {
        p.then(syncHeroBtn).catch(syncHeroBtn);
      } else {
        syncHeroBtn();
      }
    };

    heroVideo.addEventListener('play', syncHeroBtn);
    heroVideo.addEventListener('pause', syncHeroBtn);
    heroVideo.addEventListener('loadedmetadata', tryAutoplay, { once: true });
    heroVideo.addEventListener('canplay', tryAutoplay, { once: true });
    document.addEventListener('WeixinJSBridgeReady', tryAutoplay, { once: true });

    // Fallback for strict mobile browsers (e.g. iOS Low Power Mode): unlock on first touch/click
    const unlockOnce = () => {
      if (heroVideo.paused) tryAutoplay();
    };
    window.addEventListener('touchstart', unlockOnce, { once: true, passive: true });

    // Allow tapping the hero video directly to toggle play/pause
    heroVideo.addEventListener('click', () => {
      if (heroVideo.paused) {
        tryAutoplay();
      } else {
        heroVideo.pause();
      }
    });

    tryAutoplay();
  }

  if (heroVideo && heroToggle) {
    heroToggle.addEventListener('click', () => {
      if (heroVideo.paused) {
        heroVideo.muted = true;
        heroVideo.playbackRate = 1.5;
        heroVideo.play().catch(() => {});
      } else {
        heroVideo.pause();
      }
    });
  }

  // Shared helper for speed buttons + Video/Static comparison toggle
  function bindPlayerControls({ target, video, restartBtn, viewToggleBtn, videoPane, staticPane, staticLabel, getVideoLabel, captionEl }) {
    const speedBtns = document.querySelectorAll(`[data-speed-target="${target}"]`);
    let showingStatic = false;

    const setStaticMode = (on) => {
      showingStatic = on;
      if (videoPane) videoPane.hidden = on;
      if (staticPane) staticPane.hidden = !on;
      if (on && video) video.pause();
      if (!on && video) video.play().catch(() => {});
      if (viewToggleBtn) {
        viewToggleBtn.setAttribute('aria-pressed', String(on));
        viewToggleBtn.textContent = on ? 'Back to video' : 'Static comparison';
      }
      if (captionEl) {
        captionEl.textContent = on ? staticLabel : getVideoLabel();
      }
    };

    speedBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const rate = parseFloat(btn.getAttribute('data-speed') || '1');
        speedBtns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
        if (video) video.playbackRate = rate;
      });
    });

    if (restartBtn && video) {
      restartBtn.addEventListener('click', () => {
        if (showingStatic) setStaticMode(false);
        video.currentTime = 0;
        video.play().catch(() => {});
      });
    }

    if (viewToggleBtn) {
      viewToggleBtn.addEventListener('click', () => setStaticMode(!showingStatic));
    }

    return { setStaticMode };
  }

  // 2. 20s multi-method scene switcher
  const cmpVideo = document.getElementById('cmp-video');
  const cmpCaption = document.getElementById('cmp-caption');
  const cmpMeter = document.getElementById('cmp-meter');
  const scene20Btns = document.querySelectorAll('[data-scene-20]');
  let cmpLabel = 'ClothingStore, 20 s out-and-back return (right: top-view camera path)';

  const cmpCtrl = bindPlayerControls({
    target: 'cmp',
    video: cmpVideo,
    restartBtn: document.getElementById('cmp-restart'),
    viewToggleBtn: document.getElementById('cmp-view-toggle'),
    videoPane: document.getElementById('cmp-video-pane'),
    staticPane: document.getElementById('cmp-static-pane'),
    staticLabel: 'First-visit vs. revisit frame comparison (ClothingStore & ContainerYard)',
    getVideoLabel: () => cmpLabel,
    captionEl: cmpCaption,
  });

  if (cmpVideo) {
    scene20Btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const file = btn.getAttribute('data-scene-20');
        cmpLabel = btn.getAttribute('data-label') || cmpLabel;
        scene20Btns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
        cmpCtrl.setStaticMode(false);
        const src = cmpVideo.querySelector('source');
        if (src) src.setAttribute('src', `./media/${file}`);
        cmpVideo.load();
        cmpVideo.play().catch(() => {});
        if (cmpCaption) cmpCaption.textContent = cmpLabel;
      });
    });

    cmpVideo.addEventListener('timeupdate', () => {
      if (cmpMeter && cmpVideo.duration > 0) {
        const ratio = Math.min(1, Math.max(0, cmpVideo.currentTime / cmpVideo.duration));
        cmpMeter.style.transform = `scaleX(${ratio.toFixed(4)})`;
      }
    });
  }

  // 3. 60s long-horizon scene switcher + speed + static toggle
  const longVideo = document.getElementById('long-video');
  const longCaption = document.getElementById('long-caption');
  const scene60Btns = document.querySelectorAll('[data-scene-60]');
  let longLabel = 'FeudalJapan, 60 s three-pass repeated revisit';
  let longTimeStr = '0.0 s / 60.0 s';

  const longCtrl = bindPlayerControls({
    target: 'long',
    video: longVideo,
    restartBtn: document.getElementById('long-restart'),
    viewToggleBtn: document.getElementById('long-view-toggle'),
    videoPane: document.getElementById('long-video-pane'),
    staticPane: document.getElementById('long-static-pane'),
    staticLabel: 'Repeated revisit at 20 s, 40 s, and 60 s (No memory vs. RayMem)',
    getVideoLabel: () => `${longLabel} · ${longTimeStr}`,
    captionEl: longCaption,
  });

  if (longVideo) {
    longVideo.addEventListener('timeupdate', () => {
      if (longVideo.duration > 0) {
        const t = (longVideo.currentTime / longVideo.duration) * 60;
        longTimeStr = `${t.toFixed(1)} s / 60.0 s`;
        const viewBtn = document.getElementById('long-view-toggle');
        if (longCaption && viewBtn && viewBtn.getAttribute('aria-pressed') === 'false') {
          longCaption.textContent = `${longLabel} · ${longTimeStr}`;
        }
      }
    });

    scene60Btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const file = btn.getAttribute('data-scene-60');
        longLabel = btn.getAttribute('data-label') || longLabel;
        longTimeStr = '0.0 s / 60.0 s';
        scene60Btns.forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
        longCtrl.setStaticMode(false);
        const src = longVideo.querySelector('source');
        if (src) src.setAttribute('src', `./media/${file}`);
        longVideo.load();
        longVideo.play().catch(() => {});
        if (longCaption) longCaption.textContent = `${longLabel} · ${longTimeStr}`;
      });
    });
  }

  // 4. Copy BibTeX
  const copyBtn = document.getElementById('copy-bib');
  const bibText = document.getElementById('bib-text');
  if (copyBtn && bibText) {
    copyBtn.addEventListener('click', () => {
      navigator.clipboard.writeText(bibText.textContent || '').then(() => {
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy citation'; }, 1600);
      }).catch(() => {});
    });
  }
})();
