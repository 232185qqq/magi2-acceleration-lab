'use strict';
const el = id => document.getElementById(id);
const zh = document.documentElement.lang === 'zh-CN';
const query = new URLSearchParams(location.search);
const preview = query.get('demo') === '1';
const timecode = s => [Math.floor(s / 60), s % 60].map(v => String(v).padStart(2, '0')).join(':');
const video = el(preview ? 'sample' : 'film');
el(preview ? 'demo' : 'full').hidden = false;
el(preview ? 'short-link' : 'long-link').setAttribute('aria-current', 'page');
video.addEventListener('error', () => { el('error').hidden = false; });
const other = new URL(el('language').href);
function syncLanguage() {
  other.search = preview ? '?demo=1' : '?t=' + Math.floor(video.currentTime || 0);
  el('language').href = other.href;
}
if (preview) {
  syncLanguage();
  video.src = video.dataset.src;
} else {
  const list = el('list');
  const requested = Number(query.get('t'));
  let target = Number.isFinite(requested) && requested > 0 && requested < 590 ? requested : 0;
  other.search = '?t=' + target;
  el('language').href = other.href;
  video.addEventListener('loadedmetadata', () => {
    if (target) video.currentTime = target;
    syncLanguage();
  }, {once:true});
  video.addEventListener('timeupdate', () => { if (video.readyState >= 1) syncLanguage(); });
  video.src = video.dataset.src;
  fetch(list.dataset.src).then(r => {
    if (!r.ok) throw new Error('Chapters');
    return r.json();
  }).then(chapters => {
    let active = -1;
    const controls = chapters.map(({time, title}, i) => {
      const button = document.createElement('button');
      const stamp = document.createElement('span');
      stamp.className = 'time';
      stamp.textContent = timecode(time);
      button.append(stamp, title);
      button.addEventListener('click', () => select(i));
      list.append(button);
      return button;
    });
    function mark(i) {
      if (i === active) return;
      controls[active]?.removeAttribute('aria-current');
      active = i;
      const current = controls[i];
      current.setAttribute('aria-current','true');
      el('title').textContent = chapters[i].title;
      el('count').textContent = (i+1) + ' / ' + chapters.length;
      el('prev').disabled = !i;
      el('next').disabled = i === chapters.length - 1;
      if (current.offsetTop < list.scrollTop || current.offsetTop + current.offsetHeight > list.scrollTop + list.clientHeight)
        list.scrollTop = Math.max(0, current.offsetTop - list.clientHeight / 3);
    }
    function select(i) {
      if (!chapters[i]) return;
      target = chapters[i].time;
      video.currentTime = target;
      mark(i);
      video.play().catch(() => { if (video.error) el('error').hidden = false; });
    }
    const update = () => mark(Math.min(chapters.length-1, Math.floor((video.readyState >= 1 ? video.currentTime : target)/10)));
    video.addEventListener('timeupdate', update);
    update();
    el('prev').onclick = () => select(active - 1);
    el('next').onclick = () => select(active + 1);
    el('r7').onclick = () => select(10);
    const label = el('copy').textContent;
    el('copy').onclick = async () => {
      const url = new URL(location.href);
      url.searchParams.set('t', chapters[active].time);
      try {
        await navigator.clipboard.writeText(url.href);
        el('copy').textContent = zh ? '已复制' : 'Copied';
        setTimeout(() => {el('copy').textContent = label;}, 1800);
      } catch { window.prompt(label, url.href); }
    };
  }).catch(() => { list.textContent = zh ? '章节列表未加载，请刷新页面。' : 'Reload to try loading chapters again.'; });
}
