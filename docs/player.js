'use strict';
const el = id => document.getElementById(id);
const video = document.querySelector('video');
const list = el('list');
const timecode = s => [Math.floor(s / 60), s % 60].map(v => String(v).padStart(2, '0')).join(':');
video.addEventListener('error', () => { el('error').hidden = false; });
fetch('chapters.json').then(r => r.json()).then(chapters => {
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
    video.currentTime = chapters[i].time;
    mark(i);
    video.play().catch(() => { if (video.error) el('error').hidden = false; });
  }
  function start() {
    const t = Number(new URLSearchParams(location.search).get('t'));
    if (Number.isFinite(t) && t > 0 && t < video.duration) video.currentTime = t;
    mark(Math.min(chapters.length-1, Math.floor(video.currentTime/10)));
  }
  video.addEventListener('timeupdate', () => mark(Math.min(chapters.length-1, Math.floor(video.currentTime/10))));
  if (video.readyState >= 1) start();
  else {mark(0); video.addEventListener('loadedmetadata', start, { once:true });}
  el('prev').onclick = () => select(active - 1);
  el('next').onclick = () => select(active + 1);
  el('r7').onclick = () => select(10);
  el('copy').onclick = async () => {
    const url = new URL(location.href);
    url.searchParams.set('t', chapters[active].time);
    try {
      await navigator.clipboard.writeText(url.href);
      el('copy').textContent = '已复制';
      setTimeout(() => {el('copy').textContent = '复制章节链接';}, 1800);
    } catch { window.prompt('复制章节链接', url.href); }
  };
}).catch(() => { list.textContent = '章节列表未加载，请刷新页面。'; });
