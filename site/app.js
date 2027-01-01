// name: [bin colour, text colour, what to do with it]
const BINS = {
  battery: ['#d8321f', '#fff', 'Keep it out of normal bins. Batteries can start fires, so take it to a battery collection point.'],
  biological: ['#2f7d3a', '#fff', 'Food and plant waste. It can be composted.'],
  cardboard: ['#c08a4e', '#161616', 'Flatten it and keep it dry.'],
  clothes: ['#e58ab4', '#161616', 'If it can still be worn, give it away. If not, look for textile recycling.'],
  glass: ['#8fd0c4', '#161616', 'Empty it first. Wrap broken glass before you put it out.'],
  metal: ['#98a4ad', '#161616', 'Empty and rinse cans before recycling.'],
  paper: ['#f7f7f3', '#161616', 'Keep it clean and dry. Greasy paper usually can\'t be recycled.'],
  plastic: ['#1f55d6', '#fff', 'Empty and rinse it. Not every plastic is recycled everywhere.'],
  shoes: ['#5b2e8c', '#fff', 'Tie the pair together. If they can still be worn, give them away.'],
  trash: ['#3d3d3d', '#fff', 'General waste. It usually can\'t be recycled.'],
};
const NAMES = Object.keys(BINS);
const $ = (id) => document.getElementById(id);
const percent = (v) => (v > 0 && v < 0.01 ? '<1%' : `${Math.round(v * 100)}%`);
const title = (s) => s[0].toUpperCase() + s.slice(1);

function paint(el, name) {
  el.style.setProperty('--bin', BINS[name][0]);
  el.style.setProperty('--ink', BINS[name][1]);
}

const bins = Object.fromEntries(NAMES.map((name, n) => {
  const li = document.createElement('li');
  li.className = 'bin';
  li.style.setProperty('--n', n);
  paint(li, name);
  li.innerHTML = `<b>${name}</b><i></i>`;
  $('bins').append(li);
  return [name, li];
}));

function empty() {
  $('bins').classList.remove('sorted');
  for (const li of Object.values(bins)) {
    li.classList.remove('open');
    li.style.setProperty('--share', 0.1);
    li.querySelector('i').textContent = '';
    li.querySelector('img')?.remove();
  }
}

function show(scores, url) {
  const [[first, p], [second, q]] = Object.entries(scores).sort((a, b) => b[1] - a[1]);
  for (const name of NAMES) {
    // A small floor keeps every bin readable; the rest of the width is the real probability.
    bins[name].style.setProperty('--share', 0.03 + scores[name]);
    bins[name].querySelector('i').textContent = percent(scores[name]);
  }
  const img = new Image();
  img.src = url;
  img.alt = 'Your photo';
  bins[first].classList.add('open');
  $('bins').classList.add('sorted');
  bins[first].append(img);
  $('answer').textContent = p >= 0.6
    ? `${title(first)}, ${percent(p)} sure. ${BINS[first][2]}`
    : `Not sure. It could be ${first} (${percent(p)}) or ${second} (${percent(q)}). Try a closer photo on a plain background.`;
}

// Shrinks the photo here, so uploads are quick and location data never leaves the device.
async function shrink(blob) {
  let picture;
  try {
    picture = await createImageBitmap(blob);
  } catch {
    throw new Error('That file can\'t be opened as a photo. Use a JPG, PNG or WebP.');
  }
  const scale = Math.min(1, 1024 / Math.max(picture.width, picture.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(picture.width * scale));
  canvas.height = Math.max(1, Math.round(picture.height * scale));
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(picture, 0, 0, canvas.width, canvas.height);
  return new Promise((done) => canvas.toBlob(done, 'image/jpeg', 0.92));
}

let turn = 0;
let lastUrl;
async function check(getBlob) {
  const mine = ++turn;
  empty();
  $('bins').classList.add('waiting');
  $('answer').textContent = 'Checking the photo.';
  try {
    const photo = await shrink(await getBlob());
    let res;
    try {
      res = await fetch('/api/index', { method: 'POST', body: photo, headers: { 'Content-Type': 'image/jpeg' } });
    } catch {
      throw new Error('No connection. Check your internet and choose the photo again.');
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok || !data.scores) throw new Error(data.error ?? 'The model did not answer. Choose the photo again.');
    if (mine !== turn) return;
    if (lastUrl) URL.revokeObjectURL(lastUrl);
    lastUrl = URL.createObjectURL(photo);
    show(data.scores, lastUrl);
  } catch (e) {
    if (mine === turn) $('answer').textContent = e.message;
  } finally {
    if (mine === turn) $('bins').classList.remove('waiting');
  }
}

for (const id of ['file', 'camera']) {
  $(id).addEventListener('change', (e) => {
    const [file] = e.target.files;
    if (file) check(async () => file);
    e.target.value = '';
  });
}
for (const button of document.querySelectorAll('[data-sample]')) {
  button.addEventListener('click', () => check(async () => (await fetch(`samples/${button.dataset.sample}.jpg`)).blob()));
}
const yard = $('yard');
yard.addEventListener('dragover', (e) => { e.preventDefault(); yard.classList.add('over'); });
yard.addEventListener('dragleave', (e) => { if (!yard.contains(e.relatedTarget)) yard.classList.remove('over'); });
yard.addEventListener('drop', (e) => {
  e.preventDefault();
  yard.classList.remove('over');
  const [file] = e.dataTransfer.files;
  if (file) check(async () => file);
});

async function record() {
  const res = await fetch('results.json');
  if (!res.ok) return;
  const { classes, confusion, test_accuracy: accuracy, test_photos: photos } = await res.json();
  $('score').textContent = `Right on ${accuracy.toFixed(1)}% of new photos`;
  $('score-note').textContent = `The model was tested on ${photos.toLocaleString('en')} photos it had never seen. Each row is one kind of waste. The colours show which bins its photos went into, so a row in one solid colour means no mistakes.`;
  classes.forEach((name, i) => {
    const total = confusion[i].reduce((a, b) => a + b, 0);
    const li = document.createElement('li');
    li.innerHTML = `<b>${name}</b><div role="img"></div><em>${Math.round(100 * confusion[i][i] / total)}%</em>`;
    const bar = li.querySelector('div');
    const went = classes.map((to, j) => [to, confusion[i][j]]).filter(([, n]) => n)
      .sort((a, b) => (b[0] === name) - (a[0] === name) || b[1] - a[1]);
    bar.setAttribute('aria-label', went.map(([to, n]) => `${n} went to ${to}`).join(', '));
    for (const [to, n] of went) {
      const part = document.createElement('span');
      part.style.setProperty('--share', n / total);
      part.title = `${n} of ${total} went to ${to}`;
      paint(part, to);
      bar.append(part);
    }
    $('runs').append(li);
  });
  $('record').hidden = false;
}
record().catch(() => {});
fetch('/api/index').catch(() => {});
