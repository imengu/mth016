{
const $ = id => document.getElementById(id);
const el = (ad, sinif, metin) => { const e = document.createElement(ad); if (sinif) e.className = sinif; if (metin != null) e.textContent = metin; return e; };
const yuzde = p => '%' + Math.round(p * 100);
const ondalik = (x, n = 2) => x.toFixed(n).replace('.', ',');
const KARAR = { normal: 'Normal başlık', kararsiz: 'Kararsız', tuzak: 'Tıklama tuzağı' };
const KONULAR = ['Ekonomi', 'Dünya', 'Spor', 'Teknoloji', 'Sağlık', 'Kültür'];
const ILK = {
  baslik: 'Yıldız futbolcudan taraftarı ÇILDIRTAN hareket!',
  metin: 'Takımın forveti, maçın ardından tribünlere giderek formasını bir çocuğa hediye etti.\nKarşılaşma 1-1 berabere bitti. Takım, ligin gelecek haftasında deplasmanda oynayacak.'
};
let ornekler = [], konuSuz = '', turSuz = '', adet = 9, sira = 0, zaman;

/* Tahmin */
function goster(s) {
  const c = $('cikti');
  c.removeAttribute('data-bos');
  c.dataset.karar = s.karar;
  document.querySelector('.giris').dataset.konu = s.konu;
  $('yay').style.strokeDasharray = `${s.skor * 100} 200`;
  $('sayi').textContent = yuzde(s.skor);
  $('karar').textContent = KARAR[s.karar];
  const uyumsuz = s.uyumsuzluk != null && s.uyumsuzluk >= .5 && s.uyumsuzluk >= s.uslup;
  $('aciklama').textContent = uyumsuz ? 'Başlıktaki kelimeler haber metniyle pek örtüşmüyor.'
    : { normal: 'Başlıkta tıklama tuzağı üslubu baskın değil.', kararsiz: 'Skor %50 ile %80 arasında. Kısa başlıklarda sık görülür.', tuzak: 'Üslubu, tıklama tuzağı başlıklara çok benziyor.' }[s.karar];
  $('isaretli').replaceChildren(...s.parcalar.map(p => p.i ? el('mark', '', p.t) : document.createTextNode(p.t)),
    el('small', '', s.isaretler.length ? 'Modelin gördüğü işaretler: ' + s.isaretler.join(', ').toLocaleLowerCase('tr') : 'Belirgin bir clickbait işareti yok'));
  $('uslup').textContent = yuzde(s.uslup); $('uslupRay').style.width = s.uslup * 100 + '%';
  const var_ = s.uyumsuzluk != null;
  $('uyum').textContent = var_ ? yuzde(s.uyumsuzluk) : 'metin yok'; $('uyumRay').style.width = (var_ ? s.uyumsuzluk * 100 : 0) + '%';
  $('konu').textContent = s.konu;
  $('zayif').textContent = s.skorlar[0][1] < 0 ? 'zayıf eşleşme, metin eklersen netleşir' : '';
  const ust = Math.max(...s.skorlar.map(k => Math.abs(k[1])));
  $('konular').replaceChildren(...s.skorlar.map(([ad, d]) => {
    const r = el('div', 'ks'), b = el('div'), i = el('i', d >= 0 ? 'a' : '');
    i.style.width = Math.abs(d) / ust * 50 + '%'; b.append(i);
    const deger = (d >= 0 ? '+' : '−') + ondalik(Math.abs(d));
    r.dataset.ip = `${ad}: ${deger}. Sıfırın sağı konuya yakın, solu uzak.`;
    r.append(el('span', '', ad), b, el('span', '', deger)); return r;
  }));
}
async function incele() {
  const no = ++sira, baslik = $('baslik').value.trim(), metin = $('metin').value;
  if (!baslik) { $('cikti').setAttribute('data-bos', ''); $('cikti').removeAttribute('data-bekle'); $('durum').textContent = ''; return; }
  $('cikti').setAttribute('data-bekle', '');
  const gec = setTimeout(() => { if (no === sira) $('durum').textContent = 'Model uyanıyor…'; }, 1500);
  try {
    const y = await fetch('api/incele', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ baslik, metin }) });
    const s = await y.json();
    if (no !== sira) return;
    if (!y.ok) throw new Error(s.hata);
    goster(s); $('durum').textContent = '';
  } catch (h) {
    if (no === sira) $('durum').textContent = h instanceof TypeError || h instanceof SyntaxError || !h.message ? 'Sonuç alınamadı, yeniden dene.' : h.message;
  } finally { clearTimeout(gec); if (no === sira) $('cikti').removeAttribute('data-bekle'); }
}
const yaz = o => { $('baslik').value = o.baslik; $('metin').value = o.metin; clearTimeout(zaman); incele(); };
for (const id of ['baslik', 'metin']) $(id).addEventListener('input', () => { clearTimeout(zaman); zaman = setTimeout(incele, 400); });
$('baslik').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.isComposing) { e.preventDefault(); clearTimeout(zaman); incele(); } });
$('form').addEventListener('submit', e => e.preventDefault());
$('temizle').addEventListener('click', () => { yaz({ baslik: '', metin: '' }); $('baslik').focus(); });
$('rastgele').addEventListener('click', () => {
  const aday = ornekler.filter(o => o.baslik !== $('baslik').value);
  if (aday.length) yaz(aday[Math.floor(Math.random() * aday.length)]);
});

/* Örnekler */
function suz(kutu, secenekler, sec) {
  $(kutu).replaceChildren(...secenekler.map(([deger, ad], i) => {
    const b = el('button', '', ad); b.type = 'button'; b.setAttribute('aria-pressed', i === 0);
    b.addEventListener('click', () => { for (const x of $(kutu).children) x.setAttribute('aria-pressed', x === b); sec(deger); adet = 9; kartlar(); });
    return b;
  }));
}
function kartlar() {
  const uygun = ornekler.filter(o => (!konuSuz || o.kategori === konuSuz) && (!turSuz || o.tur === turSuz));
  $('kartlar').replaceChildren(...uygun.slice(0, adet).map(o => {
    const k = el('button', 'kart'); k.type = 'button'; k.dataset.konu = o.kategori;
    const st = el('span', 'st'); st.append(el('span', 'hap kt', o.kategori), el('span', '', 'Kurgu örnek'));
    const son = el('span', 'son'), h = el('span', 'hap karar', `${KARAR[o.karar]} ${yuzde(o.skor)}`); h.dataset.karar = o.karar;
    son.append(h); if (o.tahmin !== o.kategori) son.append(el('span', '', `Model konuya ${o.tahmin} dedi`));
    k.append(st, el('strong', '', o.baslik), el('span', 'oz', o.metin.split('\n')[0]), son);
    k.addEventListener('click', () => { yaz(o); $('dene').querySelector('.panel').scrollIntoView({ block: 'center' }); });
    return k;
  }));
  const kalan = uygun.length - adet; $('daha').hidden = kalan <= 0; $('daha').textContent = `Daha fazla göster (${kalan})`;
}
$('daha').addEventListener('click', () => { adet += 12; kartlar(); });

/* Grafikler */
function grafik(kutu, g) {
  const l = el('div', 'lejant');
  g.seriler.forEach((s, i) => { const x = el('span', '', s); x.style.setProperty('--r', `var(--s${i})`); l.append(x); });
  const s = el('div', 'satirlar'); kutu.append(l, s);
  s.append(...g.satirlar.map(r => {
    const sr = el('div', 'sr'), cb = el('div', 'cb');
    r.degerler.forEach((v, i) => {
      const c = el('div', 'cu'), b = el('i'); c.style.setProperty('--r', `var(--s${i})`);
      b.style.width = `calc((100% - 40px)*${v})`; c.dataset.ip = `${r.ad}, ${g.seriler[i]}: ${ondalik(v, 3)}`;
      c.append(b, el('span', '', ondalik(v))); cb.append(c);
    });
    sr.append(el('span', '', r.ad), cb); return sr;
  }));
}
/* Rapordaki "Rastgele" bölmenin testinde yanlış clickbait oranı, normal başlıklar */
const KISA = [['3-4', .78], ['5', .49], ['6', .36], ['7-8', .16], ['9-10', .04], ['11-14', .04], ['15+', .05]];
$('sutunlar').append(...KISA.map(([ad, p]) => {
  const d = el('div'), i = el('i'); i.style.height = p * 200 + 'px'; d.dataset.ip = `${ad} kelimelik normal başlıkların ${yuzde(p)} kadarına clickbait dedi`;
  d.append(el('b', '', yuzde(p)), i, el('span', '', ad)); return d;
}));
addEventListener('pointermove', e => {
  const h = e.target.closest?.('[data-ip]'), t = $('ipucu'); t.hidden = !h; if (!h) return;
  t.textContent = h.dataset.ip;
  t.style.left = Math.min(e.clientX + 14, innerWidth - t.offsetWidth - 8) + 'px'; t.style.top = Math.max(8, e.clientY - t.offsetHeight - 12) + 'px';
});

/* Tema */
$('tema').addEventListener('click', () => {
  const k = document.documentElement, koyu = k.dataset.tema ? k.dataset.tema === 'dark' : matchMedia('(prefers-color-scheme:dark)').matches;
  k.dataset.tema = koyu ? 'light' : 'dark'; try { localStorage.setItem('tema', k.dataset.tema); } catch {}
});

suz('konuSuz', [['', 'Tümü'], ...KONULAR.map(k => [k, k])], d => konuSuz = d);
suz('turSuz', [['', 'Hepsi'], ['normal', 'Normal'], ['tuzak', 'Tıklama tuzağı']], d => turSuz = d);
yaz(ILK);
fetch('api/veri').then(y => { if (!y.ok) throw 0; return y.json(); }).then(v => {
  const n = {}; // konular ve başlık türleri karışık sıralanır
  ornekler = v.ornekler.map(o => ({ ...o, n: n[o.kategori + o.tur] = (n[o.kategori + o.tur] ?? -1) + 1 }))
    .map((o, i) => ({ ...o, a: o.n * 100 + ((KONULAR.indexOf(o.kategori) + (o.tur === 'tuzak' ? 3 : 0)) % 6) * 2 + (o.tur === 'tuzak') }))
    .sort((a, b) => a.a - b.a);
  kartlar();
  for (const k of document.querySelectorAll('[data-g]')) grafik(k, v.sonuclar[k.dataset.g]);
}).catch(() => { $('kartlar').replaceChildren(el('p', '', 'Örnekler yüklenemedi. Sayfayı yenile.')); });
}
