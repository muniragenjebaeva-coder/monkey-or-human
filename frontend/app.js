const $ = (id) => document.getElementById(id);
const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
const MAX_BYTES = 8 * 1024 * 1024;
const FALLBACK_NAMES = ['human', 'monkey'];

const fileInput = $('file');
const preview = $('preview');
const analyzeButton = $('analyze');
const statusLine = $('status');
const dropzone = $('dropzone');
const video = $('video');
const captureButton = $('capture');
const emptyPanel = $('empty');

let selectedFile = null;
let cameraStream = null;
let previewUrl = null;

function setStatus(message) { statusLine.textContent = message; }

function clearPreviewUrl() {
  if (previewUrl) { URL.revokeObjectURL(previewUrl); previewUrl = null; }
}

function stopCamera() {
  if (!cameraStream) return;
  cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
  video.srcObject = null;
  video.hidden = true;
  captureButton.hidden = true;
}

function setFile(candidate) {
  if (!candidate) return;
  if (!ALLOWED_TYPES.includes(candidate.type)) {
    setStatus('JPG, PNG yoki WEBP fayl tanlang.');
    return;
  }
  if (candidate.size > MAX_BYTES) {
    setStatus('Fayl 8 MB dan kichik bo‘lishi kerak.');
    return;
  }
  selectedFile = candidate;
  clearPreviewUrl();
  previewUrl = URL.createObjectURL(candidate);
  preview.src = previewUrl;
  preview.hidden = false;
  emptyPanel.hidden = true;
  analyzeButton.disabled = false;
  setStatus('Rasm tayyor. Tekshirishni boshlang.');
  $('results').hidden = true;
}

$('choose').onclick = () => fileInput.click();
fileInput.onchange = (event) => setFile(event.target.files[0]);

dropzone.ondragover = (event) => { event.preventDefault(); dropzone.classList.add('drag'); };
dropzone.ondragleave = () => dropzone.classList.remove('drag');
dropzone.ondrop = (event) => {
  event.preventDefault();
  dropzone.classList.remove('drag');
  setFile(event.dataTransfer.files[0]);
};

$('cameraBtn').onclick = async () => {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setStatus('Kamera brauzerda faqat HTTPS yoki localhost manzilida ishlaydi.');
    return;
  }
  try {
    stopCamera();
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user' } });
    video.srcObject = cameraStream;
    video.hidden = false;
    captureButton.hidden = false;
    emptyPanel.hidden = true;
    preview.hidden = true;
    setStatus('Kamera ochildi. Rasmga oling.');
  } catch (error) {
    stopCamera();
    setStatus('Kameraga ruxsat berilmadi.');
  }
};

captureButton.onclick = () => {
  if (!cameraStream) return;
  const canvas = $('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (!blob) { setStatus('Rasmga olish amalga oshmadi.'); return; }
    stopCamera();
    setFile(new File([blob], 'camera.jpg', { type: 'image/jpeg' }));
  }, 'image/jpeg', 0.92);
};

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') stopCamera();
});
window.addEventListener('pagehide', () => { stopCamera(); clearPreviewUrl(); });

function drawMatrix(canvas, matrix, mode = 'gray') {
  if (!Array.isArray(matrix) || matrix.length === 0) return;
  const context = canvas.getContext('2d');
  const height = matrix.length;
  const width = matrix[0].length;
  const scale = Math.max(2, Math.floor(320 / width));
  canvas.width = width * scale;
  canvas.height = height * scale;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const value = Number(matrix[y][x]);
      context.fillStyle = mode === 'heat'
        ? `rgb(${Math.round(value)},${Math.round(value * 0.35)},${255 - Math.round(value * 0.6)})`
        : `rgb(${value},${value},${value})`;
      context.fillRect(x * scale, y * scale, scale, scale);
    }
  }
}

function renderProbabilities(probabilities) {
  const container = $('probabilities');
  container.textContent = '';
  Object.keys(probabilities).forEach((label) => {
    const value = Number(probabilities[label]);
    const row = document.createElement('div');
    row.className = 'prob-row';

    const name = document.createElement('span');
    name.textContent = label.toUpperCase();

    const bar = document.createElement('div');
    bar.className = 'bar';
    const fill = document.createElement('span');
    fill.style.width = `${(value * 100).toFixed(1)}%`;
    bar.appendChild(fill);

    const amount = document.createElement('b');
    amount.textContent = `${(value * 100).toFixed(1)}%`;

    row.append(name, bar, amount);
    container.appendChild(row);
  });
}

function formatMetric(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(3) : '—';
}

function renderMetrics(metrics) {
  const container = $('metrics');
  container.textContent = '';
  [['ACCURACY', metrics.accuracy], ['PRECISION', metrics.precision], ['RECALL', metrics.recall],
    ['F1 SCORE', metrics.f1], ['TEST LOSS', metrics.test_loss]].forEach(([label, value]) => {
    const box = document.createElement('div');
    box.className = 'metric';
    const number = document.createElement('b');
    number.textContent = formatMetric(value);
    const caption = document.createElement('span');
    caption.textContent = label;
    box.append(number, caption);
    container.appendChild(box);
  });
}

function renderConfusion(metrics) {
  const container = $('confusion');
  container.textContent = '';
  const names = Array.isArray(metrics.class_names) && metrics.class_names.length === 2
    ? metrics.class_names
    : FALLBACK_NAMES;
  const matrix = Array.isArray(metrics.confusion_matrix) ? metrics.confusion_matrix : null;
  if (!matrix || matrix.length !== 2) {
    container.textContent = 'Training tugagach ko‘rsatiladi.';
    return;
  }
  const table = document.createElement('table');
  const head = document.createElement('tr');
  head.appendChild(document.createElement('th'));
  names.forEach((name) => {
    const cell = document.createElement('th');
    cell.textContent = `Pred ${name}`;
    head.appendChild(cell);
  });
  table.appendChild(head);
  names.forEach((name, rowIndex) => {
    const row = document.createElement('tr');
    const label = document.createElement('th');
    label.textContent = `Actual ${name}`;
    row.appendChild(label);
    matrix[rowIndex].forEach((value) => {
      const cell = document.createElement('td');
      cell.textContent = String(value);
      row.appendChild(cell);
    });
    table.appendChild(row);
  });
  container.appendChild(table);
}

analyzeButton.onclick = async () => {
  if (!selectedFile) return;
  analyzeButton.disabled = true;
  setStatus('CNN rasmni tahlil qilmoqda...');
  try {
    const body = new FormData();
    body.append('file', selectedFile);
    const response = await fetch('/api/predict', { method: 'POST', body });
    let data = null;
    try { data = await response.json(); } catch (error) { data = null; }
    if (!response.ok) {
      const detail = data && typeof data.detail === 'string' ? data.detail : 'Server xatosi. Qayta urinib ko‘ring.';
      throw new Error(detail);
    }
    if (!data || !data.prediction || !data.probabilities) {
      throw new Error('Server noto‘g‘ri javob qaytardi. Qayta urinib ko‘ring.');
    }

    $('results').hidden = false;
    $('prediction').textContent = data.prediction === 'monkey' ? 'MAYMUN' : 'INSON';
    $('confidence').textContent = `Ishonch darajasi: ${(Number(data.confidence) * 100).toFixed(1)}%`;
    renderProbabilities(data.probabilities);

    if (Array.isArray(data.pixels)) drawMatrix($('pixels'), data.pixels);
    if (Array.isArray(data.gradcam)) drawMatrix($('gradcam'), data.gradcam, 'heat');

    const features = $('features');
    features.textContent = '';
    if (Array.isArray(data.feature_maps)) {
      data.feature_maps.forEach((matrix) => {
        const canvas = document.createElement('canvas');
        drawMatrix(canvas, matrix);
        features.appendChild(canvas);
      });
    }

    setStatus(data.warning ? `Tahlil tugadi. ${data.warning}` : 'Tahlil tugadi.');
    $('results').scrollIntoView({ behavior: 'smooth' });
  } catch (error) {
    setStatus(error.message || 'Tahlil amalga oshmadi. Qayta urinib ko‘ring.');
  } finally {
    analyzeButton.disabled = false;
  }
};

async function init() {
  try {
    const response = await fetch('/api/status');
    if (!response.ok) throw new Error('Server javob bermadi.');
    const data = await response.json();
    if (data.model_ready) {
      setStatus('Model tayyor. Rasm yuklang.');
    } else {
      setStatus(data.error || "Model hali o‘qitilmagan. README dagi train buyrug‘ini bajaring.");
    }
    if (data.metrics) {
      renderMetrics(data.metrics);
      renderConfusion(data.metrics);
    }
  } catch (error) {
    setStatus('Serverga ulanib bo‘lmadi.');
  }
}

init();
