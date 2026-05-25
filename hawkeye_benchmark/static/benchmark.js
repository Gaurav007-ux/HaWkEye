/* ══════════════════════════════════════════
   HaWkEye Benchmark — Frontend Logic
   ══════════════════════════════════════════ */

const $ = id => document.getElementById(id);

// ── Tab Switching ──
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-content').forEach(p => p.classList.remove('active'));
        btn.classList.add('active');
        $('panel-' + btn.dataset.tab).classList.add('active');
    });
});

// ── Stress test type buttons ──
let selectedStressType = 'blur';
document.querySelectorAll('.type-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        document.querySelectorAll('.type-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        selectedStressType = btn.dataset.type;
    });
});

// ── Load model info ──
fetch('/api/models').then(r => r.json()).then(data => {
    const chips = $('pipeline-chips');
    const models = [
        ['InsightFace', data.insightface],
        ['YOLOv8', data.yolo_v8],
        ['OSNet', data.osnet !== 'none'],
        ['OpenCV DNN', data.opencv_dnn],
        ['ResNet18', data.resnet18],
    ];
    chips.innerHTML = models.map(([name, ok]) =>
        `<span class="pipe-chip"><span class="dot"></span>${name}</span>`
    ).join('');
    $('device-badge').textContent = data.device.toUpperCase();
});

// ── Upload Zone Helpers ──
function setupDrop(zoneId, fileId, onFile) {
    const zone = $(zoneId);
    const input = $(fileId);
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
    zone.addEventListener('drop', e => {
        e.preventDefault(); zone.classList.remove('dragover');
        if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; onFile(); }
    });
    input.addEventListener('change', onFile);
}

// ── Target file state ──
let targetFile = null;
let crowdFile = null;
let stressFile = null;
let enrolled = false;

function onTargetFile() {
    const f = $('target-file').files[0];
    if (!f) return;
    targetFile = f;
    // Show preview
    const reader = new FileReader();
    reader.onload = e => { $('target-preview').src = e.target.result; };
    reader.readAsDataURL(f);
    $('btn-enroll').disabled = false;
}

function onCrowdFile() {
    crowdFile = $('crowd-file').files[0];
    $('btn-search').disabled = !(crowdFile && enrolled);
}

function onStressFile() {
    stressFile = $('stress-file').files[0];
    $('btn-stress').disabled = !(stressFile && enrolled);
}

setupDrop('target-drop', 'target-file', onTargetFile);
setupDrop('crowd-drop', 'crowd-file', onCrowdFile);
setupDrop('stress-drop', 'stress-file', onStressFile);

// ── Slider labels ──
$('threshold').addEventListener('input', e => $('thresh-val').textContent = e.target.value + '%');
$('blur').addEventListener('input', e => $('blur-val').textContent = e.target.value);
$('noise').addEventListener('input', e => $('noise-val').textContent = e.target.value);
$('scale').addEventListener('input', e => $('scale-val').textContent = e.target.value + '%');
$('stress-threshold').addEventListener('input', e => $('stress-thresh-val').textContent = e.target.value + '%');

// ── Enroll Target ──
$('btn-enroll').addEventListener('click', async () => {
    const name = $('target-name').value.trim();
    if (!name || !targetFile) return alert('Enter name and select a photo');

    $('btn-enroll').disabled = true;
    $('btn-enroll').innerHTML = '<div class="spinner" style="width:16px;height:16px;border-width:2px"></div> Enrolling...';

    const fd = new FormData();
    fd.append('name', name);
    fd.append('file', targetFile);

    try {
        const res = await fetch('/api/enroll', { method: 'POST', body: fd });
        const data = await res.json();
        if (!data.success) throw new Error(data.error);

        enrolled = true;
        $('enroll-info').classList.remove('hidden');
        $('t-name').textContent = data.name;
        $('t-faces').textContent = data.face_count;
        $('t-embs').textContent = data.embedding_count;
        $('t-appear').textContent = data.appear_count;
        $('t-status').textContent = 'Enrolled';
        $('target-drop').classList.add('hidden');
        $('enroll-form').classList.add('hidden');

        // Enable search buttons
        if (crowdFile) $('btn-search').disabled = false;
        if (stressFile) $('btn-stress').disabled = false;
    } catch (err) {
        alert('Enrollment failed: ' + err.message);
        $('btn-enroll').disabled = false;
    }
    $('btn-enroll').innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg> Enroll Target';
});

// ── Crowd Search ──
let allResultImage = '';

$('btn-search').addEventListener('click', async () => {
    if (!crowdFile || !enrolled) return;

    $('btn-search').disabled = true;
    $('processing').classList.remove('hidden');
    $('results-section').classList.add('hidden');

    const fd = new FormData();
    fd.append('file', crowdFile);
    fd.append('threshold', $('threshold').value);
    fd.append('blur', $('blur').value);
    fd.append('noise', $('noise').value);
    fd.append('scale', $('scale').value);

    try {
        const res = await fetch('/api/search', { method: 'POST', body: fd });
        const data = await res.json();
        if (!data.success) throw new Error(data.error);
        displayResults(data);
    } catch (err) {
        alert('Search failed: ' + err.message);
    }

    $('processing').classList.add('hidden');
    $('btn-search').disabled = false;
});

function displayResults(data) {
    const m = data.metrics;
    $('m-persons').textContent = m.yolo_persons;
    $('m-matched').textContent = m.matched;
    $('m-fused').textContent = m.best_fused.toFixed(1) + '%';
    $('m-time').textContent = m.elapsed_ms + 'ms';

    allResultImage = 'data:image/jpeg;base64,' + data.result_image;
    $('result-img').src = allResultImage;

    // Detection list
    const list = $('detections-list');
    list.innerHTML = '';
    data.detections.forEach((det, i) => {
        const card = document.createElement('div');
        card.className = 'det-card' + (det.is_match ? ' match' : ' nomatch');
        const color = det.is_match ? 'var(--green)' : 'var(--red)';
        const pct = Math.min(100, det.fused_score);
        card.innerHTML = `
            <div class="det-header">
                <span class="det-name ${det.is_match ? 'matched' : ''}">${det.label}</span>
                <span class="det-badge ${det.is_match ? 'high' : 'low'}">${det.fused_score.toFixed(1)}%</span>
            </div>
            <div class="det-scores">
                <span>Face: ${det.face_score.toFixed(1)}%</span>
                <span>Appear: ${det.appear_score.toFixed(1)}%</span>
                <span>${det.face_detected ? '👁 Face' : '⚠ No Face'}</span>
            </div>
            <div class="det-bar"><div class="det-bar-fill" style="width:${pct}%;background:${color}"></div></div>
        `;

        // Click to highlight
        card.addEventListener('click', async () => {
            const wasActive = card.classList.contains('active');
            list.querySelectorAll('.det-card').forEach(c => c.classList.remove('active'));

            if (wasActive) {
                $('result-img').src = allResultImage;
            } else {
                card.classList.add('active');
                try {
                    const r = await fetch('/api/highlight', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ index: i })
                    });
                    const d = await r.json();
                    if (d.success) $('result-img').src = 'data:image/jpeg;base64,' + d.result_image;
                } catch(e) {}
            }
        });

        list.appendChild(card);
    });

    $('results-section').classList.remove('hidden');
}

// Show All button
$('btn-show-all').addEventListener('click', () => {
    $('result-img').src = allResultImage;
    $('detections-list').querySelectorAll('.det-card').forEach(c => c.classList.remove('active'));
});

// ── Stress Test ──
$('btn-stress').addEventListener('click', async () => {
    if (!stressFile || !enrolled) return;

    $('btn-stress').disabled = true;
    $('stress-processing').classList.remove('hidden');
    $('stress-results').classList.add('hidden');

    const fd = new FormData();
    fd.append('file', stressFile);
    fd.append('threshold', $('stress-threshold').value);
    fd.append('test_type', selectedStressType);

    try {
        const res = await fetch('/api/stress_test', { method: 'POST', body: fd });
        const data = await res.json();
        if (!data.success) throw new Error(data.error);
        displayStressResults(data);
    } catch (err) {
        alert('Stress test failed: ' + err.message);
    }

    $('stress-processing').classList.add('hidden');
    $('btn-stress').disabled = false;
});

function displayStressResults(data) {
    const s = data.summary;
    const typeLabels = { blur: 'Gaussian Blur', noise: 'Gaussian Noise', resolution: 'Resolution Downscale', combined: 'Combined Degradation' };
    $('stress-type-label').textContent = typeLabels[data.test_type] || data.test_type;

    $('ss-accuracy').textContent = s.accuracy_pct + '%';
    $('ss-confidence').textContent = s.avg_confidence.toFixed(1) + '%';
    $('ss-precision').textContent = '±' + s.score_std_dev.toFixed(1);
    $('ss-breakpoint').textContent = s.breakdown_point;

    // Draw chart
    drawChart(data.results);

    // Image grid
    const grid = $('stress-grid');
    grid.innerHTML = '';
    data.results.forEach(r => {
        const item = document.createElement('div');
        item.className = 'stress-item ' + (r.matched > 0 ? 'pass' : 'fail');
        item.innerHTML = `
            <img src="data:image/jpeg;base64,${r.image}" alt="${r.label}">
            <div class="stress-item-info">
                <div class="stress-item-label">${r.label}</div>
                <div class="stress-item-stats">
                    <span>${r.matched > 0 ? '✅ PASS' : '❌ FAIL'}</span>
                    <span>Score: ${r.best_score.toFixed(1)}%</span>
                    <span>Persons: ${r.total}</span>
                </div>
            </div>
        `;
        grid.appendChild(item);
    });

    $('stress-results').classList.remove('hidden');
}

// ── Simple Canvas Chart ──
function drawChart(results) {
    const canvas = $('stress-chart');
    canvas.width = canvas.parentElement.clientWidth - 40;
    canvas.height = 200;
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    const pad = { t: 20, r: 20, b: 40, l: 50 };
    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;

    ctx.clearRect(0, 0, W, H);

    // Grid
    ctx.strokeStyle = 'rgba(255,255,255,0.05)';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
        const y = pad.t + (plotH / 4) * i;
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
        ctx.fillStyle = '#64748b'; ctx.font = '10px JetBrains Mono';
        ctx.textAlign = 'right';
        ctx.fillText((100 - i * 25) + '%', pad.l - 8, y + 4);
    }

    if (results.length === 0) return;

    const n = results.length;
    const barW = Math.min(40, plotW / n - 4);

    results.forEach((r, i) => {
        const x = pad.l + (plotW / n) * i + (plotW / n - barW) / 2;
        const val = Math.min(100, r.best_score);
        const barH = (val / 100) * plotH;
        const y = pad.t + plotH - barH;

        // Gradient bar
        const grad = ctx.createLinearGradient(x, y, x, pad.t + plotH);
        if (r.matched > 0) {
            grad.addColorStop(0, '#06d6a0');
            grad.addColorStop(1, '#10b981');
        } else {
            grad.addColorStop(0, '#ef4444');
            grad.addColorStop(1, '#991b1b');
        }
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, [4, 4, 0, 0]);
        ctx.fill();

        // Value on top
        ctx.fillStyle = '#e8ecf4'; ctx.font = 'bold 10px JetBrains Mono';
        ctx.textAlign = 'center';
        ctx.fillText(val.toFixed(0) + '%', x + barW / 2, y - 5);

        // Label
        ctx.fillStyle = '#64748b'; ctx.font = '10px Inter';
        ctx.fillText(String(r.label).substring(0, 10), x + barW / 2, H - pad.b + 16);
    });

    // Threshold line
    const threshY = pad.t + plotH - (parseInt($('stress-threshold').value) / 100 * plotH);
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = '#fb923c';
    ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(pad.l, threshY); ctx.lineTo(W - pad.r, threshY); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#fb923c'; ctx.font = '10px JetBrains Mono';
    ctx.textAlign = 'left';
    ctx.fillText('Threshold', W - pad.r - 55, threshY - 5);
}
