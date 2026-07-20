/**
 * Concrete Crack Detection Web App Frontend JavaScript
 * Handles Drag & Drop, API inference calls, Grad-CAM visualization, and prediction history.
 */

document.addEventListener('DOMContentLoaded', () => {
  const fileInput = document.getElementById('fileInput');
  const uploadArea = document.getElementById('uploadArea');
  const loadingOverlay = document.getElementById('loadingOverlay');
  
  const resultPlaceholder = document.getElementById('resultPlaceholder');
  const resultContent = document.getElementById('resultContent');
  
  const predictionBadge = document.getElementById('predictionBadge');
  const badgeTitle = document.getElementById('badgeTitle');
  const badgeSub = document.getElementById('badgeSub');
  const confidenceChip = document.getElementById('confidenceChip');
  
  const activeImage = document.getElementById('activeImage');
  const tabRaw = document.getElementById('tabRaw');
  const tabHeatmap = document.getElementById('tabHeatmap');
  const tabOverlay = document.getElementById('tabOverlay');
  
  const metaFilename = document.getElementById('metaFilename');
  const metaResolution = document.getElementById('metaResolution');
  const metaLatency = document.getElementById('metaLatency');
  const metaProb = document.getElementById('metaProb');

  const historyTableBody = document.getElementById('historyTableBody');
  const btnExportCSV = document.getElementById('btnExportCSV');
  const serverLatencyEl = document.getElementById('serverLatency');

  let currentResult = null;
  let predictionHistory = [];

  // 1. Health check server status
  fetch('/api/health')
    .then(res => res.json())
    .then(data => {
      if (data.status === 'online') {
        serverLatencyEl.textContent = 'API Online (Mobile-DenseNet Server)';
      }
    })
    .catch(() => {
      serverLatencyEl.textContent = 'Offline / Connecting...';
    });

  // 2. Drag and Drop events
  uploadArea.addEventListener('click', () => fileInput.click());

  ['dragenter', 'dragover'].forEach(eventName => {
    uploadArea.addEventListener(eventName, (e) => {
      e.preventDefault();
      uploadArea.classList.add('dragover');
    }, false);
  });

  ['dragleave', 'drop'].forEach(eventName => {
    uploadArea.addEventListener(eventName, (e) => {
      e.preventDefault();
      uploadArea.classList.remove('dragover');
    }, false);
  });

  uploadArea.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      processFile(files[0]);
    }
  });

  fileInput.addEventListener('change', (e) => {
    if (fileInput.files.length > 0) {
      processFile(fileInput.files[0]);
    }
  });

  // 3. Process File Upload & API Call
  function processFile(file) {
    if (!file.type.match('image.*')) {
      alert('Mohon pilih file citra yang valid (JPG, PNG, WEBP, BMP).');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);

    showLoading(true);

    fetch('/api/predict', {
      method: 'POST',
      body: formData
    })
    .then(res => {
      if (!res.ok) throw new Error('Gagal memproses prediksi dari server');
      return res.json();
    })
    .then(data => {
      showLoading(false);
      if (data.success) {
        displayResults(data);
      } else {
        alert(data.error || 'Terjadi kesalahan saat menganalisis citra');
      }
    })
    .catch(err => {
      showLoading(false);
      alert('Error: ' + err.message);
    });
  }

  // 4. Sample Gallery Handlers
  window.loadSample = function(sampleType) {
    const samplePath = sampleType === 'crack' 
      ? '/static/samples/sample_crack.png' 
      : '/static/samples/sample_normal.png';

    fetch(samplePath)
      .then(res => res.blob())
      .then(blob => {
        const file = new File([blob], `sample_${sampleType}.png`, { type: 'image/png' });
        processFile(file);
      })
      .catch(err => alert('Gagal memuat citra sampel: ' + err.message));
  };

  // 5. Display Prediction Results
  function displayResults(data) {
    currentResult = data;
    resultPlaceholder.style.display = 'none';
    resultContent.style.display = 'block';

    // Badge styling
    predictionBadge.className = 'prediction-badge ' + (data.is_crack ? 'crack' : 'normal');
    badgeTitle.textContent = data.prediction_label;
    badgeSub.textContent = data.is_crack 
      ? 'Retakan terdeteksi pada permukaan beton' 
      : 'Permukaan beton terdeteksi normal & aman';
    confidenceChip.textContent = `${data.confidence_percent}%`;

    // Set Default Active View to Overlay Heatmap
    switchTab('overlay');

    // Metadata
    metaFilename.textContent = data.filename;
    metaResolution.textContent = data.resolution;
    metaLatency.textContent = `${data.inference_time_ms} ms`;
    metaProb.textContent = data.probability_crack;

    // Add to history
    addToHistory(data);
  }

  // 6. Tab Switching for Grad-CAM Views
  function switchTab(viewType) {
    if (!currentResult) return;

    [tabRaw, tabHeatmap, tabOverlay].forEach(tab => tab.classList.remove('active'));

    if (viewType === 'raw') {
      tabRaw.classList.add('active');
      activeImage.src = currentResult.raw_image;
    } else if (viewType === 'heatmap') {
      tabHeatmap.classList.add('active');
      activeImage.src = currentResult.heatmap_image;
    } else {
      tabOverlay.classList.add('active');
      activeImage.src = currentResult.overlay_image;
    }
  }

  tabRaw.addEventListener('click', () => switchTab('raw'));
  tabHeatmap.addEventListener('click', () => switchTab('heatmap'));
  tabOverlay.addEventListener('click', () => switchTab('overlay'));

  // 7. Loading Overlay Helper
  function showLoading(state) {
    loadingOverlay.style.display = state ? 'flex' : 'none';
  }

  // 8. History Management
  function addToHistory(data) {
    predictionHistory.unshift(data);
    renderHistory();
  }

  function renderHistory() {
    historyTableBody.innerHTML = '';
    predictionHistory.forEach((item, index) => {
      const tr = document.createElement('tr');
      const badgeClass = item.is_crack ? 'color: #fca5a5; font-weight:600;' : 'color: #6ee7b7; font-weight:600;';
      tr.innerHTML = `
        <td>#${predictionHistory.length - index}</td>
        <td>${item.filename}</td>
        <td style="${badgeClass}">${item.prediction_label}</td>
        <td>${item.confidence_percent}%</td>
        <td>${item.inference_time_ms} ms</td>
      `;
      historyTableBody.appendChild(tr);
    });
  }

  // 9. Export CSV History
  btnExportCSV.addEventListener('click', () => {
    if (predictionHistory.length === 0) {
      alert('Belum ada riwayat pengujian untuk diekspor.');
      return;
    }

    let csvContent = "data:text/csv;charset=utf-8,No,Filename,Prediksi,Confidence(%),Probabilitas_Crack,Waktu_Inferensi(ms)\n";
    predictionHistory.forEach((item, index) => {
      csvContent += `${index + 1},"${item.filename}","${item.prediction_label}",${item.confidence_percent},${item.probability_crack},${item.inference_time_ms}\n`;
    });

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `Laporan_Deteksi_Retakan_Beton_${Date.now()}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  });
});
