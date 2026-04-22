let model = null;
let catFiles = [];
let dogFiles = [];
let testImageTensor = null;
let testImageFile = null;
let chartInstances = {};
let trainingHistory = { loss: [], acc: [], val_loss: [], val_acc: [] };
let validationResults = { yTrue: [], yPred: [] };
let predictionLogs = [];
let currentVisualizationTimer = null;
let lastPrediction = { catProb: 0, dogProb: 0 };
let feedbackGiven = false;

const catInput = document.getElementById('catImages');
const dogInput = document.getElementById('dogImages');
const catCount = document.getElementById('catCount');
const dogCount = document.getElementById('dogCount');
const trainBtn = document.getElementById('trainBtn');
const predictBtn = document.getElementById('predictBtn');
const testInput = document.getElementById('testImage');
const previewContainer = document.getElementById('previewContainer');
const previewImg = document.getElementById('previewImage');
const progressDiv = document.getElementById('trainingProgress');
const progressFill = document.getElementById('progressFill');
const progressPercent = document.getElementById('progressPercent');
const progressText = document.getElementById('progressText');
const backendSpan = document.getElementById('backendText');
const archSummary = document.getElementById('archSummary');
const networkViz = document.getElementById('networkViz');
const connectionsSvg = document.getElementById('connectionsSvg');
const clearBtn = document.getElementById('clearDataBtn');
const replayVizBtn = document.getElementById('replayVizBtn');
const clearLogsBtn = document.getElementById('clearLogsBtn');
const analyzeDatasetBtn = document.getElementById('analyzeDatasetBtn');
const logsContainer = document.getElementById('logsContainer');
const notesContent = document.getElementById('notesContent');
const analyzerProgress = document.getElementById('analyzerProgress');
const analyzerFill = document.getElementById('analyzerFill');
const analyzerStatus = document.getElementById('analyzerStatus');

const predictionResult = document.getElementById('predictionResult');
const predClass = document.getElementById('predictionClass');
const catBar = document.getElementById('catBar');
const dogBar = document.getElementById('dogBar');
const catPercent = document.getElementById('catPercent');
const dogPercent = document.getElementById('dogPercent');
const feedbackCorrect = document.getElementById('feedbackCorrect');
const feedbackIncorrect = document.getElementById('feedbackIncorrect');

const valAccEl = document.getElementById('valAcc');
const valPrecEl = document.getElementById('valPrec');
const valRecallEl = document.getElementById('valRecall');
const valF1El = document.getElementById('valF1');

let impactChart = null;

const detailedExplanations = {
  'Loading images': 'Each image is resized to 128x128 pixels and normalized so pixel values range from 0 to 1. This standardization helps the neural network learn more effectively.',
  'Shuffling data': 'Shuffling prevents the model from learning the order of the training examples, which could introduce bias.',
  'CNN architecture': 'Convolutional layers detect patterns like edges and textures. Max‑pooling reduces spatial dimensions. Dense layers combine features for final classification. Dropout prevents overfitting.',
  'Training': 'During each epoch, the model sees all training samples once. Loss measures prediction error; accuracy shows correct classifications. Validation data monitors generalization.',
  'Prediction': 'The image passes through all layers. Activations in hidden layers represent learned features. Output layer gives probabilities for cat and dog.',
  'Validation metrics': 'Precision: proportion of predicted cats that are actually cats. Recall: proportion of actual cats correctly identified. F1 is their harmonic mean.'
};

function addNote(message, topic = null) {
  const placeholder = notesContent.querySelector('.note-placeholder');
  if (placeholder) placeholder.remove();
  const noteDiv = document.createElement('div');
  noteDiv.className = 'note-item';
  const headerSpan = document.createElement('span');
  headerSpan.innerHTML = message;
  if (topic && detailedExplanations[topic]) {
    headerSpan.innerHTML += ' <i class="fas fa-chevron-right"></i>';
    const detailDiv = document.createElement('div');
    detailDiv.className = 'note-detail';
    detailDiv.textContent = detailedExplanations[topic];
    noteDiv.appendChild(headerSpan);
    noteDiv.appendChild(detailDiv);
    noteDiv.addEventListener('click', (e) => {
      e.stopPropagation();
      noteDiv.classList.toggle('expanded');
    });
  } else {
    noteDiv.appendChild(headerSpan);
  }
  notesContent.appendChild(noteDiv);
  notesContent.scrollTop = notesContent.scrollHeight;
}

function clearNotes() {
  notesContent.innerHTML = '<div class="note-placeholder"><i class="fas fa-lightbulb"></i><p>Notes will appear here explaining each step!</p></div>';
}

async function setupBackend() {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
    const backend = tf.getBackend();
    if (backend === 'webgl') {
      backendSpan.innerHTML = '<i class="fas fa-microchip"></i> WEBGL (GPU)';
      backendSpan.style.color = '#10b981';
    } else {
      backendSpan.textContent = backend.toUpperCase();
    }
  } catch (e) {
    backendSpan.innerHTML = '<i class="fas fa-microchip"></i> CPU (slow)';
    backendSpan.style.color = '#f59e0b';
  }
}
setupBackend();

function initCharts() {
  const lossCtx = document.getElementById('lossChart').getContext('2d');
  chartInstances.loss = new Chart(lossCtx, {
    type: 'line', data: { labels: [], datasets: [
      { label: 'Training Loss', borderColor: '#f87171', data: [], tension: 0.2 },
      { label: 'Validation Loss', borderColor: '#fbbf24', data: [], tension: 0.2 }
    ]},
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: '#cbd5e1' } } } }
  });
  const accCtx = document.getElementById('accuracyChart').getContext('2d');
  chartInstances.acc = new Chart(accCtx, {
    type: 'line', data: { labels: [], datasets: [
      { label: 'Training Accuracy', borderColor: '#4ade80', data: [], tension: 0.2 },
      { label: 'Validation Accuracy', borderColor: '#60a5fa', data: [], tension: 0.2 }
    ]},
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: '#cbd5e1' } } }, scales: { y: { min:0, max:100 } } }
  });
  const cmCtx = document.getElementById('confusionMatrix').getContext('2d');
  chartInstances.cm = new Chart(cmCtx, {
    type: 'bar', data: { labels: ['Cat', 'Dog'], datasets: [] },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }
  });
  const impactCtx = document.getElementById('datasetImpactChart').getContext('2d');
  impactChart = new Chart(impactCtx, {
    type: 'line', data: { labels: [], datasets: [
      { label: 'Validation Accuracy (%)', borderColor: '#34d399', data: [], tension: 0.2 }
    ]},
    options: { responsive: true, maintainAspectRatio: false, scales: { x: { title: { display: true, text: 'Training Samples' } } } }
  });
}
initCharts();

catInput.addEventListener('change', (e) => { catFiles = Array.from(e.target.files); catCount.textContent = catFiles.length; checkTrainReady(); });
dogInput.addEventListener('change', (e) => { dogFiles = Array.from(e.target.files); dogCount.textContent = dogFiles.length; checkTrainReady(); });
testInput.addEventListener('change', handleTestImage);

function checkTrainReady() {
  trainBtn.disabled = !(catFiles.length > 0 && dogFiles.length > 0);
  analyzeDatasetBtn.disabled = trainBtn.disabled;
}

async function handleTestImage(e) {
  const file = e.target.files[0];
  if (!file) return;
  testImageFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImg.src = ev.target.result;
    previewContainer.style.display = 'block';
  };
  reader.readAsDataURL(file);
  if (testImageTensor) testImageTensor.dispose();
  testImageTensor = await preprocessImageFile(file);
  predictBtn.disabled = !model;
  feedbackGiven = false;
  feedbackCorrect.disabled = false;
  feedbackIncorrect.disabled = false;
}

async function preprocessImageFile(file) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const tensor = tf.tidy(() => {
        const t = tf.browser.fromPixels(img);
        const resized = tf.image.resizeBilinear(t, [128, 128]);
        return resized.div(255.0).expandDims(0);
      });
      resolve(tensor);
    };
    img.src = URL.createObjectURL(file);
  });
}

function createModel() {
  const m = tf.sequential();
  m.add(tf.layers.conv2d({ inputShape: [128,128,3], filters: 32, kernelSize: 3, activation: 'relu' }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, activation: 'relu' }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.conv2d({ filters: 128, kernelSize: 3, activation: 'relu', name: 'conv_features' }));
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.flatten());
  m.add(tf.layers.dense({ units: 128, activation: 'relu', name: 'hidden1' }));
  m.add(tf.layers.dropout({ rate: 0.5 }));
  m.add(tf.layers.dense({ units: 64, activation: 'relu', name: 'hidden2' }));
  m.add(tf.layers.dense({ units: 2, activation: 'softmax' }));
  m.compile({ optimizer: tf.train.adam(0.001), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
  return m;
}

function createShuffledIndicesTensor(numSamples) {
  const random = tf.randomUniform([numSamples]);
  const { indices } = tf.topk(random, numSamples);
  random.dispose();
  return indices;
}

trainBtn.addEventListener('click', async () => {
  progressDiv.style.display = 'block';
  clearNotes();
  addNote('🚀 Starting training process', 'Loading images');
  progressFill.style.width = '5%';
  progressPercent.textContent = '5%';
  
  try {
    const catTensors = [], dogTensors = [];
    for (let i=0; i<catFiles.length; i++) {
      catTensors.push(await preprocessImageFile(catFiles[i]));
      const pct = 5 + (i/catFiles.length)*20;
      progressFill.style.width = `${pct}%`;
      progressPercent.textContent = `${Math.round(pct)}%`;
      await tf.nextFrame();
    }
    for (let i=0; i<dogFiles.length; i++) {
      dogTensors.push(await preprocessImageFile(dogFiles[i]));
      const pct = 25 + (i/dogFiles.length)*20;
      progressFill.style.width = `${pct}%`;
      progressPercent.textContent = `${Math.round(pct)}%`;
      await tf.nextFrame();
    }
    addNote(`✅ Loaded ${catFiles.length} cat and ${dogFiles.length} dog images.`);
    
    const xs = tf.concat([...catTensors, ...dogTensors], 0);
    const catLabels = tf.tile(tf.tensor2d([[1,0]]), [catTensors.length, 1]);
    const dogLabels = tf.tile(tf.tensor2d([[0,1]]), [dogTensors.length, 1]);
    const ys = tf.concat([catLabels, dogLabels], 0);
    
    const indicesTensor = createShuffledIndicesTensor(xs.shape[0]);
    const xsShuffled = xs.gather(indicesTensor);
    const ysShuffled = ys.gather(indicesTensor);
    indicesTensor.dispose();
    xs.dispose(); ys.dispose();
    
    addNote('🔀 Data shuffled', 'Shuffling data');
    
    const splitIdx = Math.floor(xsShuffled.shape[0] * 0.8);
    const trainXs = xsShuffled.slice([0,0,0,0], [splitIdx, -1, -1, -1]);
    const trainYs = ysShuffled.slice([0,0], [splitIdx, -1]);
    const valXs = xsShuffled.slice([splitIdx,0,0,0], [-1, -1, -1, -1]);
    const valYs = ysShuffled.slice([splitIdx,0], [-1, -1]);
    
    model = createModel();
    archSummary.textContent = `CNN Architecture: 3 Conv → 2 Dense → Output | ${model.countParams().toLocaleString()} parameters`;
    addNote('🧠 CNN architecture ready', 'CNN architecture');
    
    trainingHistory = { loss: [], acc: [], val_loss: [], val_acc: [] };
    await model.fit(trainXs, trainYs, {
      epochs: 15, batchSize: 16, validationData: [valXs, valYs],
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          trainingHistory.loss.push(logs.loss);
          trainingHistory.acc.push(logs.acc*100);
          trainingHistory.val_loss.push(logs.val_loss);
          trainingHistory.val_acc.push(logs.val_acc*100);
          updateCharts(epoch+1);
          const prog = 50 + ((epoch+1)/15)*45;
          progressFill.style.width = `${prog}%`;
          progressPercent.textContent = `${Math.round(prog)}%`;
          progressText.textContent = `Epoch ${epoch+1}/15 - loss: ${logs.loss.toFixed(3)} - acc: ${(logs.acc*100).toFixed(1)}%`;
          if (epoch === 0) addNote('📈 First epoch complete – model starts learning simple patterns', 'Training');
          await tf.nextFrame();
        }
      }
    });
    
    const valPred = model.predict(valXs);
    const predClasses = valPred.argMax(-1).dataSync();
    const trueClasses = valYs.argMax(-1).dataSync();
    validationResults.yTrue = Array.from(trueClasses);
    validationResults.yPred = Array.from(predClasses);
    computeMetrics();
    updateConfusionMatrix();
    
    progressText.textContent = '✅ Training complete!';
    predictBtn.disabled = !testImageTensor;
    addNote('🎉 Training finished! Model ready for predictions.', 'Validation metrics');
    
    trainXs.dispose(); trainYs.dispose(); valXs.dispose(); valYs.dispose();
    xsShuffled.dispose(); ysShuffled.dispose();
    catLabels.dispose(); dogLabels.dispose();
    catTensors.forEach(t => t.dispose());
    dogTensors.forEach(t => t.dispose());
  } catch (e) {
    progressText.textContent = `❌ Error: ${e.message}`;
    addNote(`❌ Error: ${e.message}`);
  }
});

function updateCharts(epoch) {
  const labels = Array.from({length: epoch}, (_,i)=>i+1);
  chartInstances.loss.data.labels = labels;
  chartInstances.loss.data.datasets[0].data = trainingHistory.loss;
  chartInstances.loss.data.datasets[1].data = trainingHistory.val_loss;
  chartInstances.loss.update();
  chartInstances.acc.data.labels = labels;
  chartInstances.acc.data.datasets[0].data = trainingHistory.acc;
  chartInstances.acc.data.datasets[1].data = trainingHistory.val_acc;
  chartInstances.acc.update();
}

function computeMetrics() {
  const yTrue = validationResults.yTrue, yPred = validationResults.yPred;
  let tp=0, tn=0, fp=0, fn=0;
  for (let i=0; i<yTrue.length; i++) {
    if (yTrue[i]===0 && yPred[i]===0) tp++;
    else if (yTrue[i]===1 && yPred[i]===1) tn++;
    else if (yTrue[i]===0 && yPred[i]===1) fn++;
    else fp++;
  }
  const acc = (tp+tn)/(tp+tn+fp+fn)||0, prec = tp/(tp+fp)||0, rec = tp/(tp+fn)||0;
  const f1 = 2*prec*rec/(prec+rec)||0;
  valAccEl.textContent = (acc*100).toFixed(1)+'%';
  valPrecEl.textContent = (prec*100).toFixed(1)+'%';
  valRecallEl.textContent = (rec*100).toFixed(1)+'%';
  valF1El.textContent = (f1*100).toFixed(1)+'%';
}

function updateConfusionMatrix() {
  const yTrue = validationResults.yTrue, yPred = validationResults.yPred;
  const matrix = [[0,0],[0,0]];
  for (let i=0; i<yTrue.length; i++) matrix[yTrue[i]][yPred[i]]++;
  chartInstances.cm.data.datasets = [
    { label: 'Cat (True)', data: [matrix[0][0], matrix[0][1]], backgroundColor: '#f87171' },
    { label: 'Dog (True)', data: [matrix[1][0], matrix[1][1]], backgroundColor: '#34d399' }
  ];
  chartInstances.cm.update();
}

predictBtn.addEventListener('click', async () => {
  if (!model || !testImageTensor) return;
  clearNotes();
  addNote('🔮 Prediction started', 'Prediction');
  
  const pred = model.predict(testImageTensor);
  const probs = await pred.data();
  const catProb = probs[0]*100, dogProb = probs[1]*100;
  lastPrediction = { catProb, dogProb };
  feedbackGiven = false;
  feedbackCorrect.disabled = false;
  feedbackIncorrect.disabled = false;
  
  predictionResult.style.display = 'block';
  predClass.textContent = catProb > dogProb ? '🐱 CAT' : '🐶 DOG';
  catBar.style.width = `${catProb}%`; catPercent.textContent = `${catProb.toFixed(1)}%`;
  dogBar.style.width = `${dogProb}%`; dogPercent.textContent = `${dogProb.toFixed(1)}%`;
  
  addNote(`📊 Probabilities: Cat ${catProb.toFixed(1)}%, Dog ${dogProb.toFixed(1)}%`);
  
  logPrediction(catProb, dogProb, null);
  
  const vizTensor = testImageTensor.clone();
  await visualizeActivations(vizTensor);
  vizTensor.dispose();
  
  pred.dispose();
  document.getElementById('visualizationSection').scrollIntoView({ behavior: 'smooth', block: 'center' });
});

function logPrediction(catProb, dogProb, feedback = null) {
  const result = catProb > dogProb ? '🐱 CAT' : '🐶 DOG';
  const confidence = Math.max(catProb, dogProb).toFixed(1);
  const timestamp = new Date().toLocaleTimeString();
  const datasetInfo = `${catFiles.length} cats, ${dogFiles.length} dogs`;
  
  const logEntry = {
    timestamp, result, confidence, catProb: catProb.toFixed(1), dogProb: dogProb.toFixed(1),
    datasetInfo, imageSrc: previewImg.src, feedback
  };
  
  const existingIndex = predictionLogs.findIndex(l => l.imageSrc === logEntry.imageSrc && l.timestamp === logEntry.timestamp);
  if (existingIndex >= 0) predictionLogs[existingIndex] = logEntry;
  else predictionLogs.unshift(logEntry);
  renderLogs();
}

function renderLogs() {
  if (predictionLogs.length === 0) {
    logsContainer.innerHTML = '<p class="empty-logs">No predictions yet.</p>';
    return;
  }
  logsContainer.innerHTML = predictionLogs.map(log => `
    <div class="log-entry">
      <img class="log-thumb" src="${log.imageSrc}" alt="thumb">
      <div class="log-details">
        <div class="log-result">${log.result} <span class="log-confidence">${log.confidence}%</span></div>
        <div class="log-meta">${log.timestamp} · ${log.datasetInfo}</div>
        ${log.feedback ? `<span class="log-feedback ${log.feedback}">${log.feedback === 'correct' ? '✓ Correct' : '✗ Incorrect'}</span>` : ''}
      </div>
    </div>
  `).join('');
}

feedbackCorrect.addEventListener('click', () => {
  if (feedbackGiven || lastPrediction.catProb === undefined) return;
  feedbackGiven = true;
  feedbackCorrect.disabled = true;
  feedbackIncorrect.disabled = true;
  logPrediction(lastPrediction.catProb, lastPrediction.dogProb, 'correct');
  addNote('✅ Feedback recorded: Prediction was correct.');
});

feedbackIncorrect.addEventListener('click', () => {
  if (feedbackGiven || lastPrediction.catProb === undefined) return;
  feedbackGiven = true;
  feedbackCorrect.disabled = true;
  feedbackIncorrect.disabled = true;
  logPrediction(lastPrediction.catProb, lastPrediction.dogProb, 'incorrect');
  addNote('❌ Feedback recorded: Prediction was incorrect.');
});

async function visualizeActivations(tensor) {
  if (currentVisualizationTimer) clearTimeout(currentVisualizationTimer);
  
  buildNetworkViz();
  
  const convLayer = model.getLayer('conv_features');
  const hidden1 = model.getLayer('hidden1');
  const intermediateModel = tf.model({ inputs: model.input, outputs: [convLayer.output, hidden1.output] });
  const [convOut, denseOut] = intermediateModel.predict(tensor);
  const convData = await convOut.data();
  const denseData = await denseOut.data();
  
  const convActivation = [];
  for (let f = 0; f < 8; f++) {
    let sum = 0, count = 0;
    for (let i = f*32; i < (f+1)*32 && i < convData.length; i++) {
      sum += convData[i];
      count++;
    }
    convActivation.push(count ? sum/count : 0);
  }
  const denseActivation = Array.from(denseData.slice(0, 6));
  
  document.querySelectorAll('.node').forEach(n => {
    n.classList.remove('active');
    n.style.width = '48px';
    n.style.height = '48px';
    n.removeAttribute('data-activation');
  });
  
  drawConnections();
  
  const inputNodes = document.querySelectorAll('[data-layer="input"]');
  const convNodes = document.querySelectorAll('[data-layer="conv"]');
  const denseNodes = document.querySelectorAll('[data-layer="dense"]');
  const outputNodes = document.querySelectorAll('[data-layer="output"]');
  
  setTimeout(() => {
    inputNodes.forEach((n, i) => {
      setTimeout(() => n.classList.add('active'), i*60);
    });
    addNote('💡 Input layer: 128x128x3 raw pixel values after normalization.', 'Prediction');
  }, 200);
  
  setTimeout(() => {
    convNodes.forEach((n, i) => {
      const act = Math.min(convActivation[i] * 2, 1.5);
      const baseSize = 48;
      const newSize = baseSize + act * 35;
      n.setAttribute('data-activation', (convActivation[i] * 100).toFixed(1) + '%');
      setTimeout(() => {
        n.style.width = `${newSize}px`;
        n.style.height = `${newSize}px`;
        n.classList.add('active');
      }, i*80);
    });
    addNote('🔷 Convolutional layer (128 filters): detects edges, textures, shapes.', 'CNN architecture');
    addNote(`📊 Average filter activation: ${(convActivation.reduce((a,b)=>a+b,0)/convActivation.length*100).toFixed(1)}%`);
  }, 600);
  
  setTimeout(() => {
    denseNodes.forEach((n, i) => {
      const act = Math.min(denseActivation[i] * 2, 1.5);
      const newSize = 48 + act * 35;
      n.setAttribute('data-activation', (denseActivation[i] * 100).toFixed(1) + '%');
      setTimeout(() => {
        n.style.width = `${newSize}px`;
        n.style.height = `${newSize}px`;
        n.classList.add('active');
      }, i*80);
    });
    addNote('🔶 Dense layer (128 neurons): combines features for high-level reasoning.');
  }, 1400);
  
  setTimeout(() => {
    outputNodes.forEach((n, i) => {
      const prob = (i===0) ? lastPrediction.catProb/100 : lastPrediction.dogProb/100;
      const size = 48 + prob * 40;
      n.setAttribute('data-activation', (prob*100).toFixed(1) + '%');
      setTimeout(() => {
        n.classList.add('active');
        n.style.width = `${size}px`;
        n.style.height = `${size}px`;
      }, i*100);
    });
    addNote(`🎯 Output layer: final decision. ${lastPrediction.catProb > lastPrediction.dogProb ? 'CAT' : 'DOG'} selected with ${Math.max(lastPrediction.catProb, lastPrediction.dogProb).toFixed(1)}% confidence.`);
  }, 2200);
  
  convOut.dispose(); denseOut.dispose(); intermediateModel.dispose();
}

function buildNetworkViz() {
  networkViz.innerHTML = `
    <div class="layer"><div class="layer-label">Input (pixels)</div>${[...Array(5)].map((_,i)=>`<div class="node" data-layer="input" data-index="${i}" data-label="Pixel neuron ${i+1}"></div>`).join('')}</div>
    <div class="layer"><div class="layer-label">Conv (8/128 filters)</div>${[...Array(8)].map((_,i)=>`<div class="node" data-layer="conv" data-index="${i}" data-label="Filter ${i+1}"></div>`).join('')}</div>
    <div class="layer"><div class="layer-label">Dense (6/64 neurons)</div>${[...Array(6)].map((_,i)=>`<div class="node" data-layer="dense" data-index="${i}" data-label="Neuron ${i+1}"></div>`).join('')}</div>
    <div class="layer"><div class="layer-label">Output</div>${[...Array(2)].map((_,i)=>`<div class="node" data-layer="output" data-index="${i}" data-label="${i===0?'Cat':'Dog'} neuron"></div>`).join('')}</div>
  `;
  setTimeout(() => drawConnections(), 50);
}

function drawConnections() {
  const svg = connectionsSvg;
  const container = networkViz;
  if (!container) return;
  
  const layers = ['input', 'conv', 'dense', 'output'];
  const nodePositions = {};
  
  layers.forEach(layer => {
    const nodes = container.querySelectorAll(`[data-layer="${layer}"]`);
    nodePositions[layer] = Array.from(nodes).map(node => {
      const rect = node.getBoundingClientRect();
      const containerRect = container.getBoundingClientRect();
      return {
        x: rect.left + rect.width/2 - containerRect.left,
        y: rect.top + rect.height/2 - containerRect.top
      };
    });
  });
  
  svg.setAttribute('width', container.clientWidth);
  svg.setAttribute('height', container.clientHeight);
  svg.innerHTML = '';
  
  for (let i=0; i<layers.length-1; i++) {
    const fromLayer = layers[i];
    const toLayer = layers[i+1];
    const fromPos = nodePositions[fromLayer];
    const toPos = nodePositions[toLayer];
    if (!fromPos || !toPos) continue;
    
    fromPos.forEach((p1) => {
      toPos.forEach((p2) => {
        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
        line.setAttribute('x1', p1.x);
        line.setAttribute('y1', p1.y);
        line.setAttribute('x2', p2.x);
        line.setAttribute('y2', p2.y);
        line.setAttribute('class', 'connection-line');
        svg.appendChild(line);
      });
    });
  }
}

replayVizBtn.addEventListener('click', () => {
  if (testImageTensor) {
    feedbackGiven = false;
    feedbackCorrect.disabled = false;
    feedbackIncorrect.disabled = false;
    const vizTensor = testImageTensor.clone();
    visualizeActivations(vizTensor);
    vizTensor.dispose();
  }
});

analyzeDatasetBtn.addEventListener('click', async () => {
  if (catFiles.length === 0 || dogFiles.length === 0) return;
  
  analyzerProgress.style.display = 'block';
  analyzerStatus.textContent = 'Preparing data subsets...';
  analyzerFill.style.width = '5%';
  
  const totalCats = catFiles.length, totalDogs = dogFiles.length;
  const fractions = [0.2, 0.4, 0.6, 0.8, 1.0];
  const accuracies = [], sampleCounts = [];
  
  const allCatTensors = [], allDogTensors = [];
  for (let i=0; i<totalCats; i++) allCatTensors.push(await preprocessImageFile(catFiles[i]));
  for (let i=0; i<totalDogs; i++) allDogTensors.push(await preprocessImageFile(dogFiles[i]));
  
  for (let frac of fractions) {
    const numCats = Math.floor(totalCats * frac), numDogs = Math.floor(totalDogs * frac);
    if (numCats === 0 || numDogs === 0) continue;
    
    analyzerStatus.textContent = `Training with ${numCats} cats, ${numDogs} dogs (${Math.round(frac*100)}%)`;
    
    const catSub = allCatTensors.slice(0, numCats), dogSub = allDogTensors.slice(0, numDogs);
    const xs = tf.concat([...catSub, ...dogSub], 0);
    const catLabels = tf.tile(tf.tensor2d([[1,0]]), [numCats, 1]);
    const dogLabels = tf.tile(tf.tensor2d([[0,1]]), [numDogs, 1]);
    const ys = tf.concat([catLabels, dogLabels], 0);
    
    const subModel = createModel();
    await subModel.fit(xs, ys, { epochs: 5, batchSize: 16, verbose: 0 });
    
    const valCats = allCatTensors.slice(-Math.floor(totalCats*0.2)), valDogs = allDogTensors.slice(-Math.floor(totalDogs*0.2));
    const valXs = tf.concat([...valCats, ...valDogs], 0);
    const valCatLabels = tf.tile(tf.tensor2d([[1,0]]), [valCats.length, 1]);
    const valDogLabels = tf.tile(tf.tensor2d([[0,1]]), [valDogs.length, 1]);
    const valYs = tf.concat([valCatLabels, valDogLabels], 0);
    
    const evalResult = subModel.evaluate(valXs, valYs);
    const acc = (await evalResult[1].data())[0] * 100;
    accuracies.push(acc);
    sampleCounts.push(numCats + numDogs);
    
    xs.dispose(); ys.dispose(); subModel.dispose();
    valXs.dispose(); valYs.dispose(); evalResult.forEach(t=>t.dispose());
    
    analyzerFill.style.width = `${5 + (fractions.indexOf(frac)+1)*15}%`;
  }
  
  impactChart.data.labels = sampleCounts;
  impactChart.data.datasets[0].data = accuracies;
  impactChart.update();
  
  analyzerStatus.textContent = 'Analysis complete!';
  addNote(`📊 Dataset size impact: accuracy improves from ${accuracies[0].toFixed(1)}% to ${accuracies[accuracies.length-1].toFixed(1)}% with more data.`);
  
  [...allCatTensors, ...allDogTensors].forEach(t => t.dispose());
  analyzerProgress.style.display = 'none';
});

clearBtn.addEventListener('click', () => {
  catFiles = []; dogFiles = [];
  catCount.textContent = '0'; dogCount.textContent = '0';
  catInput.value = ''; dogInput.value = '';
  trainBtn.disabled = true;
  analyzeDatasetBtn.disabled = true;
  if (model) model.dispose();
  model = null;
  if (testImageTensor) testImageTensor.dispose();
  testImageTensor = null;
  archSummary.textContent = 'Model not created yet.';
  predictionResult.style.display = 'none';
  clearNotes();
  addNote('🧹 Data cleared. Upload new images.');
});

clearLogsBtn.addEventListener('click', () => {
  predictionLogs = [];
  renderLogs();
});

document.getElementById('archHeader').addEventListener('click', () => {
  document.getElementById('archContent').classList.toggle('collapsed');
});

window.addEventListener('load', () => {
  addNote('👋 Welcome! Upload cat and dog images, then click "Train Model".');
  addNote('📊 The neural network will learn features from the images.', 'CNN architecture');
  addNote('💡 Tip: More images (20+ per class) and 15 epochs yield better accuracy.');
});