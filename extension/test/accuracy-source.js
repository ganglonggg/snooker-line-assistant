// Run the unchanged acceptance metric against a saved source snapshot.
const path = require('path'), cv = require('../lib/opencv.js');
cv.onRuntimeInitialized = () => {
  delete cv.then; globalThis.cv = cv;
  for (const f of ['vision', 'geometry', 'tracking', 'analyzer']) require(path.resolve(process.argv[2] || path.join(__dirname, '../src'), f + '.js'));
  if (process.argv[3]) {
    const original = Snooker.SnookerAnalyzer.prototype.process;
    Snooker.SnookerAnalyzer.prototype.process = function(frame, now, full) {
      if (process.argv[3] === 'none') return original.call(this, frame, now);
      const cap = process.argv[3] === 'engine' ? 1920 : Number(process.argv[3]);
      if (!full || full.cols <= cap) return original.call(this, frame, now, full);
      const resized = new cv.Mat(), detection = new cv.Mat();
      try {
        cv.resize(full, resized, new cv.Size(cap, Math.round(full.rows * cap / full.cols)), 0, 0, cv.INTER_AREA);
        if (process.argv[3] === 'engine') {
          cv.resize(resized, detection, new cv.Size(frame.cols, frame.rows), 0, 0, cv.INTER_AREA);
          return original.call(this, detection, now, resized);
        }
        return original.call(this, frame, now, resized);
      } finally { resized.delete(); detection.delete(); }
    };
  }
  const metric = require('./accuracy.js');
  if (process.argv[3] === 'engine') {
    for (const [file, spots] of Object.entries(metric.CASES)) {
      const r = metric.measure(Snooker, cv, file, spots, 1280);
      console.log(file, JSON.stringify(r));
    }
  } else metric.run(Snooker, cv);
};
