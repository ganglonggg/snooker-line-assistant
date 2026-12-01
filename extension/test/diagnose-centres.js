// Per-ball diagnostic; uses the unchanged accuracy.js cases and measurement implementation.
const fs = require('fs'), path = require('path'), Module = require('module');
const file = path.join(__dirname, 'accuracy.js');
const mod = new Module(file, module); mod.filename = file; mod.paths = module.paths;
mod._compile(fs.readFileSync(file, 'utf8').replace('frames = 40', 'frames = 14').replace('  m.delete(); full.delete();', "  console.log(image, width, JSON.stringify({corners: a.lock.corners, errs})); m.delete(); full.delete();"), file);
const cv = require('../lib/opencv.js');
cv.onRuntimeInitialized = () => {
 delete cv.then; globalThis.cv = cv;
 for (const f of ['vision', 'geometry', 'tracking', 'analyzer']) require(path.resolve(process.argv[2] || path.join(__dirname, '../src'), f + '.js'));
 mod.exports.run(Snooker, cv);
};
