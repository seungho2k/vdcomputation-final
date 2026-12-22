// The viewer: the clip plays in a <video> element and render.js draws its whole frame on the canvas, placed by
// the tracking level: 0 held still, 1 moved so the tracked joint stays at the canvas centre, 2 also turned so the
// link to a second joint keeps its direction on screen, 3 also stretched along that link so it keeps its median
// length (both of its ends stand still). This file holds the panels (clip and export top left, the rest on the
// right), the playback bar under the picture, clip loading and export. The background is black.
//
// Frame sync: requestVideoFrameCallback reports the presentation time of each frame the browser shows; the
// frame index is that time times the video's frame rate (constant frame rate, first frame at 0), and that
// frame's keypoints are drawn with it. Seeking to frame i asks for the middle of its display interval.
//
// Sizes: the zoom is canvas px per source px of the clip (1: the clip's own size); two people overlaid are drawn at
// the same size.
import { FrameRenderer } from './render.js';
import { Panel } from './panel.js';
import { Sound } from './sound.js';

// the canvas: the export's 1080x1350, or in fullscreen the whole screen (setCanvasSize); the picture keeps the
// export's scale relative to the height (SCALE: canvas px per export px), so fullscreen shows more at the sides
const EXPORT_W = 1080, EXPORT_H = 1350;
let W = EXPORT_W, H = EXPORT_H, CX = W / 2, CY = H / 2, SCALE = 1;
const video = document.getElementById('video');
const canvas = document.getElementById('view');
const pointsCanvas = document.getElementById('points');   // the tracked points (not exported)
const pctx = pointsCanvas.getContext('2d');
// COCO-17 bones, drawn thin between the joints of the tracked points
const BONES = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14],
               [14, 16], [0, 1], [0, 2], [1, 3], [2, 4]];
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);

async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

async function postJSON(url, body) {
  const r = await fetch(url, { method: 'POST', body: JSON.stringify(body ?? {}) });
  const j = await r.json();
  if (!r.ok) throw new Error(j.error ?? `HTTP ${r.status}`);
  return j;
}

// ------------------------------------------------------------------ clips and saved panel state
const lib = await getJSON('/api/clips');
// COCO-17 and `hip` (the midpoint of the two hips, added by the server), which stands for both hips
const COCO = lib.joints, J = COCO.length;
const TRACK_JOINTS = lib.track;                       // head, arms, hip, legs (the panel's order)
const SEQS = lib.clips;

const DEFAULTS = {
  g_seq: SEQS.includes('tt_best_rally') ? 'tt_best_rally' : SEQS[0],
  g_zoom: 1,
  g_level: 1, g_track: 'hip', g_align: 'nose', g_align_angle: 0, g_align_angle2: 0, g_person: '',
  g_split: false, g_split_top: 'auto', g_split_bottom: 'auto',
  g_trim_in: {}, g_trim_out: {},                      // per clip: the first and last frame played and exported
  g_tracking: {},                                     // per clip: its Tracking settings (TRACKING_KEYS)
  g_trail: false, g_trail_s: 0.5,
  g_fps: 60,
  g_sound: true,
  g_points: false,                                    // the tracked points over the picture (page only)
};
const RANGES = {
  g_zoom: [0.1, 6], g_level: [0, 3], g_align_angle: [-180, 180], g_align_angle2: [-180, 180], g_trail_s: [0.05, 5], g_fps: [1, 60]
};
// the Tracking panel's settings: kept per clip in g_tracking[clip] and copied to the flat keys (which the
// drawing and the export read) when a clip is loaded
const TRACKING_KEYS = ['g_zoom', 'g_level', 'g_track', 'g_align', 'g_align_angle', 'g_align_angle2', 'g_person', 'g_split',
                       'g_split_top', 'g_split_bottom'];
const S = { ...DEFAULTS };

/** v as a valid value of setting k (null: not one). */
function validValue(k, v) {
  const d = DEFAULTS[k];
  if (typeof d === 'number') return Number.isFinite(v) ? clamp(v, ...RANGES[k]) : null;
  return typeof v === typeof d ? v : null;
}
{
  const saved = await getJSON('/api/state').catch(() => ({}));
  for (const [k, d] of Object.entries(DEFAULTS)) {
    const v = saved[k];
    if (typeof d === 'number' && Number.isFinite(v)) S[k] = clamp(v, ...RANGES[k]);
    else if (typeof d === 'boolean' && typeof v === 'boolean') S[k] = v;
    else if (typeof d === 'string' && typeof v === 'string') S[k] = v;
    else if (k === 'g_tracking') {
      if (v && typeof v === 'object') {
        S[k] = Object.fromEntries(Object.entries(v).filter(([, t]) => t && typeof t === 'object'));
      }
    } else if (typeof d === 'object' && v && typeof v === 'object' && !Array.isArray(v)) {
      S[k] = Object.fromEntries(Object.entries(v).filter(([, x]) => Number.isFinite(x)));
    }
  }
  if (!SEQS.includes(S.g_seq)) S.g_seq = DEFAULTS.g_seq;
  Object.assign(S, levelled(saved));
  if (!S.g_tracking[S.g_seq]) storeTracking();         // the settings from before they were kept per clip
}

/** Keep the Tracking settings shown as the current clip's. */
function storeTracking() {
  S.g_tracking = { ...S.g_tracking, [S.g_seq]: Object.fromEntries(TRACKING_KEYS.map((k) => [k, S[k]])) };
}

/** The Tracking settings kept for clip seq (the defaults for a clip without them) onto the flat keys. */
function restoreTracking(seq) {
  const kept = S.g_tracking[seq] ?? {};
  for (const k of TRACKING_KEYS) S[k] = validValue(k, kept[k]) ?? DEFAULTS[k];
  Object.assign(S, levelled(kept));
}

/** g_level, g_track and g_align from settings t, valid. Settings from before the levels: track `fixed` is level
 *  0, a second joint level 2, else 1 (align `off`: a default joint). As in viewer.py level_of. */
function levelled(t) {
  const joints = TRACK_JOINTS.map((j) => COCO[j]);
  let level = Number.isFinite(t.g_level) ? clamp(Math.round(t.g_level), 0, 3)
    : t.g_track === 'fixed' ? 0 : joints.includes(t.g_align) && t.g_align !== t.g_track ? 2 : 1;
  const track = joints.includes(t.g_track) ? t.g_track : 'hip';
  const align = joints.includes(t.g_align) ? t.g_align : track === 'nose' ? 'hip' : 'nose';
  return { g_level: level, g_track: track, g_align: align };
}

/** The clip's trim [first, last] frame, both kept (default: the whole clip). As in viewer.py trim_of. */
function trimOf(c) {
  const a = S.g_trim_in[c.seq], b = S.g_trim_out[c.seq];
  const first = clamp(Number.isFinite(a) ? Math.trunc(a) : 0, 0, c.n - 1);
  return [first, clamp(Number.isFinite(b) ? Math.trunc(b) : c.n - 1, first, c.n - 1)];
}

/** What can be tracked, and the second joint: a joint. */
function trackOptions() {
  return TRACK_JOINTS.map((j) => COCO[j]);
}
const alignOptions = trackOptions;

// the tracking levels, as the panel names them (g_level: the index)
const LEVELS = ['0 · frame still', '1 · move', '2 · move + turn', '3 · move + turn + stretch'];

let saveTimer = 0;
function save() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => fetch('/api/state', { method: 'POST', body: JSON.stringify(S) }).catch(() => {}), 300);
}
window.addEventListener('pagehide', () => navigator.sendBeacon('/api/state', JSON.stringify(S)));

function set(key, value, after) {
  S[key] = value;
  if (TRACKING_KEYS.includes(key)) storeTracking();
  save();
  after?.();
  redraw();
}

// ------------------------------------------------------------------ panel
const left = new Panel(document.getElementById('left'));      // top left: the clip, export, adding clips
const panel = new Panel(document.getElementById('panel'));    // right: how it looks and sounds
const ui = {};
{
  const f = left.folder('Clip');
  ui.seq = f.select('sequence', {
    options: SEQS, value: S.g_seq,
    hint: 'Clips in .cache/videos (scripts/prepare_video.py).',
    onChange: (v) => set('g_seq', v, loadClip),
  });
  ui.status = f.text();
  ui.source = f.link();
  ui.sourceAt = f.link();
  ui.sourceAt.text = '↗ the original at this frame';
  f.button('remove clip', {
    kind: 'danger', hint: 'Delete this clip (its video, poses and sound in .cache/videos); exports in outputs/ stay.',
    onClick: () => removeClip(),
  });
}
{
  const f = panel.folder('Tracking');
  ui.zoom = f.slider('zoom', {
    min: RANGES.g_zoom[0], max: RANGES.g_zoom[1], step: 0.05, value: S.g_zoom,
    hint: "Canvas px per px of the clip (1: the clip's own size; two people: both pictures alike).",
    onChange: (v) => set('g_zoom', v),
  });
  ui.level = f.select('level', {
    options: LEVELS, value: LEVELS[S.g_level],
    hint: '0: the frame held still at the centre. 1: moved so the tracked joint stays at the centre (no turning). '
        + '2: also turned so the link from the tracked joint to the second one keeps one direction on screen. '
        + '3: also stretched along that link so it keeps its length (its median over the clip): both of its ends '
        + 'stand still on screen.',
    onChange: (v) => set('g_level', Math.max(LEVELS.indexOf(v), 0), () => { rebuild(); showAlign(); }),
  });
  ui.track = f.select('track', {
    options: trackOptions(), value: S.g_track,
    hint: 'Levels 1-3: this point stays at the canvas centre (hip: the midpoint of the two hips).',
    onChange: (v) => set('g_track', v, () => { rebuild(); showAlign(); }),
  });
  ui.align = f.select('align to', {
    options: alignOptions(), value: S.g_align,
    hint: 'Levels 2-3: the second joint. The picture turns so that the link from the tracked joint to this one '
        + 'keeps one direction on screen (and at level 3 one length). Not the tracked joint itself.',
    onChange: (v) => set('g_align', v, () => { rebuild(); showAlign(); }),
  });
  ui.alignAngle = f.slider('link angle °', {
    min: -180, max: 180, step: 1, value: S.g_align_angle,
    hint: "The link's direction on screen (from the tracked joint to the second one): 0 = straight up, "
        + '90 = right, 180 = down, -90 = left (clockwise).',
    onChange: (v) => set('g_align_angle', v, rebuild),
  });
  ui.alignAngle2 = f.slider('link angle lower °', {
    min: -180, max: 180, step: 1, value: S.g_align_angle2,
    hint: "Two people: the link's direction on screen for the lower one (0 = straight up, clockwise).",
    onChange: (v) => set('g_align_angle2', v, rebuild),
  });
  ui.person = f.select('person', {
    options: [], value: '',
    hint: 'Clips with more than one person: whose joints are tracked (and whose height sets the scale).',
    onChange: (v) => set('g_person', v, rebuild),
  });
  ui.person.visible = false;
  ui.split = f.checkbox('two people', {
    value: S.g_split,
    hint: 'Clips with two people or more: two pictures overlaid on the whole canvas, each placed and turned by '
        + "one person: the farther one's tracked joint at the centre of the upper half, the nearer one's at the "
        + 'centre of the lower half (each at its own scale; the same track and align to, a link angle each). '
        + 'Where they overlap, their mean. Also in the export.',
    onChange: (v) => set('g_split', v, () => { rebuild(); showSplit(); showAlign(); }),
  });
  ui.splitTop = f.select('upper person', {
    options: ['auto'], value: S.g_split_top,
    hint: 'Whose tracked joint is held at the centre of the upper half; auto: the one farther away (higher in the '
        + 'picture).',
    onChange: (v) => set('g_split_top', v, rebuild),
  });
  ui.splitBottom = f.select('lower person', {
    options: ['auto'], value: S.g_split_bottom,
    hint: 'Whose tracked joint is held at the centre of the lower half; auto: the nearer one (lower in the picture).',
    onChange: (v) => set('g_split_bottom', v, rebuild),
  });
}

/** The split rows show only for clips with more than one person, the halves' people only when split. */
function showSplit() {
  const many = (clip?.P ?? 1) > 1, on = many && S.g_split;
  ui.split.visible = many;
  ui.splitTop.visible = ui.splitBottom.visible = on;
  ui.person.disabled = on;
}
ui.split.visible = ui.splitTop.visible = ui.splitBottom.visible = false;     // until a clip says how many people


{
  // what makes the pinned joints show: a long exposure (what moves leaves trails, they stay sharp); and how many
  // frames a second are shown
  const f = panel.folder('Exposure');
  ui.trail = f.checkbox('long exposure', {
    value: S.g_trail,
    hint: 'Each frame is laid over the ones before, which fade out: what moves on screen leaves a trail and the '
        + 'tracked joint, which stands still, stays sharp. The trail stays through a zoom, a pause or a jump in '
        + 'the timeline. Also in the export.',
    onChange: (v) => set('g_trail', v, () => { hold.key = ''; showExposure(); }),
  });
  ui.trailS = f.slider('trail s', {
    min: RANGES.g_trail_s[0], max: RANGES.g_trail_s[1], step: 0.05, value: S.g_trail_s,
    hint: 'How long a trail lasts: the time for an old frame to fade to about a third.',
    onChange: (v) => set('g_trail_s', v),
  });
  ui.fps = f.slider('frame rate', {
    min: RANGES.g_fps[0], max: RANGES.g_fps[1], step: 1, value: S.g_fps,
    hint: "Frames shown a second (at most the clip's own): the clip plays at its own speed and each frame is "
        + 'held until the next one. With the long exposure, a low rate leaves separate copies. Also in the export.',
    onChange: (v) => set('g_fps', v),
  });
}
{
  const f = panel.folder('Overlay');
  ui.points = f.checkbox('tracked points', {
    value: S.g_points,
    hint: "The tracked person's joints over the picture, as they were found in the frame shown: the tracked "
        + 'point (blue ring) and the second joint of the link (orange). Only on this page: never in the export.',
    onChange: (v) => set('g_points', v),
  });
}
{
  const f = panel.folder('Sound');                     // the clip's own sound (web/sound.js)
  ui.sound = f.checkbox('sound', { value: S.g_sound, hint: 'Also in the export.',
                                   onChange: (v) => set('g_sound', v, soundChanged) });
  ui.soundNote = f.text();
}
{
  const f = left.folder('Export');
  ui.export = f.button('Export MP4 (1080x1350)', {
    kind: 'go', hint: 'The whole clip with the panel as it is now, rendered by the server (the page stays usable); '
        + 'written to outputs/.',
    onClick: () => exportClip(),
  });
  f.button('open the outputs folder', {
    hint: 'Where the exports are saved (outputs/), in Finder.',
    onClick: () => postJSON('/api/open/outputs').catch((e) => status(`cannot open the folder: ${e.message}`)),
  });
}
{
  const f = left.folder('Add clip');                  // a section of a YouTube video -> a new clip (fetch_youtube.py)
  ui.addUrl = f.input('YouTube link', {
    placeholder: 'https://www.youtube.com/watch?v=…',
    hint: 'Any YouTube link (a t= in it fills the start). Other sites yt-dlp knows work too.',
    onChange: (v) => { const t = timeInLink(v); if (t != null && !ui.addStart.value) ui.addStart.value = fmtTime(t); },
  });
  ui.addStart = f.input('start', { placeholder: '5:17.6', hint: 'Time in the video: seconds, m:ss or h:mm:ss.' });
  ui.addEnd = f.input('end', { placeholder: '5:58.7', hint: 'Time in the video: seconds, m:ss or h:mm:ss.' });
  ui.addName = f.input('name', { placeholder: 'pistol_final', hint: 'The clip name: letters, digits, - and _.' });
  ui.addPeople = f.select('people', {
    options: ['1', '2'], value: '1',
    hint: 'How many people to follow: the largest one, or the two largest (named left to right).',
  });
  ui.addNames = f.input('names', { placeholder: 'optional: left,right', hint: 'Names of the people, left to right.' });
  ui.addReplace = f.checkbox('replace', { value: false, hint: 'Redo a clip that has this name already.' });
  f.button('Add: download + poses', {
    kind: 'go',
    hint: 'Downloads only this section (with its sound), then finds the poses (~0.5 s per frame). Jobs run one '
        + 'after another on the server; the page stays usable.',
    onClick: () => addClip(),
  });
  ui.jobs = f.text('lines');
}
const status = (t) => { ui.status.text = t; };

// the playback bar under the picture (it loops; Space plays / pauses, F is fullscreen)
const bar = {
  play: document.getElementById('play'), seek: document.getElementById('seek'),
  count: document.getElementById('count'), scrub: document.getElementById('scrub'),
  trimIn: document.getElementById('trimIn'), trimOut: document.getElementById('trimOut'),
  shadeIn: document.getElementById('shadeIn'), shadeOut: document.getElementById('shadeOut'),
};
let wantPlay = true;                                   // playing, or will be once the clip is loaded
bar.play.addEventListener('click', () => setPlaying(video.paused));
bar.seek.addEventListener('input', () => seekUser(Number(bar.seek.value)));
document.getElementById('full').addEventListener('click', () => toggleFullscreen());
for (const b of [bar.play, document.getElementById('full')]) b.addEventListener('focus', () => b.blur());  // Space stays play

function showFrame(i) {
  if (performance.now() - lastUserSeek > 300) bar.seek.value = i;
  bar.count.textContent = clip ? `${i} / ${clip.n - 1}` : '';
}

/** x on the playback bar of frame i (as the range's thumb: 7px in from each end). */
const barX = (i) => `calc(${i / Math.max(clip.n - 1, 1)} * (100% - 14px) + 7px)`;

/** The trim on the bar ([ ] and the dimmed frames outside it) and in the status line. */
function showTrim() {
  bar.scrub.toggleAttribute('data-off', !clip);
  if (!clip) return;
  const [a, b] = trimOf(clip);
  bar.trimIn.style.left = bar.shadeIn.style.width = barX(a);
  bar.trimOut.style.left = bar.shadeOut.style.left = barX(b);
  bar.count.title = `${clip.vfps.toFixed(2)} fps; trim ${a}–${b}`;
  showSize();
}

/** Move the trim's first ('in') or last ('out') frame to f; the other end gives way only as far as it must
 *  (the trim keeps at least one frame). `look`: show that frame (paused) while it is set. */
function setTrim(which, f, look = false) {
  if (!clip) return;
  let [a, b] = trimOf(clip);
  f = clamp(Math.round(f), 0, clip.n - 1);
  if (which === 'in') { a = f; b = Math.max(b, a); } else { b = f; a = Math.min(a, b); }
  S.g_trim_in = { ...S.g_trim_in, [clip.seq]: a };
  S.g_trim_out = { ...S.g_trim_out, [clip.seq]: b };
  save();
  showTrim();
  if (look) { setPlaying(false); seekUser(f); }
}

function resetTrim() {
  if (!clip) return;
  const drop = (m) => Object.fromEntries(Object.entries(m).filter(([k]) => k !== clip.seq));
  S.g_trim_in = drop(S.g_trim_in);
  S.g_trim_out = drop(S.g_trim_out);
  save();
  showTrim();
}

// dragging [ or ]: the frame under the pointer is shown (paused) as it moves, and stays (Space plays the trim);
// a double-click on either gives back the whole clip
for (const [el, which] of [[bar.trimIn, 'in'], [bar.trimOut, 'out']]) {
  const at = (e) => {
    const r = bar.scrub.getBoundingClientRect();
    return ((e.clientX - r.left - 7) / Math.max(r.width - 14, 1)) * (clip.n - 1);
  };
  el.addEventListener('pointerdown', (e) => {
    if (!clip || e.button !== 0) return;
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    el.classList.add('drag');
    setTrim(which, at(e), true);
  });
  el.addEventListener('pointermove', (e) => {
    if (el.hasPointerCapture(e.pointerId)) setTrim(which, at(e), true);
  });
  const end = (e) => {
    if (!el.hasPointerCapture(e.pointerId)) return;
    el.releasePointerCapture(e.pointerId);
    el.classList.remove('drag');
  };
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', end);
  el.addEventListener('dblclick', () => resetTrim());
}

/** The track joint matters from level 1, the second joint and the link angle from level 2 (and need a second
 *  joint other than the tracked one). */
function showAlign() {
  const on = S.g_level >= 2, two = S.g_split && (clip?.P ?? 1) > 1;
  ui.track.disabled = S.g_level === 0;
  ui.align.visible = ui.alignAngle.visible = on;
  ui.alignAngle.label = two ? 'link angle upper °' : 'link angle °';
  ui.alignAngle2.visible = on && two;
  ui.alignAngle.disabled = ui.alignAngle2.disabled = S.g_align === S.g_track;
}
ui.track.disabled = S.g_level === 0;                          // showAlign() once a clip is there
ui.align.visible = ui.alignAngle.visible = S.g_level >= 2;
ui.alignAngle2.visible = false;

/** The level turns the picture and the second joint can be used (not the tracked joint). */
function aligning() {
  return S.g_level >= 2 && S.g_align !== S.g_track;
}

function showExposure() {
  ui.trailS.disabled = !S.g_trail;
}
showExposure();

// ------------------------------------------------------------------ drawing
let renderer;
try {
  renderer = new FrameRenderer(canvas);
} catch (e) {
  status(`${e.message}: this page needs WebGL2 (a current Chrome, Safari or Firefox)`);
  throw e;
}
if (!('requestVideoFrameCallback' in HTMLVideoElement.prototype)) {
  status('this browser lacks requestVideoFrameCallback: use a current Chrome, Safari or Firefox');
}

let clip = null;          // the loaded clip: keypoints, anchor, frame counts
let cur = 0;              // the frame shown
const t0 = 0;             // presentation time of frame 0

const frameOf = (t) => Math.round((t - t0) * clip.vfps);
const timeOf = (i) => t0 + (i + 0.5) / clip.vfps;

/** The row a view's tracked joint is held at: the canvas centre for one person; for two, the centres of the upper
 *  and lower halves. As in viewer.py views_of. */
function centreY(v) {
  if (v.upper === undefined) return CY;
  return v.upper ? H / 4 : 3 * H / 4;
}

/** The views drawn, each the whole frame placed by one person: g_person at the canvas centre, or (two people)
 *  the person farther away at the centre of the upper half and the nearer one at the centre of the lower half (or
 *  the people chosen for them), each with its own link angle. As in viewer.py views_of. */
function viewPeople(c) {
  if (!(S.g_split && c.P > 1)) return [{ p: Math.max(c.persons.indexOf(S.g_person), 0), angle: S.g_align_angle }];
  const byDepth = [...c.persons.keys()].sort((a, b) => c.hipY[a] - c.hipY[b]);     // far (higher) first
  const top = c.persons.includes(S.g_split_top) ? c.persons.indexOf(S.g_split_top) : byDepth[0];
  const bottom = c.persons.includes(S.g_split_bottom) ? c.persons.indexOf(S.g_split_bottom)
    : byDepth.slice().reverse().find((p) => p !== top);
  return [{ p: top, upper: true, angle: S.g_align_angle }, { p: bottom, upper: false, angle: S.g_align_angle2 }];
}

function showSize() {
  if (!clip) return;
  const [a, b] = trimOf(clip);
  const whole = `${clip.label}: ${clip.n} frames (${(clip.n / clip.fps).toFixed(1)} s)`;
  status(a === 0 && b === clip.n - 1 ? whole
    : `${whole}; trim ${a}–${b}: ${b - a + 1} frames (${((b - a + 1) / clip.fps).toFixed(2)} s)`);
}

// what the accumulation holds: the video frame in the texture (its clip, frame index and sample: the frame's
// period at the chosen frame rate) and the settings it was drawn with
const hold = { seq: '', frame: -1, sample: -1, key: '', started: false };

/** The frame rate shown for clip c: g_fps, at most the clip's own. */
const fpsOf = (c) => Math.min(S.g_fps, c.fps);

/** Draw frame `cur`: the whole frame, the tracked joint at the centre. fresh: the video shows a new frame now.
 *  Frames are shown at fpsOf: a frame in a period (sample) already shown is not taken up; the one before stays.
 *  With the long exposure each shown frame is blended into what is there with weight 1 - exp(-1 / (trail s * fps))
 *  (a few samples on at once: that many steps), so the trail stays through a seek, a loop, a pause and other
 *  settings (which draw the held frame again as one more step). Without it, the frame alone. As in viewer.py
 *  Exports._run. */
function draw(fresh = false) {
  const c = clip;
  if (!c?.views) { renderer.present(); drawPoints(); return; }
  const f = fpsOf(c);
  const i = clamp(cur, 0, c.nk - 1), sample = Math.floor(i * f / c.fps + 1e-9);
  const take = fresh && (sample !== hold.sample || c.seq !== hold.seq);
  if (!take && c.seq !== hold.seq) { renderer.present(); drawPoints(); return; }  // the texture: another clip
  const key = [S.g_zoom, S.g_level, S.g_track, S.g_align, S.g_align_angle, S.g_align_angle2, S.g_person, S.g_split,
               S.g_split_top, S.g_split_bottom].join('|');
  if (take || key !== hold.key) {
    let steps = 1;
    if (take) {
      const ds = sample - hold.sample;
      if (c.seq === hold.seq && ds > 0 && ds <= 5) steps = ds;
      renderer.upload(video);
      Object.assign(hold, { seq: c.seq, frame: i, sample });
    }
    const j = clamp(hold.frame, 0, c.nk - 1);
    const views = c.views.map((v) => placement(v, j));
    const alpha = S.g_trail && hold.started ? 1 - Math.exp(-steps / (S.g_trail_s * f)) : 1;
    renderer.frame({ views, alpha });
    hold.key = key;
    hold.started = true;
  }
  renderer.present();
  drawPoints();
}

/** How view v places frame j: canvas = M (source - anchor) + the view's centre, M = z R(rot) K, K the stretch by
 *  k along the link (level 3). m = [M00, M01, M10, M11]. As in viewer.py linear_of. */
function placement(v, j) {
  const z = S.g_zoom * SCALE, ax = v.anchor[2 * j], ay = v.anchor[2 * j + 1];
  const rot = v.rot[j], cs = Math.cos(rot), sn = Math.sin(rot);
  let m = [z * cs, -z * sn, z * sn, z * cs];
  const k = v.stretch ? v.stretch[j] : 1;
  if (k !== 1) {
    const dx = v.link[2 * j], dy = v.link[2 * j + 1], l = Math.hypot(dx, dy), ux = dx / l, uy = dy / l;
    const K = [1 + (k - 1) * ux * ux, (k - 1) * ux * uy, (k - 1) * ux * uy, 1 + (k - 1) * uy * uy];
    m = [m[0] * K[0] + m[1] * K[2], m[0] * K[1] + m[1] * K[3], m[2] * K[0] + m[3] * K[2], m[2] * K[1] + m[3] * K[3]];
  }
  return { m, offset: [CX - (m[0] * ax + m[1] * ay), centreY(v) - (m[2] * ax + m[3] * ay)] };
}

/** The tracked points over the picture (g_points): each view's person in the frame the picture holds, placed as
 *  that view places it. A layer of the page only: the export (viewer.py) never draws it. */
function drawPoints() {
  pctx.setTransform(1, 0, 0, 1, 0, 0);
  pctx.clearRect(0, 0, W, H);
  const c = clip;
  if (!S.g_points || !c?.views || c.seq !== hold.seq || hold.frame < 0) return;
  const j = clamp(hold.frame, 0, c.nk - 1);
  for (const v of c.views) {
    const { m, offset: [ox, oy] } = placement(v, j);
    const at = (sx, sy) => [m[0] * sx + m[1] * sy + ox, m[2] * sx + m[3] * sy + oy];
    const pts = [];
    for (let k = 0; k < J; k++) {
      const o = ((j * c.P + v.p) * J + k) * 2, sx = c.kp[o], sy = c.kp[o + 1];
      pts.push(Number.isFinite(sx) && Number.isFinite(sy) ? at(sx, sy) : null);
    }
    pctx.setTransform(SCALE, 0, 0, SCALE, 0, 0);     // marks at the export's size; placed in canvas px
    const at0 = at;
    const atS = (sx, sy) => at0(sx, sy).map((u) => u / SCALE);
    pts.forEach((q, k) => { if (q) pts[k] = q.map((u) => u / SCALE); });
    pctx.lineWidth = 2;
    pctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
    pctx.beginPath();
    for (const [a, b] of BONES) {
      if (!pts[a] || !pts[b]) continue;
      pctx.moveTo(...pts[a]);
      pctx.lineTo(...pts[b]);
    }
    pctx.stroke();
    const dot = (p, r, fill) => {
      pctx.beginPath();
      pctx.arc(p[0], p[1], r, 0, 2 * Math.PI);
      pctx.fillStyle = fill;
      pctx.fill();
      pctx.lineWidth = 1.5;
      pctx.strokeStyle = '#000';
      pctx.stroke();
    };
    for (let k = 0; k < COCO.length; k++) if (pts[k] && COCO[k] !== 'hip') dot(pts[k], 4.5, '#fff');
    if (v.alignPts) dot(atS(v.alignPts[2 * j], v.alignPts[2 * j + 1]), 7, '#fd7e14');
    const [cx, cy] = atS(v.anchor[2 * j], v.anchor[2 * j + 1]);         // the tracked point (the view's centre)
    pctx.beginPath();
    pctx.arc(cx, cy, 11, 0, 2 * Math.PI);
    pctx.lineWidth = 3.5;
    pctx.strokeStyle = '#228be6';
    pctx.stroke();
    dot([cx, cy], 4.5, '#228be6');
  }
}

let redrawQueued = false;
function redraw() {
  if (redrawQueued) return;
  redrawQueued = true;
  requestAnimationFrame(() => { redrawQueued = false; draw(); });
}

// ------------------------------------------------------------------ tracking anchor
/** (n, 2) rows with NaN held from the nearest known row (ties: the later one); all unknown: zeros. */
function fillNaN(a, n) {
  const known = (i) => Number.isFinite(a[2 * i]) && Number.isFinite(a[2 * i + 1]);
  const prev = new Int32Array(n), next = new Int32Array(n);
  for (let i = 0, last = -1; i < n; i++) { if (known(i)) last = i; prev[i] = last; }
  for (let i = n - 1, last = -1; i >= 0; i--) { if (known(i)) last = i; next[i] = last; }
  const out = new Float64Array(2 * n);
  if (n === 0 || prev[n - 1] < 0) return out;
  for (let i = 0; i < n; i++) {
    const p = prev[i], q = next[i];
    const k = p < 0 ? q : q < 0 ? p : (i - p < q - i ? p : q);
    out[2 * i] = a[2 * k];
    out[2 * i + 1] = a[2 * k + 1];
  }
  return out;
}

/** Every view's tracking, for the view's person and the level: the point kept at its centre in every frame (the
 *  frame's centre at level 0, else the tracked joint), the second joint, the link to it, the rotation and the
 *  stretch. As in viewer.py anchor_of, link_of, rotation_of and stretch_of. */
function rebuild() {
  const c = clip;
  if (!c) return;
  c.views = viewPeople(c).map((v) => {
    const mean = (joints, fill) => meanOf(c, v.p, joints, fill);
    const track = [COCO.indexOf(S.g_track)];
    let anchor;
    if (S.g_level === 0) {
      const [w, h] = c.size;
      anchor = new Float64Array(2 * c.nk);
      for (let i = 0; i < c.nk; i++) { anchor[2 * i] = (w - 1) / 2; anchor[2 * i + 1] = (h - 1) / 2; }
    } else {
      anchor = mean(track);
    }
    const alignPts = aligning() ? mean([COCO.indexOf(S.g_align)]) : null;
    const link = alignPts ? linkOf(c, anchor, alignPts) : null;
    const stretch = S.g_level >= 3 && link
      ? stretchOf(link, mean(track, false), mean([COCO.indexOf(S.g_align)], false)) : null;
    return { ...v, anchor, alignPts, link, stretch, rot: rotationOf(c, link, v.angle) };
  });
}

/** (n, 2) the link from the tracked joint to the second one in every frame; frames where the two coincide hold
 *  the nearest other frame's. null when it is never known. */
function linkOf(c, anchor, b) {
  const nk = c.nk, d = new Float64Array(2 * nk);
  for (let i = 0; i < nk; i++) {
    const dx = b[2 * i] - anchor[2 * i], dy = b[2 * i + 1] - anchor[2 * i + 1], ok = Math.hypot(dx, dy) > 1e-3;
    d[2 * i] = ok ? dx : NaN;
    d[2 * i + 1] = ok ? dy : NaN;
  }
  const f = fillNaN(d, nk);
  return f.some((x) => x !== 0) ? f : null;
}

/** (n,) level 3: the stretch along the link in every frame so it keeps its median length over the frames where
 *  both joints are seen (a, b: unfilled), within [1 / MAX_STRETCH, MAX_STRETCH]. null: never seen. */
const MAX_STRETCH = 10;
function stretchOf(link, a, b) {
  const n = link.length / 2, seen = [];
  for (let i = 0; i < n; i++) {
    const l = Math.hypot(b[2 * i] - a[2 * i], b[2 * i + 1] - a[2 * i + 1]);
    if (Number.isFinite(l) && l > 1e-3) seen.push(l);
  }
  if (!seen.length) return null;
  seen.sort((x, y) => x - y);
  const h = seen.length >> 1, med = seen.length % 2 ? seen[h] : (seen[h - 1] + seen[h]) / 2;
  const k = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    k[i] = clamp(med / Math.hypot(link[2 * i], link[2 * i + 1]), 1 / MAX_STRETCH, MAX_STRETCH);
  }
  return k;
}

/** (n, 2) the mean of person p's given joints in every frame, gaps filled (fill false: NaN where none is seen). */
function meanOf(c, p, joints, fill = true) {
  const { kp, P, nk } = c;
  const out = new Float64Array(2 * nk);
  for (let i = 0; i < nk; i++) {
    let sx = 0, sy = 0, m = 0;
    for (const j of joints) {
      const o = ((i * P + p) * J + j) * 2;
      if (Number.isFinite(kp[o]) && Number.isFinite(kp[o + 1])) { sx += kp[o]; sy += kp[o + 1]; m++; }
    }
    out[2 * i] = m ? sx / m : NaN;
    out[2 * i + 1] = m ? sy / m : NaN;
  }
  return fill ? fillNaN(out, nk) : out;
}

/** The picture's rotation (radians, clockwise on screen) in every frame: the link (linkOf) keeps one direction on
 *  screen, `angle` degrees clockwise from straight up. Zeros without a link. As in viewer.py rotation_of. */
function rotationOf(c, link, angle) {
  const nk = c.nk, rot = new Float64Array(nk);
  if (!link) return rot;
  const target = (angle - 90) * Math.PI / 180;           // 0° = up on screen (y down: -90°)
  for (let i = 0; i < nk; i++) rot[i] = target - Math.atan2(link[2 * i + 1], link[2 * i]);
  return rot;
}

// ------------------------------------------------------------------ removing clips
async function removeClip() {
  const seq = S.g_seq;
  if (!SEQS.includes(seq)) return;
  if (!confirm(`Remove the clip "${seq}"?\n\nIts video, poses and sound are deleted from .cache/videos; `
               + 'exports in outputs/ stay. This cannot be undone.')) return;
  try {
    const { clips } = await postJSON('/api/clip/remove', { name: seq });
    for (const k of ['g_trim_in', 'g_trim_out', 'g_tracking']) {
      const { [seq]: _, ...rest } = S[k];
      S[k] = rest;
    }
    const at = SEQS.indexOf(seq);
    SEQS.splice(0, SEQS.length, ...clips);
    ui.seq.setOptions(SEQS);
    if (!SEQS.length) {                                // nothing left: an empty picture
      loadToken++;
      clip = null;
      video.removeAttribute('src');
      video.load();
      sound.stop();
      renderer.frame({ views: [] });
      renderer.present();
      showTrim();
      status(`removed ${seq}; no clips left: add one below`);
      return;
    }
    const next = SEQS[Math.min(at, SEQS.length - 1)];
    ui.seq.value = next;
    set('g_seq', next, loadClip);
  } catch (e) {
    status(`not removed: ${e.message}`);
  }
}

// ------------------------------------------------------------------ clip loading
let loadToken = 0, loading = false;
async function loadClip() {
  const token = ++loadToken;
  loading = true;                                      // the video is paused meanwhile; "playing" stays as it is
  try {
    await openClip(token);
  } finally {
    if (token === loadToken) loading = false;
  }
}

async function openClip(token) {
  const seq = S.g_seq, label = seq;
  const q = `seq=${encodeURIComponent(seq)}`;
  status(`loading ${label} …`);
  restoreTracking(seq);
  ui.level.value = LEVELS[S.g_level];
  for (const [u, k] of [[ui.zoom, 'g_zoom'], [ui.track, 'g_track'], [ui.align, 'g_align'],
                        [ui.alignAngle, 'g_align_angle'], [ui.alignAngle2, 'g_align_angle2'], [ui.split, 'g_split']]) {
    u.value = S[k];
  }
  showAlign();
  clip = null;
  video.pause();
  const r = await fetch(`/api/clip?${q}`);
  const meta = await r.json();
  if (token !== loadToken) return;
  if (!r.ok) {
    status(`cannot load ${label}: ${meta.error}`);
    return;
  }
  const qv = `${q}&v=${meta.ver}`;                    // the clip's version: the browser may keep what it fetched
  const kp = new Float32Array(await (await fetch(`/api/keypoints?${qv}`)).arrayBuffer());
  if (token !== loadToken) return;
  const P = meta.persons.length, nk = kp.length / (P * J * 2);
  const c = {
    seq, label, kp, P, nk, persons: meta.persons, size: meta.size, info: meta.info, hasAudio: meta.has_audio,
    fps: meta.fps, vfps: meta.video_fps > 0 ? meta.video_fps : meta.fps,
    n: meta.frames > 0 ? Math.min(nk, meta.frames) : nk,     // keypoints can run a frame past the video
  };
  c.step = Math.max(1, Math.round(c.fps / 30));        // export: 50 fps -> every 2nd frame at 25 fps
  c.rate = c.fps / c.step;

  ui.person.visible = P > 1;                          // tracking always follows one person
  ui.person.setOptions(c.persons);
  c.hipY = c.persons.map((_, p) => {                  // mean height of the hips in the picture: far is higher
    const hip = COCO.indexOf('hip');
    let sy = 0, m = 0;
    for (let i = 0; i < nk; i++) { const y = kp[((i * P + p) * J + hip) * 2 + 1]; if (Number.isFinite(y)) { sy += y; m++; } }
    return m ? sy / m : 0;
  });
  for (const [u, key] of [[ui.splitTop, 'g_split_top'], [ui.splitBottom, 'g_split_bottom']]) {
    u.setOptions(['auto', ...c.persons]);
    if (S[key] !== 'auto' && !c.persons.includes(S[key])) S[key] = 'auto';
    u.value = S[key];
  }
  if (!c.persons.includes(S.g_person)) S.g_person = c.persons[0];
  storeTracking();
  save();
  ui.person.value = S.g_person;
  video.muted = true;
  video.loop = true;
  renderer.srcSize = meta.size;                        // keypoints are in the original's px (a light copy is smaller)
  video.src = `/video?${qv}`;
  const ok = await new Promise((resolve) => {
    const done = (v) => () => {
      video.removeEventListener('loadeddata', yes);
      video.removeEventListener('error', no);
      resolve(v);
    };
    const yes = done(true), no = done(false);
    video.addEventListener('loadeddata', yes);
    video.addEventListener('error', no);
  });
  if (token !== loadToken) return;
  if (!ok) {
    status(`the browser cannot play this video (${video.error?.message || 'error'})`);
    return;
  }
  ui.soundNote.text = c.hasAudio ? 'loading the sound …' : 'this clip has no sound';
  await sound.load(c.hasAudio ? `/audio?${qv}` : null).then((ok) => {
    if (token === loadToken) ui.soundNote.text = !c.hasAudio ? 'this clip has no sound' : ok ? '' : 'the sound did not load';
  }).catch((e) => { ui.soundNote.text = `the sound did not load (${e.message})`; });
  if (token !== loadToken) return;
  clip = c;
  rebuild();
  showSplit();
  showAlign();
  soundChanged();
  bar.seek.max = c.n - 1;
  showTrim();                                          // also the size
  showSource(c);
  cur = clamp(cur, ...trimOf(c));
  await seekTo(cur);
  if (token !== loadToken) return;
  show(cur);
  if (wantPlay) setPlaying(true);
}

// ------------------------------------------------------------------ playback
let lastUserSeek = -1e9;

/** The frame the video shows after a seek (seeks aim at the middle of a frame's display interval). */
const frameOfClock = () => clamp(Math.floor((video.currentTime - t0) * clip.vfps + 1e-6), 0, clip.n - 1);

/** Upload the frame the video shows now as frame i and draw it. */
function show(i) {
  if (i >= clip.n) {                                  // the keypoints end before the video does
    if (!video.paused && !autoNext()) {
      if (video.loop) video.currentTime = timeOf(trimOf(clip)[0]);
      else video.pause();
    }
    return;
  }
  cur = Math.max(i, 0);
  draw(true);
  showFrame(cur);
}

// Every frame the browser presents while playing. During a seek (Chrome) the callback can come before the
// new frame reaches WebGL, so seeks are drawn at `seeked` instead.
function onFrame(now, md) {
  video.requestVideoFrameCallback(onFrame);
  if (clip && !video.seeking) {
    const i = frameOf(md.mediaTime), [a, b] = trimOf(clip);
    if (!video.paused && performance.now() - lastUserSeek > 300) {
      if (i >= b && autoNext()) return;              // fullscreen: on to the next clip at the trim's end
      if (i > b || i < a) {
        video.currentTime = timeOf(a);                // playing loops inside the trim (frames past it not drawn)
        return;
      }
    }
    show(i);
    syncSound(md.mediaTime);
  }
}
if ('requestVideoFrameCallback' in HTMLVideoElement.prototype) video.requestVideoFrameCallback(onFrame);
video.addEventListener('seeked', () => { if (clip) show(frameOfClock()); });

function setPlaying(on) {
  wantPlay = on;
  showPlaying();
  if (!on) { video.pause(); return; }
  if (!clip) return;
  const [a, b] = trimOf(clip);
  if (video.ended || cur >= b || cur < a) video.currentTime = timeOf(a);
  video.play().catch((e) => {
    wantPlay = false;
    showPlaying();
    status(`playback did not start (${e.name}): press ▶`);
  });
}
const showPlaying = () => { bar.play.textContent = wantPlay ? '❚❚' : '▶'; };
video.addEventListener('play', () => { wantPlay = true; showPlaying(); });
video.addEventListener('pause', () => { if (!loading) { wantPlay = false; showPlaying(); } sound.stop(); });
video.addEventListener('seeking', () => sound.stop());

// ------------------------------------------------------------------ sound
const sound = new Sound();

/** After the sound was turned on or off. */
function soundChanged() {
  sound.set({ on: S.g_sound });
}

/** Keep the sound with the video: (re)start it when it is off by more than 60 ms (a seek, a loop, a stall). */
function syncSound(t) {
  if (!clip || video.paused || !clip.hasAudio) return;
  if (sound.suspended) { ui.soundNote.text = 'click the page to hear the sound'; return; }
  if (ui.soundNote.text.startsWith('click')) ui.soundNote.text = '';
  const at = sound.position();
  if (at == null || Math.abs(at - t) > 0.06) sound.start(t);
}

/** Load the clip d places on in the list (round it). */
function nextClip(d) {
  if (SEQS.length < 2) return;
  const at = Math.max(SEQS.indexOf(S.g_seq), 0);
  const seq = SEQS[(at + d + SEQS.length) % SEQS.length];
  ui.seq.value = seq;
  cur = 0;                                             // from its start (the trim's first frame)
  set('g_seq', seq, loadClip);
}

/** Fullscreen, playing, at the end of the trim: the next clip plays (round the list); false: loop as before
 *  (not fullscreen, a single clip, or a clip still loading). */
function autoNext() {
  if (!fullscreenElement() || loading || SEQS.length < 2) return false;
  nextClip(1);
  return true;
}

function seekUser(i) {
  if (!clip) return;
  lastUserSeek = performance.now();
  i = clamp(Math.round(i), 0, clip.n - 1);
  bar.seek.value = i;                                  // also when the seek came from a key or a trim handle
  video.currentTime = timeOf(i);
}

// Space plays / pauses, F toggles fullscreen, I / O put the trim's first / last frame at the frame on screen,
// ← / → step one frame (paused; Shift: 10); not while typing a number (a focused dropdown would otherwise
// jump to an entry starting with F, or open on Space), and the arrows not while a panel slider or dropdown
// has the focus (they move it). In fullscreen only Space and ← / → (the previous / next clip, round the list).
window.addEventListener('keydown', (e) => {
  const keys = ['Space', 'KeyF', 'KeyI', 'KeyO', 'ArrowLeft', 'ArrowRight'];
  if (!keys.includes(e.code) || e.metaKey || e.ctrlKey || e.altKey) return;
  const arrow = e.code.startsWith('Arrow'), full = !!fullscreenElement();
  if (full) {
    e.preventDefault();
    if (e.repeat) return;
    if (arrow) nextClip(e.code === 'ArrowRight' ? 1 : -1);
    else if (e.code === 'Space') setPlaying(video.paused);
    return;
  }
  if (e.repeat && !arrow) return;
  const a = document.activeElement;
  const typing = a && (a.tagName === 'TEXTAREA'
                       || (a.tagName === 'INPUT' && !['checkbox', 'range', 'color'].includes(a.type)));
  if (typing) return;
  if (arrow && a && a !== document.body && a !== bar.seek && (a.tagName === 'INPUT' || a.tagName === 'SELECT')) return;
  e.preventDefault();
  if (e.code === 'KeyF') toggleFullscreen();
  else if (e.code === 'KeyI') setTrim('in', cur);
  else if (e.code === 'KeyO') setTrim('out', cur);
  else if (arrow) {
    if (!clip) return;
    setPlaying(false);
    const base = performance.now() - lastUserSeek < 300 ? Number(bar.seek.value) : cur;   // keys held down
    seekUser(base + (e.code === 'ArrowRight' ? 1 : -1) * (e.shiftKey ? 10 : 1));
  } else setPlaying(video.paused);
}, true);

// ------------------------------------------------------------------ fullscreen
const frameEl = document.getElementById('frame');      // the canvas, with the video playing under it
const fullscreenElement = () => document.fullscreenElement ?? document.webkitFullscreenElement ?? null;

function toggleFullscreen() {
  if (fullscreenElement()) {
    (document.exitFullscreen ?? document.webkitExitFullscreen)?.call(document);
    return;
  }
  const request = frameEl.requestFullscreen ?? frameEl.webkitRequestFullscreen;
  if (!request) { status('this browser has no fullscreen for a page element'); return; }
  request.call(frameEl)?.catch?.((e) => status(`fullscreen refused: ${e.message}`));
}

let idleTimer = 0;
canvas.addEventListener('dblclick', () => toggleFullscreen());
const awake = () => {                                  // the cursor hides after a moment still in fullscreen
  frameEl.classList.remove('idle');
  clearTimeout(idleTimer);
  if (fullscreenElement()) idleTimer = setTimeout(() => frameEl.classList.add('idle'), 1500);
};
frameEl.addEventListener('mousemove', awake);
for (const ev of ['fullscreenchange', 'webkitfullscreenchange']) document.addEventListener(ev, () => { awake(); fitCanvas(); });
window.addEventListener('resize', () => { if (fullscreenElement()) fitCanvas(); });

/** The canvas at the screen's size in fullscreen (device px, no export frame), else the export's 1080x1350. */
function fitCanvas() {
  const full = fullscreenElement() === frameEl;
  const dpr = window.devicePixelRatio || 1;
  const w = full ? Math.round(frameEl.clientWidth * dpr) : EXPORT_W;
  const h = full ? Math.round(frameEl.clientHeight * dpr) : EXPORT_H;
  if (w === W && h === H) return;
  W = w; H = h; CX = W / 2; CY = H / 2; SCALE = H / EXPORT_H;
  for (const cv of [canvas, pointsCanvas]) { cv.width = W; cv.height = H; }
  renderer.resize(W, H);
  hold.key = '';                                       // draw the held frame again, at the new size
  hold.started = false;
  draw();
}

/** Seek (paused) to frame i; resolves at `seeked`, when WebGL gets the new frame, with its index. */
function seekTo(i) {
  return new Promise((resolve) => {
    let done = false;
    const finish = () => { if (!done) { done = true; resolve(frameOfClock()); } };
    video.addEventListener('seeked', finish, { once: true });
    setTimeout(finish, 5000);
    video.currentTime = timeOf(i);
  });
}

// ------------------------------------------------------------------ export
// The server renders the export from the clip file (the same drawing as here, frame by frame), so it runs at
// its own pace whatever the browser does; the page only starts it and shows the progress.
let exporting = false;
async function exportClip() {
  if (exporting) return;
  if (!clip) { status('wait until the clip is loaded'); return; }
  exporting = true;
  ui.export.disabled = true;
  try {
    const job = await postJSON('/api/export/start', { clip: clip.seq, state: { ...S } });
    for (;;) {
      await sleep(300);
      const st = await getJSON(`/api/export/status?id=${encodeURIComponent(job.id)}`);
      if (st.error) throw new Error(st.error);
      if (st.done) {
        status(`saved outputs/${st.file} (${st.frames} frames in ${st.seconds.toFixed(0)} s)`);
        break;
      }
      status(st.stage === 'sound' ? 'exporting: adding the sound' : `exporting ${st.frames}/${st.total}`);
    }
  } catch (e) {
    status(`export failed: ${e.message}`);
  } finally {
    exporting = false;
    ui.export.disabled = false;
  }
}

// ------------------------------------------------------------------ the original video
/** m:ss.s (h:mm:ss.s past an hour). */
function fmtTime(t) {
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60;
  const ss = sec.toFixed(1).padStart(4, '0');
  return h ? `${h}:${String(m).padStart(2, '0')}:${ss}` : `${m}:${ss}`;
}

/** The t= of a YouTube link, in seconds (t=317, t=5m17s), or null. */
function timeInLink(url) {
  const m = /[?&#]t=((?:\d+h)?(?:\d+m)?\d+(?:\.\d+)?s?)(?:&|$)/.exec(url);
  if (!m) return null;
  const p = /^(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s?$/.exec(m[1]);
  return p ? 3600 * (+p[1] || 0) + 60 * (+p[2] || 0) + +p[3] : null;
}

/** Time in the original video of clip frame i: the link's offset (the time of the prepared source file's first
 *  frame in the original) plus the frame's place in that file. */
function originalTime(c, i) {
  return (c.info?.link?.offset_s ?? 0) + ((c.info?.start_frame ?? 0) + i) / c.fps;
}

/** A link to the original at time t: YouTube's t= (whole seconds), else a media fragment. */
function originalUrl(c, t) {
  const link = c.info?.link;
  if (!link?.url) return null;
  if (link.video_id && /youtu/.test(link.url)) {
    return `https://www.youtube.com/watch?v=${link.video_id}&t=${Math.floor(t)}s`;
  }
  return `${link.url.split('#')[0]}#t=${t.toFixed(2)}`;
}

function showSource(c) {
  const link = c.info?.link;
  ui.source.href = link?.url ? () => originalUrl(c, originalTime(c, 0)) : null;
  ui.sourceAt.href = link?.url ? () => originalUrl(c, originalTime(c, clamp(cur, 0, c.n - 1))) : null;
  if (!link?.url) return;
  const who = [link.title, link.channel].filter(Boolean).join(' · ') || link.url;
  ui.source.text = `↗ ${who}  ${fmtTime(originalTime(c, 0))}–${fmtTime(originalTime(c, c.n))}`;
  ui.source.title = `${link.url}\n${c.info.credit ?? ''}`;
}

// ------------------------------------------------------------------ adding clips
let pollTimer = 0;
const seenDone = new Set();

async function addClip() {
  try {
    const job = await postJSON('/api/prepare/add', {
      url: ui.addUrl.value.trim(), start: ui.addStart.value, end: ui.addEnd.value, name: ui.addName.value.trim(),
      people: Number(ui.addPeople.value), names: ui.addNames.value, replace: ui.addReplace.value,
    });
    ui.addUrl.value = ui.addStart.value = ui.addEnd.value = ui.addName.value = ui.addNames.value = '';
    ui.addReplace.value = false;
    ui.jobs.text = `added ${job.name}`;
    pollJobs();
  } catch (e) {
    ui.jobs.text = `not added: ${e.message}`;
  }
}

async function pollJobs() {
  clearTimeout(pollTimer);
  let jobs = [];
  try { ({ jobs } = await getJSON('/api/prepare/list')); } catch { /* the server restarted */ }
  const icon = { queued: '…', running: '▶', done: '✓', failed: '✗', cancelled: '–' };
  ui.jobs.text = jobs.slice().reverse().map((j) => {
    const took = j.seconds != null ? ` ${Math.round(j.seconds)} s` : '';
    const what = j.state === 'done' ? 'ready: pick it in Clip > sequence' : j.line;
    return `${icon[j.state] ?? ''} ${j.name} (${fmtTime(j.start)}–${fmtTime(j.end)})${took}\n   ${what || j.state}`;
  }).join('\n');
  const fresh = jobs.filter((j) => j.state === 'done' && !seenDone.has(j.id));
  if (fresh.length) {
    fresh.forEach((j) => seenDone.add(j.id));
    const { clips } = await getJSON('/api/clips');
    SEQS.splice(0, SEQS.length, ...clips);
    ui.seq.setOptions(SEQS);
    if (fresh.some((j) => j.name === S.g_seq)) loadClip();          // a replaced clip that is on screen
  }
  if (jobs.some((j) => j.state === 'queued' || j.state === 'running')) pollTimer = setTimeout(pollJobs, 1500);
}

// for tests and the console
window.viewer = { S, renderer, video, sound, draw, seekTo, get clip() { return clip; }, get cur() { return cur; } };

loadClip();
getJSON('/api/prepare/list').then(({ jobs }) => { jobs.forEach((j) => j.state === 'done' && seenDone.add(j.id)); pollJobs(); })
  .catch(() => {});
