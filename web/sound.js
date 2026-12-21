// The clip's own sound, played in step with the video (the video element stays muted): a decoded buffer played
// from the clip time the video shows, through a gain that turns it on or off. viewer.py (sound_of) puts the same
// sound into the export.

export class Sound {
  constructor() {
    this.ctx = null;
    this.buf = null;
    this.src = null;
    this.c0 = 0;            // context time at which the source started …
    this.t0 = 0;            // … from this clip time
    this.on = true;
  }

  _graph() {
    if (this.ctx) return;
    const ctx = this.ctx = new AudioContext();
    this.master = new GainNode(ctx, { gain: this.on ? 1 : 0 });
    this.master.connect(ctx.destination);
    for (const ev of ['pointerdown', 'keydown']) window.addEventListener(ev, () => ctx.resume(), true);
  }

  get suspended() { return this.ctx?.state === 'suspended'; }

  /** Load a clip's sound (null: the clip has none). */
  async load(url) {
    this.stop();
    this.buf = null;
    if (!url) return false;
    this._graph();
    const r = await fetch(url);
    if (!r.ok) return false;
    this.buf = await this.ctx.decodeAudioData(await r.arrayBuffer());
    return true;
  }

  /** { on }: heard or not (at once). */
  set({ on }) {
    this.on = on;
    if (this.ctx) this.master.gain.setValueAtTime(on ? 1 : 0, this.ctx.currentTime);
  }

  /** Play from clip time t (seconds). */
  start(t) {
    this.stop();
    if (!this.buf || !this.ctx || t >= this.buf.duration) return;
    const src = this.src = new AudioBufferSourceNode(this.ctx, { buffer: this.buf });
    src.connect(this.master);
    this.c0 = this.ctx.currentTime + 0.01;
    this.t0 = t;
    src.start(this.c0, t);
  }

  stop() {
    if (!this.src) return;
    try { this.src.stop(); } catch { /* not started */ }
    this.src.disconnect();
    this.src = null;
  }

  /** Clip time the sound is at now (null when not playing). */
  position() {
    return this.src ? this.t0 + (this.ctx.currentTime - this.c0) : null;
  }
}
