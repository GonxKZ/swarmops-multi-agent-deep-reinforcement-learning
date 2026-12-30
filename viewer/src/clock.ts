// Which step is being shown. It has no timer of its own: the page tells it how much time has gone by.

const LONGEST_PAUSE = 250; // ms. More than this between two frames means that nobody was looking

export class Clock {
  position = 0; // between two steps while it plays
  speed = 8; // steps per second
  #playing = false;
  #last: number;

  constructor(last: number) {
    this.#last = last;
  }

  get playing(): boolean {
    return this.#playing;
  }

  get step(): number {
    return Math.floor(this.position);
  }

  get last(): number {
    return this.#last;
  }

  set last(last: number) {
    this.#last = last;
    this.position = Math.min(this.position, last);
  }

  play(): void {
    if (this.position >= this.#last) this.position = 0;
    this.#playing = true;
  }

  pause(): void {
    this.go(Math.round(this.position));
  }

  go(step: number): void {
    this.#playing = false;
    this.position = Math.min(Math.max(step || 0, 0), this.#last);
  }

  /** The first frame may have begun a little before somebody pressed the button: less than nothing is nothing. */
  advance(milliseconds: number): void {
    if (!this.#playing) return;
    this.position += (this.speed * Math.min(Math.max(milliseconds, 0), LONGEST_PAUSE)) / 1000;
    if (this.position >= this.#last) this.go(this.#last);
  }
}
