import assert from "node:assert/strict";
import { test } from "node:test";
import { Clock } from "../src/clock.ts";

test("time goes on at the chosen speed, and only while it plays", () => {
  const clock = new Clock(100);
  clock.speed = 4;
  clock.advance(1000);
  assert.equal(clock.position, 0);
  clock.play();
  clock.advance(250);
  assert.equal(clock.position, 1);
  clock.advance(125);
  assert.equal(clock.position, 1.5);
  assert.equal(clock.step, 1);
});

test("it stops at the end, and playing again begins from the start", () => {
  const clock = new Clock(3);
  clock.speed = 16;
  clock.play();
  clock.advance(250);
  assert.deepEqual([clock.position, clock.playing], [3, false]);
  clock.play();
  assert.deepEqual([clock.position, clock.playing], [0, true]);
});

test("a pause leaves everybody in a cell, and not between two", () => {
  const clock = new Clock(100);
  clock.speed = 10.4;
  clock.play();
  clock.advance(250);
  assert.equal(clock.position, 2.6);
  clock.pause();
  assert.deepEqual([clock.position, clock.playing], [3, false]);
});

test("going to a step stops it, and there is nothing before the first one or after the last one", () => {
  const clock = new Clock(10);
  clock.play();
  for (const [wanted, found] of [
    [4, 4],
    [-1, 0],
    [11, 10],
    [Number.NaN, 0],
  ] as const) {
    clock.go(wanted);
    assert.deepEqual([clock.position, clock.playing], [found, false]);
  }
});

test("a page that comes back after a while does not leap ahead", () => {
  const clock = new Clock(1000);
  clock.speed = 10;
  clock.play();
  clock.advance(60_000); // the browser had stopped it: nobody was looking
  assert.equal(clock.position, 2.5);
});

test("a longer or a shorter episode keeps the step if it has it", () => {
  const clock = new Clock(10);
  clock.go(8);
  clock.last = 20;
  assert.equal(clock.position, 8);
  clock.last = 5;
  assert.equal(clock.position, 5);
});

test("a frame that began before somebody pressed the button does not go back", () => {
  const clock = new Clock(10);
  clock.play();
  clock.advance(-5);
  assert.equal(clock.position, 0);
});
