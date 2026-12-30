import { build } from "../viewer/tests/build.ts";
import { Episode } from "../viewer/src/episode.ts";
import { Event } from "../viewer/src/grid.ts";
import type { Replay } from "../viewer/src/replay.ts";
import { differences, names } from "../viewer/src/words.ts";

const one = build(["X.G"], [{ cell: [0, 0, 0], load: [0, 0, -1], events: [0, Event.STOWED] }]);
const shown = new Episode("", one);
console.log("C. carried from the start and put down in step 2: shelf in cell 0 at 0, 1, 2 =", [0, 1, 2].map((s) => shown.shelfAt(0, s)), "(should be -1, -1, 0)");
const by = (more: object): Replay => ({
  ...one,
  author: {
    ...one.author,
    players: { ...one.author.players, controller: { name: "policy", options: {} } },
    weights: { sha256: "aa", run: "mappo", training_seed: 3, decisions: 10, commit: "", ...more },
  },
});
console.log("B. two policies:", names([by({}), by({ sha256: "bb", run: "ippo", decisions: 99 })]));
console.log("D. rules_version 1 and 2:", differences(one, { ...one, recipe: { ...one.recipe, rules_version: 2 } }));
