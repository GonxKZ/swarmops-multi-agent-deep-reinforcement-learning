// The numbers of `swarmops.contracts.grid`. A test in Python compares both, because they are part of the file.

export const Event = {
  MOVED: 1 << 0,
  TURNED: 1 << 1,
  LIFTED: 1 << 2,
  STOWED: 1 << 3,
  DELIVERED: 1 << 4,
  HIT_WALL: 1 << 5,
  HIT_SHELF: 1 << 6,
  LOST_RACE: 1 << 7,
  SWAP: 1 << 8,
  QUEUED: 1 << 9,
  DEPLETED: 1 << 10,
  CHARGING: 1 << 11,
  INVALID: 1 << 12,
  BUSY: 1 << 13,
  FAULT: 1 << 14,
  DRAGGED: 1 << 15,
} as const;

/** Clockwise from the top of the plan. */
export const HEADINGS = ["north", "east", "south", "west"];

/** The marks of a plan. */
export const Mark = { FLOOR: ".", WALL: "#", STORAGE: "X", STATION: "G", CHARGER: "C" } as const;
