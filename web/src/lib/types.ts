export type Tyre = 'S' | 'M' | 'H' | 'I' | 'W' | '?';

/** Tyre and number of laps on it. */
export type Stint = [Tyre, number];

export interface RaceSummary {
  slug: string;
  year: number;
  round: number;
  event: string;
  place: string;
  country: string;
  circuit: string;
  track: string;
  date: string;
  wet: boolean;
  tyreData: boolean;
  scored: boolean;
  laps: number;
  winner: string | null;
  winnerPlan: Stint[] | null;
  stops: number;
  /** Average stops of the cars that finished. */
  perCar: number | null;
  /** Laps under a safety car or virtual safety car. */
  neutral: number;
  /** Seconds a normal stop costs at this circuit. */
  pitTime: number;
  flagged: number | null;
  /** Stops that got a "box" call. */
  boxed: number | null;
  scoredStops: number | null;
}

/** One entry per completed lap in every array and string. */
export interface Driver {
  code: string;
  name: string;
  team: string;
  color: string;
  grid: number | null;
  finish: number | null;
  classified: string;
  status: string;
  lap: number[];
  pos: (number | null)[];
  gap: (number | null)[];
  tyre: string;
  age: number[];
  chance: (number | null)[];
  /** If the car stops: chance of soft, medium, hard, in percent. */
  mix: ([number, number, number] | null)[];
  drop: (number | null)[];
  /** After a stop now: index of the car ahead on track, and the gap to it. */
  behind: ([number, number] | null)[];
  why: ([number, number][] | null)[];
  stops: number[];
  plan: Stint[];
}

export interface Race extends RaceSummary {
  sc: number[];
  vsc: number[];
  reasons: string[];
  drivers: Driver[];
}

/** Same order and lap indexing as Race.drivers. */
export interface DriverDetail {
  code: string;
  time: (number | null)[];
  clean: string;
  clock: (number | null)[];
  wear: (number | null)[];
}

export interface Wear {
  stints: number;
  average: number;
  longest: number;
  measured: number;
  loss: number | null;
  curve: [number, number][];
}

export interface Battle {
  kind: 'undercut' | 'overcut';
  chaser: string;
  target: string;
  chaserLap: number;
  targetLap: number;
  place: number;
  before: number;
  after: number;
  worked: boolean;
}

export interface Quali { code: string; name: string; team: string; position: number; q1: number | null; q2: number | null; q3: number | null }
export interface SprintRow { code: string; name: string; team: string; grid: number; position: number; classified: string; points: number }

export interface RaceDetail {
  temp: [number, number] | null;
  best: { code: string; lap: number; time: number } | null;
  wear: Partial<Record<'SOFT' | 'MEDIUM' | 'HARD', Wear>>;
  battles: Battle[];
  quali: Quali[];
  sprint: SprintRow[];
  drivers: DriverDetail[];
}

export interface SeasonDriver {
  code: string; name: string; team: string; color: string; points: number;
  perRace: number[]; finishes: (number | string | null)[];
  wins: number; podiums: number; scored: number; poles: number; fastest: number; retired: number; races: number;
  avgFinish: number | null; avgGrid: number | null; gained: number;
}
export interface SeasonTeam { name: string; color: string; points: number; wins: number; podiums: number; drivers: string[] }
export interface Duel { team: string; drivers: [string, string]; shared: number; race: [number, number]; quali: [number, number]; points: [number, number] }
export interface Season {
  year: number;
  complete: boolean;
  rounds: { round: number; name: string; date: string; sprint: boolean; slug: string | null }[];
  drivers: SeasonDriver[];
  teams: SeasonTeam[];
  duels: Duel[];
}

/** Test results of one season's dry races, and of its wet ones apart. */
export interface SeasonScore extends Score {
  year: number;
  wet: Score | null;
}

export interface Score {
  races: number;
  laps: number;
  base_rate: number;
  auc: number;
  precision: number;
  recall: number;
  stops: number;
  stops_flagged: number;
  /** Share of alerts with a stop within six laps: right, or a little early. */
  within_6_laps: number;
  reliability: { predicted: number; observed: number; laps: number }[];
  /** The same for the stronger call. */
  box: { alerts: number; precision: number; stops_flagged: number };
}

export interface ModelInfo {
  /** From here a stop is likely... */
  threshold: number;
  /** ...and from here the site says "box". */
  box: number;
  window: number;
  reasons: [string, number][];
  seasons: SeasonScore[];
}

export interface TrackData {
  /** Metres round the lap. */
  length: number;
  /** Points at equal distances from the start line: x, y and height in metres. */
  track: [number, number, number][];
  /** Degrees to turn the map to the way it is usually drawn. */
  rotation: number;
  /** Corner number and metres round the lap. */
  corners: [string, number][];
  /** Metres round the lap, lap, who, past whom, for which place, 1 if still ahead at the line. */
  passes: [number, number, string, string, number, 0 | 1][];
  /** Changes of position left out, by reason. */
  skipped: Partial<Record<'start' | 'neutral' | 'pits' | 'slow' | 'swaps' | 'unclear', number>>;
  /** Share of the race with car positions, given only when it is too little to place the overtakes. */
  covered?: number;
}
