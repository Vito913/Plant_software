"use strict";
// The simulation tab: the knobs of the simulated room and what they do. It uses the helpers of page.js.

const KNOBS = [ // title, then for each knob: name, label, step, how its value is told
  ["Light", [
    ["lamp_lux", "Grow lamp", 10, (value) => (value ? `${value} lux` : "off")],
    ["lamp_on", "Grow lamp goes on"],
    ["lamp_off", "Grow lamp goes off"],
    ["daylight", "Daylight that reaches it", 0.005, (value) => `${(100 * value).toFixed(1)}%`],
    ["own_lamp_lux", "Its own lamp by day", 50, (value) => `${value} lux`],
    ["own_lamp_night_lux", "Its own lamp at night, at most", 10, (value) => (value ? `${value} lux` : "off")],
  ]],
  ["Warmth", [
    ["heating_day", "Heating by day", 0.5, (value) => `${value} °C`],
    ["heating_night", "Heating at night", 0.5, (value) => `${value} °C`],
    ["warmer", "Weather outside", 0.5, (value) => (value ? `${Math.abs(value)} °C ${value > 0 ? "warmer" : "colder"}` : "as the season")],
  ]],
  ["Care", [
    ["waters_below", "Caretaker waters when the soil is below", 1, (value) => (value ? `${value}%` : "never")],
    ["mists_below", "Caretaker mists when the air is below", 1, (value) => (value ? `${value}%` : "never")],
  ]],
];
const CHARTS = [ // what, title, unit, least range of the axis
  ["light", "Light", " lux", [0, 1000]],
  ["soil_moisture", "Soil moisture", "%", [0, 70]],
  ["temperature", "Temperature", " °C", [10, 32]],
  ["humidity", "Humidity", "%", [20, 90]],
];
const LACKS = { water: "Water", warmth: "Warmth", air_moisture: "Moist air", light: "Light by day", rest: "Darkness at night" };
const LOOK_EVERY = 60000; // the room sends once a minute
const WAIT = 200; // milliseconds after the last move before a new forecast is asked
const BOX = { width: 560, // narrower on a phone, so that its words stay readable
  height: 150, left: 44, right: 8, top: 8, bottom: 20 };
const GAP = 1800000; // a line is not drawn over a longer silence

let simulation = null; // what the server told last
let changed = {}; // knobs that were moved and not applied
let ahead = null; // the forecast with those
let simulationTimer = 0, forecastTimer = 0, asked = 0, aimed = null;
let drawnCharts = [];

const drawing = (tag, attributes, text) => {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  if (text) element.textContent = text;
  return element;
};
const note = (text, className = "") => { at("knobs-note").textContent = text; at("knobs-note").className = className; };
const wanted = () => ({ ...simulation.knobs, ...changed });
const isChanged = () => Object.keys(changed).length > 0;

async function lookAtSimulation() {
  clearTimeout(simulationTimer);
  if (at("view-simulation").hidden) return;
  try {
    simulation = await ask("/api/simulation");
    dropSame();
    if (!at("knobs").childElementCount) makeKnobs();
    showKnobValues();
    await lookAhead();
  } catch (error) {
    note(`The simulation cannot be shown: ${error.message}`, "alarm");
  }
  clearTimeout(simulationTimer);
  simulationTimer = setTimeout(lookAtSimulation, LOOK_EVERY);
}

function dropSame() { // a knob that was moved back is not a change
  changed = Object.fromEntries(Object.entries(changed).filter(([name, value]) => value !== simulation.knobs[name]));
}

// ---------- knobs ----------

function makeKnobs() {
  at("knobs").replaceChildren(...KNOBS.map(([title, knobs]) => {
    const group = make("fieldset");
    group.append(make("legend", title), ...knobs.map(([name, text, step]) => makeKnob(name, text, step)));
    return group;
  }));
}

function makeKnob(name, text, step) {
  const box = make("div", "", "knob"), label = make("label"), input = make("input");
  Object.assign(input, { id: `knob-${name}`, type: step ? "range" : "time", required: true });
  if (step) [input.min, input.max, input.step] = [...simulation.limits[name], step];
  label.htmlFor = input.id;
  label.append(make("span", text), ...(step ? [make("output")] : []));
  input.addEventListener("input", () => {
    if (!input.value) return; // a time that is half typed
    changed[name] = step ? Number(input.value) : input.value;
    dropSame();
    showKnobValues(name);
    clearTimeout(forecastTimer);
    forecastTimer = setTimeout(lookAhead, WAIT);
  });
  box.append(label, input);
  return box;
}

function showKnobValues(moving) {
  const values = wanted();
  for (const [name, , , tell] of KNOBS.flatMap(([, knobs]) => knobs)) {
    const input = at(`knob-${name}`), box = input.parentElement;
    if (name !== moving && document.activeElement !== input) input.value = values[name];
    box.classList.toggle("is-changed", name in changed);
    if (!tell) continue; // a time shows itself
    const told = tell(values[name]);
    box.querySelector("output").textContent = told;
    input.setAttribute("aria-valuetext", told);
  }
  at("knobs-apply").disabled = at("knobs-undo").disabled = !isChanged();
}

function setKnobs(values) {
  changed = { ...values };
  dropSame();
  document.activeElement?.blur?.();
  showKnobValues();
  return lookAhead();
}

at("knobs-undo").addEventListener("click", () => { note(""); return setKnobs({}); });
at("knobs-usual").addEventListener("click", () => {
  if (!simulation) return;
  setKnobs(simulation.usual);
  note(isChanged() ? "These are the usual settings. Apply them to use them." : "It has the usual settings already.");
});

at("knobs-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!simulation || !isChanged()) return;
  const sent = { ...changed };
  at("knobs-apply").disabled = true;
  try {
    simulation = await ask("/api/simulation", sent);
    dropSame();
    note("Applied. Its sensors notice it within a minute.");
  } catch (error) {
    note(`Not applied: ${error.message}`, "alarm");
  }
  showKnobValues();
  await lookAhead();
});

// ---------- forecast ----------

async function lookAhead() {
  clearTimeout(forecastTimer);
  const mine = ++asked; // an older answer that comes late is dropped
  if (!isChanged()) {
    ahead = null;
    return showAhead();
  }
  at("charts").className = "is-old";
  try {
    const { forecast } = await ask("/api/simulation/forecast", changed);
    if (mine !== asked) return;
    ahead = forecast;
  } catch (error) {
    if (mine !== asked) return;
    ahead = null;
    note(`No forecast: ${error.message}`, "alarm");
  }
  showAhead();
}

function showAhead() {
  at("charts").className = "";
  at("key-changed").hidden = !ahead;
  BOX.width = matchMedia("(max-width: 30rem)").matches ? 340 : 560;
  drawnCharts = CHARTS.map((one) => drawChart(...one));
  at("charts").replaceChildren(...drawnCharts.map((one) => one.box));
  tellPoint();
  showLacks();
}

function showLacks() {
  const hours = (points, need) => points.slice(1).filter((point) => point.unmet.includes(need)).length / 2; // a point each half hour
  const cells = (tag, texts) => {
    const row = make("tr");
    row.append(...texts.map((text) => make(tag, text)));
    return row;
  };
  list("lacks-head", [cells("th", ["Need", "As it is", ...(ahead ? ["With your changes"] : [])])]);
  list("lacks", Object.entries(LACKS).map(([need, name]) => {
    const told = [simulation.forecast, ahead].filter(Boolean).map((points) => hours(points, need));
    const row = cells("td", [name, ...told.map((count) => (count ? `${count} h` : "none"))]);
    told.forEach((count, index) => { if (count) row.children[index + 1].className = "alarm"; });
    return row;
  }));
}

// ---------- charts ----------

const isLight = (what) => what === "light";
const scaled = (what, value) => (isLight(what) ? Math.log10(1 + value) : value); // light is seen in ratios

function ticksOf(what, [low, high]) {
  if (isLight(what)) return [0, 10, 100, 1000, 10000, 100000].filter((value) => value <= high);
  const step = high - low > 50 ? 20 : 10;
  return Array.from({ length: Math.floor(high / step) - Math.ceil(low / step) + 1 }, (_, index) => (Math.ceil(low / step) + index) * step);
}

function drawChart(what, title, unit, least) {
  const { measured, forecast, comfort } = simulation;
  const all = [...measured, ...forecast, ...(ahead || [])].filter((point) => point[what] !== null && point[what] !== undefined);
  const values = all.map((point) => point[what]);
  const range = [Math.min(least[0], ...values), Math.max(least[1], ...values)];
  const now = new Date(forecast[0].time).getTime(), start = now - 24 * 3600000, end = new Date(forecast.at(-1).time).getTime();
  const x = (time) => BOX.left + (BOX.width - BOX.left - BOX.right) * (time - start) / (end - start);
  const [bottom, top] = range.map((value) => scaled(what, value));
  const y = (value) => BOX.height - BOX.bottom - (BOX.height - BOX.top - BOX.bottom) * (scaled(what, value) - bottom) / (top - bottom);
  const svg = drawing("svg", { viewBox: `0 0 ${BOX.width} ${BOX.height}`, role: "img", tabindex: 0, "aria-label": `${title}, last day and next two days. Arrow keys read the values.` });
  const across = (value, name) => drawing("line", { class: name, x1: BOX.left, x2: BOX.width - BOX.right, y1: y(value), y2: y(value) });

  if (!isLight(what)) {
    const [low, high] = [Math.max(comfort[what][0], range[0]), Math.min(comfort[what][1], range[1])];
    svg.append(drawing("rect", { class: "comfort", x: BOX.left, y: y(high), width: BOX.width - BOX.left - BOX.right, height: y(low) - y(high) }));
  }
  for (const value of ticksOf(what, range)) svg.append(across(value, "grid"), drawing("text", { x: BOX.left - 6, y: y(value) + 4, "text-anchor": "end" }, String(value)));
  if (isLight(what)) svg.append(across(comfort.day_light_lux, "limit"), across(comfort.night_light_lux, "limit"));
  const midnight = new Date(start);
  midnight.setHours(24, 0, 0, 0);
  for (; midnight.getTime() < end; midnight.setDate(midnight.getDate() + 1)) {
    const place = x(midnight.getTime());
    svg.append(drawing("line", { class: "grid", x1: place, x2: place, y1: BOX.top, y2: BOX.height - BOX.bottom }));
    if (place < BOX.width - 60) svg.append(drawing("text", { x: place + 4, y: BOX.height - 5 }, midnight.toLocaleDateString([], { weekday: "short", day: "numeric" })));
  }
  svg.append(drawing("line", { class: "now", x1: x(now), x2: x(now), y1: BOX.top, y2: BOX.height - BOX.bottom }));

  const line = (points, name) => {
    let last = -Infinity, path = "";
    for (const point of points) {
      const time = new Date(point.time).getTime(), value = point[what];
      if (value === null || value === undefined || time < start) continue;
      path += `${time - last > GAP ? "M" : "L"}${x(time).toFixed(1)} ${y(value).toFixed(1)}`;
      last = time;
    }
    svg.append(drawing("path", { class: name, d: path }));
  };
  line(measured, "line");
  line(forecast, "line");
  if (ahead) line(ahead, "line changed");

  const aim = drawing("line", { class: "aim", y1: BOX.top, y2: BOX.height - BOX.bottom, visibility: "hidden" });
  svg.append(aim);
  const move = (time) => { aimed = Math.min(end, Math.max(start, time)); tellPoint(); };
  svg.addEventListener("pointermove", (event) => {
    const frame = svg.getBoundingClientRect();
    const place = (event.clientX - frame.left) / frame.width * BOX.width;
    move(start + (place - BOX.left) / (BOX.width - BOX.left - BOX.right) * (end - start));
  });
  svg.addEventListener("pointerleave", () => { aimed = null; tellPoint(); });
  svg.addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -GAP, ArrowRight: GAP }[event.key];
    if (!step) return;
    event.preventDefault();
    move((aimed ?? now) + step);
  });
  svg.addEventListener("blur", () => { aimed = null; tellPoint(); });

  const box = make("div"), head = make("p", "", "chart-head"), told = make("span");
  head.append(make("strong", title), told);
  box.append(head, svg);
  if (isLight(what)) box.append(make("p", `Dashed: ${comfort.day_light_lux} lux is enough by day, more than ${comfort.night_light_lux} lux disturbs its night.`, "quiet"));
  const say = (point) => (point?.[what] === null || point?.[what] === undefined ? "not measured" : `${Math.round(10 * point[what]) / 10}${unit}`);
  const closest = (points, time) => points.reduce((best, point) => (Math.abs(new Date(point.time) - time) < Math.abs(new Date(best.time) - time) ? point : best), points[0]);
  const tell = () => { // the same moment on every chart
    const time = aimed ?? now, isPast = time < now, point = closest(isPast ? measured : forecast, time);
    const isKnown = point && Math.abs(new Date(point.time) - time) <= GAP;
    aim.setAttribute("visibility", aimed === null ? "hidden" : "visible");
    aim.setAttribute("x1", x(time));
    aim.setAttribute("x2", x(time));
    const other = ahead && !isPast ? `, with your changes ${say(closest(ahead, time))}` : "";
    told.textContent = `${aimed === null ? "Now" : clock(time)}: ${say(isKnown ? point : null)}${other}`;
  };
  return { box, tell };
}

function tellPoint() {
  for (const chart of drawnCharts) chart.tell();
}

showTab();
