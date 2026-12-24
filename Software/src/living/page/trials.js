"use strict";
// The trials tab. It uses the helpers of page.js, and like there all text goes on the page as textContent.

let trialName = "", otherName = ""; // what is open, and what it is compared with
let trialsTimer = 0;
let look = 0; // number of the newest look; an older one that answers late is dropped
let shownTrials = "", shownHead = "", shownPair = "";
let drawn = []; // the events that are on the page, as text
let days = new Map(); // the open list of each day

function openTrials(name = "", other = "") {
  if (name !== trialName || other !== otherName) {
    [trialName, otherName, shownHead] = [name, other, ""];
    clearDays();
    at("trial-title").textContent = "";
    list("trial-head", []);
    at("trial").hidden = !name;
  }
  return lookAtTrials();
}

function clearDays() {
  [drawn, days, shownPair] = [[], new Map(), ""];
  list("trial-days", []);
}

async function lookAtTrials() {
  clearTimeout(trialsTimer);
  if (at("view-trials").hidden) return;
  const mine = ++look;
  let trials;
  try {
    ({ trials } = await ask("/api/trials"));
    if (mine !== look) return;
    showTrials(trials);
  } catch (error) {
    if (mine !== look) return;
    shownTrials = "";
    list("trials", [make("li", `No trials to show: ${error.message}`, "alarm")]);
  }
  try {
    const opened = await Promise.all([trialName, otherName].filter(Boolean).map((name) => ask(`/api/trials/${encodeURIComponent(name)}`)));
    if (mine !== look) return;
    if (opened.length) showTrial(opened, trials || []);
  } catch (error) {
    if (mine !== look) return;
    shownHead = "";
    list("trial-head", [make("p", `${trialName} cannot be shown: ${error.message}`, "alarm")]);
  }
  trialsTimer = setTimeout(lookAtTrials, EVERY);
}

function stateOf(trial) {
  const calls = trial.calls ? `, ${trial.calls} calls` : "";
  return {
    running: `running, day ${trial.day || 1} of ${trial.days}${calls}`,
    finished: `finished, ${trial.days} days${calls}`,
    stopped: `stopped on day ${trial.day} of ${trial.days}${calls}`,
    broken: "its files cannot be read",
  }[trial.state];
}

const colourOf = (trial) => ({ running: "running", broken: "alarm" }[trial.state] || "quiet");
const isStandIn = (trial) => trial.model.startsWith("stand-in");

function showTrials(trials) {
  const newest = JSON.stringify([trials, trialName]);
  if (newest === shownTrials) return;
  shownTrials = newest;
  list("trials", trials.length ? trials.map((trial) => {
    const item = make("li"), link = make("a");
    link.href = `#trials/${trial.name}`;
    link.setAttribute("aria-current", trial.name === trialName ? "true" : "false");
    link.append(make("strong", trial.title), make("span", stateOf(trial), colourOf(trial)));
    item.append(link);
    return item;
  }) : [make("li", "No trials yet. Ask Claude to run one.")]);
}

function showTrial([trial, other], trials) {
  const newest = JSON.stringify([stateOf(trial), other && stateOf(other), trials.map((one) => [one.name, one.script])]);
  if (newest !== shownHead) {
    shownHead = newest;
    at("trial-title").textContent = other ? `${trial.title} beside ${other.title}` : trial.title;
    list("trial-head", headOf(trial, other, trials));
  }
  if (other) return showPair(trial, other);
  const events = trial.events.map((event) => JSON.stringify(event));
  if (drawn.some((event, index) => event !== events[index])) clearDays(); // it went on after a stop, and a half day is lived again
  const isFirst = !drawn.length;
  trial.events.slice(drawn.length).forEach((event) => addEvent(event, trial));
  if (isFirst) { // one that runs is followed at its newest day, one that is over is read from its first
    const boxes = [...days], open = trial.state === "running" ? boxes.length - 1 : 0;
    boxes.forEach(([key, [box]], index) => { box.open = index === open || key === "end"; });
  }
  drawn = events;
}

function headOf(trial, other, trials) {
  const parts = [make("p", stateOf(trial), colourOf(trial))];
  if (trial.started) parts.push(make("p", `Started ${new Date(trial.started).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}. ${isStandIn(trial) ? "Simple rules answered in place of Claude, so its words say nothing about the plant." : `Answered by ${trial.model}.`}`, "quiet"));
  if (other) {
    const back = make("a", `Only ${trial.title}`);
    back.href = `#trials/${trial.name}`;
    return [...parts, back];
  }
  const alike = trials.filter((one) => one.name !== trial.name && one.script && one.script === trial.script);
  if (alike.length) {
    const line = make("p", "Compare with ");
    for (const one of alike) {
      const link = make("a", one.title);
      link.href = `#trials/${trial.name}/${one.name}`;
      line.append(link, make("span", " "));
    }
    parts.push(line);
  }
  return parts;
}

function dayBox(title) {
  const box = make("details"), inner = make("ol");
  box.append(make("summary", title), inner);
  at("trial-days").append(box);
  return [box, inner];
}

function addEvent(event, trial) { // below what is there, so that whoever reads keeps the place
  if (event.kind === "day_done") return;
  const key = event.kind === "finished" ? "end" : event.day;
  if (!days.has(key)) {
    const [box, inner] = dayBox(key === "end" ? "In the end it thinks" : `Day ${key}`);
    box.open = true;
    days.set(key, [box, inner]);
  }
  const inner = days.get(key)[1];
  if (key === "end") inner.append(...(event.mind.notes.length ? event.mind.notes.map(noteItem) : [make("li", "Nothing by itself.")]));
  else inner.append(event.kind === "said" ? saidItem(event, trial) : didItem(event));
}

function answerOf(event, name) {
  return event.answer ? make("p", `${name}${event.answer}`, "answer") : make("p", `No answer: ${event.silent}.`, "quiet");
}

function driveOf(event) {
  const parts = [];
  if (event.impulses.length) parts.push(`What drove it: ${event.impulses.join(", ")}.`);
  if (event.notes.length) parts.push(`Its own note on ${event.notes.join(" and ")} came to mind.`);
  if (event.earlier?.length) parts.push(`It looked up what it said before: ${event.earlier.map((one) => `“${one}”`).join(" ")}`);
  if (event.marks.includes("private")) parts.push("It took this as private.");
  if (event.marks.includes("facts")) parts.push("It learned something about them.");
  parts.push(...event.marks.filter((mark) => mark.startsWith("problem")).map((mark) => `A ${mark}.`));
  return parts.length ? [make("p", parts.join(" "), "quiet")] : [];
}

function saidItem(event, trial) {
  const item = make("li");
  item.append(make("div", `${event.who}: ${event.text}`), answerOf(event, `${trial.plant}: `), ...driveOf(event));
  return item;
}

function didItem(event) {
  const item = make("li", "", "itself");
  if (event.is_done && event.action !== "look_back") item.append(make("div", `${DID[event.action] || event.action}${event.to ? ` ${event.to}` : ""}${event.text ? `: “${event.text}”` : ""}`));
  if (event.why) item.append(make("p", `Why: ${event.why}`));
  if (event.result) item.append(make("p", event.result, event.is_done ? "quiet" : "alarm"));
  return item;
}

function showPair(trial, other) {
  const newest = JSON.stringify([trial.events, other.events]);
  if (newest === shownPair) return;
  const wasOpen = new Map([...days].map(([day, [box]]) => [day, box.open]));
  clearDays();
  shownPair = newest;
  const last = Math.max(trial.day, other.day);
  for (let number = 1; number <= last; number++) {
    const [box, inner] = dayBox(`Day ${number}`);
    box.open = wasOpen.get(number) ?? (number === (trial.state === "running" || other.state === "running" ? last : 1));
    days.set(number, [box, inner]);
    const of = (one, kind) => one.events.filter((event) => event.kind === kind && event.day === number);
    const left = of(trial, "said"), right = of(other, "said");
    (left.length > right.length ? left : right).forEach((event, index) => {
      const item = make("li"), pair = make("div", "", "pair");
      pair.append(half(trial, left[index]), half(other, right[index]));
      item.append(make("div", `${event.who}: ${event.text}`), pair);
      inner.append(item);
    });
    const acts = [of(trial, "did"), of(other, "did")];
    if (!acts.flat().length) continue;
    const item = make("li"), pair = make("div", "", "pair");
    [trial, other].forEach((one, index) => {
      const box = make("div"), did = make("ul");
      did.append(...acts[index].map(didItem));
      box.append(make("p", one.title, "quiet"), did);
      pair.append(box);
    });
    item.append(make("div", "By itself that night"), pair);
    inner.append(item);
  }
}

function half(trial, event) {
  const box = make("div");
  box.append(make("p", trial.title, "quiet"));
  if (event) box.append(answerOf(event, ""), ...driveOf(event));
  else box.append(make("p", "Not there yet.", "quiet"));
  return box;
}

window.addEventListener("hashchange", showTab);
showTab();
