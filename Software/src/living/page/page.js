"use strict";
// Everything that comes from the server is put on the page with textContent, so no text can become HTML.

const at = (id) => document.getElementById(id);
const EVERY = 5000; // milliseconds between two looks
let token = sessionStorage.getItem("token") || "";
let timer = 0;
let hasPace = false; // a simulated day, which has to slow down while somebody types
let toldTyping = 0;
const TYPING_EVERY = 10000; // milliseconds between two signs that somebody types
const LONGEST_SIDE = 1280; // pixels of a photo that is sent
const LARGEST_PHOTO = 5e6; // bytes
let plantName = "The plant";
let neighbours = []; // names of other plants, whose words are not for the people here

const kept = { // what this browser remembers; it may refuse to
  get: (name) => { try { return localStorage.getItem(name) || ""; } catch { return ""; } },
  set: (name, value) => { try { localStorage.setItem(name, value); } catch { /* then it is asked again next time */ } },
};

function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text) element.textContent = text;
  if (className) element.className = className;
  return element;
}

const list = (id, items) => at(id).replaceChildren(...items);
const lines = (texts) => texts.map((text) => make("li", text));
const clock = (time) => new Date(time).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit" });

const day = (time) => new Date(time).toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" });

async function ask(path, body) {
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  const options = { headers };
  if (body) {
    headers["Content-Type"] = "application/json";
    Object.assign(options, { method: "POST", body: JSON.stringify(body) });
  }
  const response = await fetch(path, options);
  const answer = await response.json();
  if (response.status === 401) at("token-form").hidden = false;
  if (!response.ok && path !== "/health") throw new Error(answer.error || `error ${response.status}`);
  return answer;
}

function showHealth(health) {
  const problems = health.problems || [];
  const text = !health.alive ? "Not alive. " : health.time ? `Awake, ${clock(health.time)}. ` : "Awake. ";
  at("health").textContent = text + problems.join("; ");
  at("health").className = problems.length || !health.alive ? "alarm" : "quiet";
}

function showVoice({ model, pace, paid_calls_today: paid }) {
  if (!model) return;
  const calls = Object.entries(paid || {}).filter(([name]) => name === "claude").map(([, { used, limit }]) => ` ${used} of ${limit} calls used today.`);
  at("voice").textContent = model.how_to_speak || `Its words are written by Claude (${model.name}). What you type or show is sent there, to Anthropic.${calls.join("")}`;
  at("voice").hidden = false;
  hasPace = Boolean(pace);
  at("pace").hidden = !pace;
  if (!pace) return;
  at("pace").textContent = pace.seconds_slow
    ? `Time runs at real speed while you talk. It runs ${pace.usual_speed} times faster again after ${pace.seconds_slow} seconds without typing.`
    : `Simulated time runs ${pace.usual_speed} times faster than real time. It slows down to real speed as soon as you type.`;
}

function showLimit({ message_limit: limit }) {
  if (limit) at("message").maxLength = limit;
}

function showWater({ can_water: canWater }) {
  at("water").hidden = !canWater;
}

at("water").addEventListener("click", async () => {
  at("water").disabled = true;
  try {
    await ask("/api/water", { name: at("name").value.trim() });
    at("talk-note").textContent = "You gave it a little water. It sinks in within the hour.";
    await refresh();
  } catch (error) {
    at("talk-note").textContent = `No water given: ${error.message}`;
  }
  at("water").disabled = false;
});

function showName({ name, neighbours: others }) {
  neighbours = others?.names || [];
  if (!name || name === plantName) return;
  plantName = name;
  at("title").textContent = document.title = name;
}

function showBody(body) {
  at("body-time").textContent = body.time ? `Measured ${clock(body.time)}` : "Nothing measured yet";
  list("needs", body.needs.map((need) => {
    const row = make("tr");
    row.append(make("td", need.name), make("td", need.state, need.is_unmet ? "alarm" : ""));
    return row;
  }));
  list("facts", lines(body.facts));
  list("looks", lines(body.looks.length ? body.looks.map((one) => `${day(one.time)}, shown by ${one.by}: ${one.text}`) : ["Nobody has shown it a photo of itself yet."]));
}

function showCharacter(character) {
  const nothing = character.is_on ? "Much as it was at the start. Its character changes a little each night, over weeks and months." : "Switched off: it stays as it was at the start.";
  list("changes", lines(character.changes.length ? character.changes : [nothing]));
  list("night-steps", lines(character.last_steps.length ? character.last_steps : ["Nothing yet."]));
}

function guessItem(guess) {
  const item = make("li");
  if (guess.source === "told") {
    item.append(make("div", `${guess.by} said: ${guess.text}`), make("p", `Told on ${day(guess.time)}, not sensed.`, "quiet"));
    return item;
  }
  item.append(make("div", guess.text));
  item.append(make("p", `Sensed. ${guess.how_sure}${guess.confirmed_by ? `, because ${guess.confirmed_by} said that it is right` : ""}.`, "quiet"));
  const why = make("details"), reasons = make("ul");
  reasons.append(...lines(guess.reasons));
  why.append(make("summary", "What it rests on"), reasons, make("p", `First thought ${day(guess.first)}, last noticed ${day(guess.last)}.`, "quiet"));
  item.append(why);
  return item;
}

let shownRoom = "";
let shownMind = "";

function showRoom({ is_on: isOn, guesses, told }) {
  const newest = JSON.stringify([guesses, told]);
  if (newest === shownRoom) return; // reasons that somebody opened stay open
  shownRoom = newest;
  const nothing = isOn ? "Nothing yet. It needs about a week of days that are alike." : "Switched off with its memory.";
  const all = [...guesses, ...told];
  list("room", all.length ? all.map(guessItem) : [make("li", nothing)]);
}

function momentItem(moment) {
  const item = make("li");
  item.append(make("p", `${clock(moment.time)}, felt ${moment.felt}${{ lies: ", and lied", "plays down": ", and kept part of it back" }[moment.showed] ?? ""}`, "quiet"));
  const texts = moment.heard ? [`${moment.who || "Someone"} said: ${moment.heard}`] : moment.happened;
  if (moment.seen) texts.push(`A photo showed: ${moment.seen}`);
  item.append(...texts.map((text) => make("div", text)));
  if (moment.said) item.append(make("div", `It said: ${moment.said}`));
  const button = make("button", "Why?");
  button.type = "button";
  button.addEventListener("click", () => showWhy(moment.id));
  item.append(button);
  return item;
}

// ---------- tabs: the address says which is open, so that a reload and the back button keep it ----------

const TABS = ["talk", "mind", "simulation", "trials"];
let onlyTrials = false;
let hasKnobs = false; // whether it lives in a simulated room

function showTab() {
  const [asked, ...rest] = location.hash.slice(1).split("/");
  const open = onlyTrials ? "trials" : TABS.includes(asked) && (hasKnobs || asked !== "simulation") ? asked : "talk";
  for (const tab of TABS) {
    at(`view-${tab}`).hidden = tab !== open;
    at(`tab-${tab}`).hidden = onlyTrials ? tab !== "trials" : tab === "simulation" && !hasKnobs;
    at(`tab-${tab}`).setAttribute("aria-current", tab === open ? "page" : "false");
  }
  if (open === "trials") openTrials(...rest);
  if (open === "simulation") lookAtSimulation();
}

function showKnobs({ can_turn_knobs: canTurn }) {
  if (Boolean(canTurn) === hasKnobs) return;
  hasKnobs = Boolean(canTurn);
  showTab();
}

function showOnlyTrials() {
  onlyTrials = true;
  at("title").textContent = document.title = "Trials";
  at("health").textContent = "Only the trials are shown. No plant lives here, and looking costs nothing.";
  at("health").className = "quiet";
  showTab();
}

const DID = { look: "Looked around", remember: "Tried to remember", think_of: "Thought of", make_up_mind: "Made up its mind about", write: "Wrote", say: "Said", use: "Used", sleep: "Went to sleep", look_back: "Looked back at its talks", change_mind: "Wrote in its own notes about", let_go_of: "Let go of its note on" };
const NOTE_KINDS = { thing: "Things", belief: "Beliefs", way: "Ways of talking", self: "Itself" };

const isPlant = (name) => neighbours.some((one) => one.toLowerCase() === (name || "").toLowerCase());

function turnItem(turn) {
  const item = make("li");
  item.append(make("p", `${clock(turn.time)}. ${turn.woke_because}`, "quiet"));
  for (const act of turn.acts) {
    const words = act.text && act.action !== "sleep" ? `: “${act.text}”` : "";
    item.append(make("div", `${DID[act.action] || act.action}${act.to ? ` ${act.to}` : ""}${words}`));
    if (act.action === "sleep" || act.action === "use" || isPlant(act.to) || !act.is_done) item.append(make("p", act.result, "quiet"));
    if (act.thought) item.append(make("p", act.thought, "quiet"));
  }
  return item;
}

function noteItem(note) {
  const item = make("li");
  item.append(make("strong", note.name), make("p", note.text));
  for (const link of note.links) item.append(make("p", `→ ${link.how}: ${link.to}`, "quiet"));
  item.append(make("p", `Why: ${note.why}`), make("p", `Since ${clock(note.changed)}.`, "quiet"));
  if (note.past.length) {
    const before = make("details");
    before.append(make("summary", "What it thought before"));
    for (const one of note.past) before.append(make("p", `Until ${clock(one.until)}: ${one.text} (${one.why})`, "quiet"));
    item.append(before);
  }
  return item;
}

function showOwnMind(mind) {
  const newest = JSON.stringify(mind);
  if (newest === shownMind) return; // leaves what is opened open
  shownMind = newest;
  at("mind-note").textContent = !mind.is_on ? "Switched off." : "Its own notes, about things, beliefs, talking and itself. Nobody else can change them. "
    + (mind.looked_back ? `It last looked back ${clock(mind.looked_back)}.` : "It has not looked back yet.");
  const groups = Object.entries(NOTE_KINDS).map(([kind, title]) => [title, mind.notes.filter((one) => one.kind === kind)]).filter(([, notes]) => notes.length);
  list("mind", groups.length ? groups.map(([title, notes]) => {
    const item = make("li"), inner = make("ul");
    inner.append(...notes.map(noteItem));
    item.append(make("h3", title), inner);
    return item;
  }) : [make("li", "Nothing yet.")]);
  list("mind-gone", mind.gone.length ? mind.gone.map((one) => make("li", `${one.name}: ${one.text}`)) : [make("li", "Nothing yet.")]);
}

function showOwnTime(own) {
  at("talking").textContent = own.talking.words;
  at("talking").hidden = !own.talking.words;
  list("wants", lines(own.wants.length ? own.wants : ["Nothing in particular."]));
  at("wakes").textContent = !own.is_on ? "Without a language model it does nothing by itself."
    : own.wakes_at ? `Wants to wake up ${clock(own.wakes_at)}. ${own.why_then}` : "Has not decided yet when to wake up.";
  list("turns", own.turns.length ? own.turns.map(turnItem) : [make("li", "Nothing yet.")]);
  list("diary", own.diary.length ? own.diary.map((note) => make("li", `${clock(note.time)}: ${note.text}`)) : [make("li", "Nothing yet.")]);
}

function trustBar(opinion) {
  const box = make("div", "", "trust");
  const bar = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  bar.setAttribute("viewBox", "0 0 100 1");
  bar.setAttribute("preserveAspectRatio", "none");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", `belief ${opinion.belief}, disbelief ${opinion.disbelief}, uncertainty ${opinion.uncertainty}`);
  for (const [name, start, share] of [["belief", 0, opinion.belief], ["disbelief", 1 - opinion.disbelief, opinion.disbelief]]) {
    const part = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    for (const [key, value] of Object.entries({ class: name, x: 100 * start, y: 0, width: 100 * share, height: 1 })) part.setAttribute(key, value);
    bar.append(part);
  }
  box.append(bar);
  return box;
}

function opinionItem(opinion) {
  const item = make("li");
  item.append(make("div", `${opinion.name}: ${opinion.stance}`));
  item.append(trustBar(opinion));
  item.append(make("p", `belief ${opinion.belief}, disbelief ${opinion.disbelief}, uncertainty ${opinion.uncertainty}, trust ${opinion.expected}${opinion.hurt ? `, still hurt ${opinion.hurt}` : ""}`, "quiet"));
  item.append(...opinion.why.map((text) => make("p", text, "quiet")));
  if (opinion.knows.length) item.append(make("div", "It knows:"), ...opinion.knows.map((fact) => factLine(opinion.name, fact)));
  if (opinion.regrets.length) item.append(make("div", "It regrets:"), ...opinion.regrets.map((one) => make("p", regretInWords(one), "quiet")));
  return item;
}

function factLine(name, fact) {
  const line = make("div", "", "known");
  const button = make("button", "Forget");
  button.type = "button";
  button.setAttribute("aria-label", `Forget: ${fact.text}`);
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await ask("/api/forget", { name, text: fact.text });
      line.remove();
      shown = ""; // the words in which it was told are gone too
      refresh();
    } catch (error) {
      button.disabled = false;
      button.textContent = `Not forgotten: ${error.message}`;
    }
  });
  line.append(make("span", `${fact.text}${fact.due ? ` (${day(fact.due)})` : ""}${fact.is_secret ? " (told as a secret)" : ""}`), button);
  return line;
}

function regretInWords(regret) {
  const after = regret.forgiven ? "It was forgiven." : regret.said_sorry ? "It said sorry." : "It has not said sorry yet.";
  return `${clock(regret.time)}: ${regret.what}. ${after}`;
}

function showOpinions({ is_on: isOn, opinions }) {
  const nothing = isOn ? "It knows nobody yet." : "Switched off: it meets everybody as for the first time.";
  const newest = JSON.stringify(opinions);
  if (newest === shownOpinions && opinions.length) return; // a button that somebody is about to press must stay where it is
  shownOpinions = newest;
  list("opinions", opinions.length ? opinions.map(opinionItem) : [make("li", nothing)]);
}

let shownOpinions = "";

function saidUnasked(turns) {
  return turns.flatMap((turn) => turn.acts.filter((act) => act.action === "say" && act.is_done && !isPlant(act.to))
    .map((act, index) => ({ id: `${turn.id} ${index}`, time: turn.time, said: act.text, to: act.to })));
}

function tellNew(moments) { // speaks new words, and gives a sign when it spoke first while nobody looked
  const words = moments.filter((moment) => moment.said && !isPlant(moment.who)).sort((a, b) => new Date(a.time) - new Date(b.time));
  const fresh = known ? words.filter((moment) => !known.has(moment.id)) : [];
  known = new Set([...(known || []), ...words.map((moment) => moment.id)]);
  for (const moment of fresh) {
    speak(moment.said);
    if (moment.heard || !document.hidden) continue;
    document.title = `(1) ${plantName} said something`;
    notify(moment.said);
  }
}
document.addEventListener("visibilitychange", () => { if (!document.hidden) document.title = plantName; });

function notify(text) {
  if (!at("notify").checked) return;
  try {
    new Notification(plantName, { body: text, tag: "plant" });
  } catch { // phones with Chrome have the name, but let no page do this
    at("notify").checked = false;
    at("talk-note").textContent = "This browser shows no notifications from a page.";
  }
}

// ---------- voice, by the browser alone ----------

const COMMON = { // small words that give a language away
  en: "the and is are you my it was not have what with this that feel am of to",
  nl: "de het een en is ik je niet van dat met voor wat ben zijn heb voel mijn maar",
  de: "der die das und ist ich du nicht ein mit was bin mir mein aber auch es",
  fr: "le la les et est je tu ne pas un une que avec suis mon mais des ce",
  es: "el la los y es yo no un una que con soy mi pero de muy estoy",
};

function languageOf(text) {
  const words = text.toLowerCase().match(/\p{L}+/gu) || [];
  const scores = Object.entries(COMMON).map(([language, common]) => [words.filter((word) => common.split(" ").includes(word)).length, language]);
  const [score, language] = scores.reduce((best, one) => (one[0] > best[0] ? one : best));
  return score ? language : (navigator.language || "en").slice(0, 2);
}

function speak(text) {
  if (!at("speak").checked || at("speak-line").hidden) return;
  const saying = new SpeechSynthesisUtterance(text);
  saying.lang = languageOf(text);
  const voices = speechSynthesis.getVoices().filter((voice) => voice.lang.toLowerCase().startsWith(saying.lang));
  const voice = voices.find((one) => one.localService) || voices[0];
  if (voice) Object.assign(saying, { voice, lang: voice.lang });
  speechSynthesis.speak(saying);
}

function prepareVoice() {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const canSpeak = "speechSynthesis" in window;
  at("speak-line").hidden = !canSpeak;
  at("sound-note").hidden = !canSpeak && !Recognition;
  at("speak").checked = canSpeak && kept.get("speak") === "yes";
  at("speak").addEventListener("change", () => {
    kept.set("speak", at("speak").checked ? "yes" : "");
    if (!at("speak").checked) speechSynthesis.cancel();
  });
  if (!Recognition) return;
  at("dictate").hidden = false;
  let hearing = null;
  at("dictate").addEventListener("click", () => {
    if (hearing) return hearing.stop();
    if (canSpeak) speechSynthesis.cancel(); // or it would hear itself
    hearing = new Recognition();
    hearing.lang = navigator.language;
    hearing.addEventListener("result", (event) => { // only fills the box: whoever speaks still reads and sends it
      const heard = [...event.results].slice(event.resultIndex).map((result) => result[0].transcript.trim()).join(" ");
      at("message").value = `${at("message").value} ${heard}`.trim().slice(0, at("message").maxLength);
      tellTyping();
    });
    hearing.addEventListener("error", (event) => { at("talk-note").textContent = `Nothing dictated: ${event.error}`; });
    hearing.addEventListener("end", () => {
      hearing = null;
      at("dictate").textContent = "Dictate";
      at("dictate").setAttribute("aria-pressed", "false");
    });
    try {
      hearing.start();
      at("dictate").textContent = "Stop dictating";
      at("dictate").setAttribute("aria-pressed", "true");
    } catch (error) {
      hearing = null;
      at("talk-note").textContent = `Nothing dictated: ${error.message}`;
    }
  });
}

function prepareNotifications() {
  if (!("Notification" in window)) return;
  at("notify-line").hidden = false;
  at("notify").checked = kept.get("notify") === "yes" && Notification.permission === "granted";
  at("notify").addEventListener("change", async () => {
    if (at("notify").checked && await Notification.requestPermission() !== "granted") {
      at("notify").checked = false;
      at("talk-note").textContent = "The browser does not allow notifications for this page.";
    }
    kept.set("notify", at("notify").checked ? "yes" : "");
  });
}

// ---------- photos ----------

async function smaller(file) { // drawn anew, so that place, time and camera do not leave this browser
  if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) throw new Error("only a JPEG, PNG or WebP photo");
  const image = await createImageBitmap(file).catch(() => { throw new Error("this photo cannot be opened"); });
  const scale = Math.min(1, LONGEST_SIDE / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));
  const brush = canvas.getContext("2d");
  brush.fillStyle = "white"; // behind what is see-through
  brush.fillRect(0, 0, canvas.width, canvas.height);
  brush.drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  const url = canvas.toDataURL("image/jpeg", 0.85);
  const photo = url.slice(url.indexOf(",") + 1);
  if (!url.startsWith("data:image/jpeg") || photo.length * 0.75 > LARGEST_PHOTO) throw new Error("this photo cannot be made small enough");
  return photo;
}

const FORGOTTEN = "(forgotten, because they asked for it)";

function withoutGaps(items) { // several forgotten lines after each other are one gap
  const isGone = (item) => item.textContent.endsWith(`: ${FORGOTTEN}`);
  return items.filter((item, index) => !isGone(item) || !index || !isGone(items[index - 1]))
    .map((item) => (isGone(item) ? make("li", FORGOTTEN, "quiet") : item));
}

function showLines(moments) {
  const box = at("lines");
  const isAtEnd = box.scrollHeight - box.scrollTop - box.clientHeight < 40;
  const said = moments.filter((moment) => moment.heard || moment.said).sort((a, b) => new Date(a.time) - new Date(b.time));
  list("lines", withoutGaps(said.flatMap((moment) => {
    const items = [];
    if (moment.heard) items.push(make("li", `${moment.who || "You"}: ${moment.heard}`));
    if (moment.seen) items.push(make("li", `The photo showed: ${moment.seen}`, "quiet"));
    if (moment.said) items.push(make("li", `${plantName === "The plant" ? "Plant" : plantName}${moment.to ? `, to ${moment.to}` : ""}: ${moment.said}`));
    else {
      if (moment.silent === "wants_quiet") return [...items, make("li", `${plantName} heard you and wants quiet now. It may answer later.`, "quiet")];
      if ((moment.why_silent || "").startsWith("it is hurt")) return [...items, make("li", "The plant heard you, and does not answer.", "quiet")];
      const why = (moment.why_silent || "no reason known").replace(/^no words: /, "");
      items.push(make("li", `No answer in words (${why}). Worked out by code, it felt: ${moment.felt}. ${moment.because.join(" ")}`, "quiet"));
    }
    return items;
  })));
  if (isAtEnd) box.scrollTop = box.scrollHeight;
}

async function showWhy(id) {
  at("why-steps").replaceChildren(make("p", "Looking it up…"));
  at("why").showModal();
  try {
    const { steps } = await ask(`/api/why?moment=${encodeURIComponent(id)}`);
    at("why-steps").replaceChildren(...steps.flatMap((step) => {
      const box = make("ul");
      box.append(...lines(step.lines));
      return [make("h3", step.title), box];
    }));
  } catch (error) {
    at("why-steps").replaceChildren(make("p", error.message, "alarm"));
  }
}

let shown = "";
let known = null; // ids of all words of the plant so far, null before the first look

async function refresh() {
  clearTimeout(timer);
  try {
    const health = await ask("/health");
    if (health.only_trials) return showOnlyTrials(); // there is no plant to ask about
    showHealth(health);
    showVoice(health);
    showName(health);
    showWater(health);
    showKnobs(health);
    showLimit(health);
    const paths = ["/api/feeling", "/api/character", "/api/body", "/api/moments?limit=30", "/api/own-time?limit=20", "/api/opinions", "/api/room", "/api/own-mind"];
    const [feeling, character, body, recent, own, others, room, mind] = await Promise.all(paths.map((path) => ask(path)));
    at("token-form").hidden = true;
    at("feeling").textContent = feeling.words;
    list("because", lines(feeling.because));
    showCharacter(character);
    showBody(body);
    showOwnTime(own);
    showOwnMind(mind);
    showOpinions(others);
    showRoom(room);
    const unasked = saidUnasked(own.turns);
    tellNew([...recent.moments, ...unasked]);
    const newest = JSON.stringify([recent.moments, unasked]); // whole, because forgetting changes words and no ids
    if (newest !== shown) { // leaves scrolling and focus alone while nothing changed
      shown = newest;
      list("moments", recent.moments.map(momentItem));
      showLines([...recent.moments, ...unasked]);
      if (hasMemories) showMemories();
    }
  } catch (error) {
    at("health").textContent = `No answer from the plant: ${error.message}`;
    at("health").className = "alarm";
  }
  clearTimeout(timer);
  timer = setTimeout(refresh, EVERY);
}

at("talk-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = at("message").value;
  const file = at("photo").files[0];
  if (!file && !message.trim()) {
    at("talk-note").textContent = "Say something, or show it a photo.";
    return;
  }
  at("send").disabled = true;
  at("talk-note").textContent = file ? "It is looking at your photo…" : "It is listening…";
  try {
    const said = { message, name: at("name").value.trim() };
    const moment = file ? await ask("/api/show", { ...said, photo: await smaller(file) }) : await ask("/api/talk", said);
    learnName(moment.who);
    at("message").value = "";
    at("photo").value = "";
    at("talk-note").textContent = "";
    await refresh();
  } catch (error) {
    at("talk-note").textContent = `Not said: ${error.message}`;
  }
  at("send").disabled = false;
});

function learnName(name) { // said in the words; from now on this browser gives it, because the plant carries no name over
  if (!name || at("name").value.trim() || isPlant(name)) return;
  at("name").value = name;
  kept.set("name", name);
}

function tellTyping() {
  if (!hasPace || Date.now() - toldTyping < TYPING_EVERY) return;
  toldTyping = Date.now();
  ask("/api/listen", {}).then(refresh, () => { toldTyping = 0; });
}
at("message").addEventListener("input", tellTyping);
at("message").addEventListener("keydown", (event) => { // on a phone Enter stays a new line, because it has no Shift+Enter
  if (event.key !== "Enter" || event.shiftKey || event.isComposing || matchMedia("(pointer: coarse)").matches) return;
  event.preventDefault();
  if (!at("send").disabled) at("talk-form").requestSubmit();
});

at("name").value = kept.get("name");
at("name").addEventListener("change", () => kept.set("name", at("name").value.trim()));

at("token-form").addEventListener("submit", (event) => {
  event.preventDefault();
  token = at("token").value.trim();
  sessionStorage.setItem("token", token);
  refresh();
});

let hasMemories = false; // whether somebody asked to see them

async function showMemories() {
  hasMemories = true;
  try {
    const { count, memories } = await ask("/api/memories?limit=20");
    list("memories", memories.map((memory) => {
      const item = make("li");
      item.append(make("p", `${clock(memory.time)}, felt ${memory.felt}, strength ${memory.strength}`, "quiet"));
      item.append(make("div", memory.facts.join(" ")));
      if (memory.story) item.append(make("div", `“${memory.story}”`));
      return item;
    }));
    at("show-memories").textContent = count ? `Refresh (${count} in all)` : "None yet, refresh";
  } catch (error) {
    list("memories", [make("li", error.message, "alarm")]);
  }
}
at("show-memories").addEventListener("click", showMemories);

function promptItem({ use, file, parts }) {
  const box = make("details");
  box.append(make("summary", use), make("p", file, "quiet"));
  for (const part of parts) box.append(make("h3", part.name), make("p", part.text, "prompt"));
  return box;
}

async function showOverview() {
  try {
    const { can, done, prompts } = await ask("/api/overview");
    const counted = ({ count, what }) => make("li", `${count} ${what}`);
    list("can", can.map((one) => make("li", one.is_on ? `✓ ${one.what}` : `✗ ${one.what}. Not now: ${one.why_not}.`, one.is_on ? "" : "quiet")));
    at("since").textContent = done.since ? `Since ${day(done.since)}, day ${done.days} of its life.` : "Nothing yet.";
    list("done", done.counts.map(counted));
    list("acts", done.acts.length ? done.acts.map(counted) : [make("li", "Nothing yet.")]);
    list("prompts", prompts.map(promptItem));
  } catch (error) {
    list("can", [make("li", error.message, "alarm")]);
  }
  at("overview").hidden = false;
  at("show-overview").textContent = "Refresh";
}
at("show-overview").addEventListener("click", showOverview);

at("why-close").addEventListener("click", () => at("why").close());
prepareVoice();
prepareNotifications();
refresh();
