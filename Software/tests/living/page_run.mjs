// Runs the page's script on a small stand-in for a browser, against a real server: node page_run.mjs URL. Prints JSON.
import fs from "node:fs";
import vm from "node:vm";

const base = process.argv[2], folder = "src/living/page", all = {}, sent = [], seen = { spoken: [], notes: [], drawn: [] };

class Element {
  constructor(tag) { Object.assign(this, { tag, kids: [], on: {}, value: "", textContent: "", hidden: false, checked: false, files: [], maxLength: 1000 }); }
  append(...kids) { this.kids.push(...kids); }
  replaceChildren(...kids) { this.kids = kids; }
  addEventListener(name, does) { this.on[name] = does; }
  setAttribute(name, value) { this[name] = value; }
  remove() { this.isRemoved = true; }
  showModal() {}
  close() {}
  getContext() { return { fillRect() {}, drawImage: (...given) => seen.drawn.push(given.slice(3)) }; }
  toDataURL(kind) { return `data:${kind};base64,${Buffer.from([0xff, 0xd8, 0xff, 0xe0, 1, 2]).toString("base64")}`; }
  text() { return [this.textContent, ...this.kids.map((kid) => kid.text())].filter(Boolean).join(" / "); }
  find(words) { return this.textContent === words ? this : this.kids.map((kid) => kid.find(words)).find(Boolean); }
}

for (const [, id] of fs.readFileSync(`${folder}/index.html`, "utf8").matchAll(/id="([^"]+)"/g)) all[id] = new Element("x");
for (const id of ["speak-line", "notify-line", "dictate", "sound-note"]) all[id].hidden = true;
const at = (id) => { if (!all[id]) throw new Error(`no id ${id}`); return all[id]; };
const document = {
  on: {}, hidden: false, title: "", getElementById: at, createElement: (tag) => new Element(tag), createElementNS: (_, tag) => new Element(tag),
  addEventListener(name, does) { this.on[name] = does; },
};
const stored = {}, storage = { getItem: (name) => stored[name] ?? null, setItem: (name, value) => { stored[name] = value; } };
class Recognition extends Element {
  start() { Recognition.last = this; }
  stop() { this.on.end(); }
}
class Notification {
  static permission = "default";
  static async requestPermission() { return (Notification.permission = "granted"); }
  constructor(title, { body }) { seen.notes.push([title, body]); }
}
const window = {
  document, sessionStorage: storage, localStorage: storage, console, setTimeout: () => 0, clearTimeout() {}, encodeURIComponent, Notification,
  navigator: { language: "en-GB" }, webkitSpeechRecognition: Recognition,
  speechSynthesis: {
    getVoices: () => [{ lang: "en-US", localService: false }, { lang: "nl-NL", localService: true }, { lang: "en-GB", localService: true }],
    speak: (one) => seen.spoken.push([one.text, one.voice?.lang, one.voice?.localService]), cancel() {},
  },
  SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
  createImageBitmap: async () => ({ width: 4000, height: 3000, close() {} }),
  fetch: (path, options) => { sent.push([path, options.body]); return fetch(base + path, options); },
};
window.window = window;
vm.runInNewContext(fs.readFileSync(`${folder}/page.js`, "utf8"), window);

async function until(is, what) {
  for (let tries = 0; tries < 200; tries++) { if (is()) return; await new Promise((done) => setTimeout(done, 25)); }
  throw new Error(`waited too long for ${what}`);
}
const send = () => at("talk-form").on.submit({ preventDefault() {} });
const press = (id) => at(id).on.click();
const turnOn = (id) => { at(id).checked = true; return at(id).on.change(); };
const result = {};

await until(() => at("room").text(), "the first look");
result.first = Object.fromEntries(["title", "talking", "wants", "opinions", "room", "health", "looks"].map((id) => [id, at(id).text()]));
result.longest = at("message").maxLength;
result.offered = ["speak-line", "notify-line", "dictate"].filter((id) => !at(id).hidden);
result.off = ["speak", "notify"].filter((id) => !at(id).checked);
at("message").value = "My name is Cleo.";
await send();
result.learned = [at("name").value, stored.name];
at("message").value = "My name is Dora.";
await send();
result.stays = at("name").value;

await turnOn("speak");
await turnOn("notify");
at("name").value = " Anna ";
at("name").on.change();

const talks = sent.filter(([path]) => path === "/api/talk").length;
press("dictate");
Recognition.last.on.result({ resultIndex: 0, results: [[{ transcript: "are you well " }]] });
press("dictate");
result.dictated = [at("message").value, sent.filter(([path]) => path === "/api/talk").length - talks];
await send();
result.lines = at("lines").text();

at("photo").files = [{ type: "image/gif" }];
await send();
result.gif = at("talk-note").textContent;
at("photo").files = [{ type: "image/png" }];
await send();
result.shown = [at("lines").text(), at("talk-note").textContent];
at("photo").files = [];
await send();
result.empty = at("talk-note").textContent;

if (!at("water").hidden) await press("water");
result.watered = at("talk-note").textContent;
result.happened = at("moments").text();

await press("show-memories");
const button = at("opinions").find("Forget"), looks = sent.filter(([path]) => path.startsWith("/api/memories")).length;
await button?.on.click();
await until(() => !at("opinions").find("Forget"), "the fact to go");
await until(() => !at("lines").text().includes("are you well"), "the words in Talk to go");
await until(() => !at("moments").text().includes("are you well"), "the words in Recent moments to go");
await until(() => sent.filter(([path]) => path.startsWith("/api/memories")).length > looks, "the memories to be read again");

document.hidden = true;
await fetch(`${base}/test/speak-first`, { method: "POST" });
at("why-close").on.click();
at("token-form").on.submit({ preventDefault() {} }); // looks again
await until(() => seen.notes.length, "a notification");
result.away = document.title;
document.hidden = false;
document.on.visibilitychange();
result.back = document.title;
await fetch(`${base}/test/be-quiet`, { method: "POST" });
at("message").value = "And another thing.";
await send();
result.quiet = at("lines").text();
await press("show-overview");
result.overview = [at("can").text(), at("done").text(), at("prompts").text(), at("overview").hidden];
console.log(JSON.stringify({ ...result, ...seen, stored }));
