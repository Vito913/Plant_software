// Runs the scripts of the page on a small stand-in for a browser, against a server with trials: node page_run.mjs URL. Prints JSON.
import fs from "node:fs";
import vm from "node:vm";

const base = process.argv[2], folder = "src/living/page", all = {}, asked = [], on = {};

class Element {
  constructor(tag) { Object.assign(this, { tag, kids: [], on: {}, value: "", textContent: "", hidden: false, open: false, files: [] }); }
  append(...kids) { this.kids.push(...kids); }
  replaceChildren(...kids) { this.kids = kids; }
  addEventListener(name, does) { this.on[name] = does; }
  setAttribute(name, value) { this[name] = value; }
  text() { return [this.textContent, ...this.kids.map((kid) => kid.text())].filter(Boolean).join(" / "); }
  every() { return [this, ...this.kids.flatMap((kid) => kid.every())]; }
}

const page = fs.readFileSync(`${folder}/index.html`, "utf8");
for (const [, id] of page.matchAll(/id="([^"]+)"/g)) all[id] = new Element("x");
const at = (id) => { if (!all[id]) throw new Error(`no id ${id}`); return all[id]; };
const storage = { getItem: () => null, setItem() {} };
const location = { hash: "" };
const window = {
  document: { hidden: false, title: "", getElementById: at, createElement: (tag) => new Element(tag), addEventListener() {} },
  sessionStorage: storage, localStorage: storage, console, setTimeout: () => 0, clearTimeout() {}, encodeURIComponent, navigator: { language: "en" }, location,
  addEventListener: (name, does) => { on[name] = does; },
  fetch: (path, options) => { asked.push(path); return fetch(base + path, options); },
};
window.window = window;
vm.createContext(window);
for (const [, name] of page.matchAll(/<script src="\/page\/([^"]+)"/g)) vm.runInContext(fs.readFileSync(`${folder}/${name}`, "utf8"), window);

async function until(is, what) {
  for (let tries = 0; tries < 200; tries++) { if (is()) return; await new Promise((done) => setTimeout(done, 25)); }
  throw new Error(`waited too long for ${what}`);
}
const go = (hash) => { location.hash = hash; on.hashchange(); };
const tabs = () => ["talk", "mind", "trials"].filter((name) => !at(`view-${name}`).hidden);
const offered = () => ["talk", "mind", "trials"].filter((name) => !at(`tab-${name}`).hidden);
const result = {};

const starts = tabs(); // before the server told that there are only trials
await until(() => at("trials").text().includes("finished"), "the list");
result.tabs = [starts, tabs(), offered()];
result.list = at("trials").text();
result.links = at("trials").every().filter((one) => one.href).map((one) => one.href);

go("#trials/new");
await until(() => at("trial-days").text().includes("hello"), "the trial");
result.head = at("trial-head").text();
result.trial = at("trial-days").text();
result.newest = at("trial-days").kids.map((box) => box.open);
const before = at("trial-days").every();
await fetch(`${base}/test/add`, { method: "POST" });
await window.lookAtTrials();
result.after = at("trial-days").text();
result.kept = before.every((one) => at("trial-days").every().includes(one));

go("#trials/new/old");
await until(() => at("trial-days").text().includes("I disagree"), "both trials");
result.both = at("trial-days").text();
go("#trials/old");
await until(() => at("trial-days").text().includes("In the end"), "the end");
result.end = at("trial-days").text();
result.open = at("trial-days").kids.map((box) => box.open);
go("#trials/gone");
await until(() => at("trial-head").text().includes("no such trial"), "the error");
result.gone = at("trial-days").text();

result.lives = asked.filter((path) => path.startsWith("/api/") && !path.startsWith("/api/trials")).length;
window.onlyTrials = false;
vm.runInContext("onlyTrials = false", window);
go("#mind");
result.mind = tabs();
const looks = asked.length;
await window.lookAtTrials();
result.quiet = asked.length - looks;
go("#nonsense");
result.nonsense = tabs();
console.log(JSON.stringify(result));
